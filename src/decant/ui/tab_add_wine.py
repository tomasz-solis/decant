"""Add Wine tab body - the auth-gated wine-extraction flow.

The biggest tab by surface area. Two input modes (text or photo)
both flow through the same downstream "review and confirm" UX
before writing to Supabase. Auth-gated: anonymous users see a
sign-in nudge instead of the form (closes the OpenAI abuse vector).

`render(history_df, predictor, client, is_authenticated_now)` is
called from inside `with tab1:` in `app.py`. The predictor and the
OpenAI client are passed in rather than re-instantiated here because
both are cached at the app level (`@st.cache_resource`).

This module is large and the original code paths are preserved
verbatim from `app.py`. A follow-up pass could decompose the
`else` branch into smaller functions (input-mode dispatch, review
form, submit handler) - flagged but not done in Chunk 4 to keep
the diff a pure extraction.
"""

from __future__ import annotations

import hashlib
import html
import io
import logging
import uuid
from typing import Any, Optional

import pandas as pd
import streamlit as st

from decant.error_handling import LLMError
from decant.services.image_storage import save_wine_photo
from decant.services.text_infer import infer_features_from_text
from decant.services.vision_extract import extract_complete_wine_data
from decant.services.wine_match import find_prior_tasting
from decant.supabase_session import get_user_supabase
from decant.ui.editorial import render_feature_profile
from decant.ui.helpers import LIKED_CHOICES, rating_error, should_display_vintage
from decant.wines_repo import repo_save_wine

logger = logging.getLogger(__name__)


# Everything the form remembers about the wine being entered. Cleared as one
# unit, so nothing from one bottle can reach the next.
_ENTRY_KEYS = (
    "wine_data",
    "entry_id",
    "last_upload",
    "uploaded_photo_bytes",
    "failed_photo",
)
_UPLOADER_RUN_KEY = "photo_uploader_run"


def _clear_entry() -> None:
    """Forget the wine being entered, including its photo."""
    for key in _ENTRY_KEYS:
        st.session_state.pop(key, None)


def _start_entry(
    wine_data: dict[str, Any],
    photo_bytes: Optional[bytes] = None,
) -> None:
    """Replace the current entry with a newly extracted wine.

    `entry_id` goes into the rating widget keys, so each wine starts with
    blank inputs instead of the previous wine's rating.
    """
    _clear_entry()
    st.session_state["wine_data"] = wine_data
    st.session_state["entry_id"] = uuid.uuid4().hex
    if photo_bytes is not None:
        st.session_state["last_upload"] = _photo_id(photo_bytes)
        st.session_state["uploaded_photo_bytes"] = photo_bytes


def _photo_id(photo_bytes: bytes) -> str:
    """Identify a photo by content. Phones reuse names such as image.jpg."""
    return hashlib.sha256(photo_bytes).hexdigest()


def _photo_needs_reading(photo_bytes: bytes) -> bool:
    """True unless the current entry was extracted from this exact photo."""
    return (
        "wine_data" not in st.session_state
        or st.session_state.get("last_upload") != _photo_id(photo_bytes)
    )


def _render_prior_tasting_badge(prior) -> None:
    """Render a one-line badge above the hero score when the wine has
    been tasted before.

    Two visual variants:
    - Exact-vintage match: olive accent ("you've had this exact wine").
    - Different-vintage match: terracotta accent ("you've had another vintage").

    Kept deliberately small - one line, no expansion. The goal is a
    quick recognition cue, not a full review surface.
    """
    score_part = f"{prior.score:.1f}/10" if prior.score is not None else "no score"
    if prior.liked is True:
        liked_part = "liked"
    elif prior.liked is False:
        liked_part = "didn't like"
    else:
        liked_part = ""

    pieces = [p for p in [score_part, liked_part] if p]
    rating_text = " · ".join(pieces)
    unrated = prior.score is None and prior.liked is None

    if prior.match_kind == "exact":
        # Same wine, same vintage: strong recognition.
        bg = "var(--olive-soft)"
        border = "var(--olive)"
        leading = (
            "This is in your cellar" if unrated else "You've had this"
        )
    else:
        # Same wine, different vintage: softer recognition.
        bg = "var(--terracotta-soft)"
        border = "var(--terracotta)"
        if unrated:
            leading = (
                f"The {prior.vintage} vintage is in your cellar"
                if prior.vintage
                else "This wine is in your cellar"
            )
        elif prior.vintage:
            leading = f"You've had the {prior.vintage} vintage of this wine"
        else:
            leading = "You've had this wine"
    detail = "you haven't rated it yet" if unrated else rating_text

    st.markdown(
        f"""<div style="
            background: {bg};
            border: 1px solid {border};
            border-radius: 10px;
            padding: 10px 16px;
            margin: 16px 0 0 0;
            font-size: 14px;
            color: var(--text-primary);
        ">
            <strong>{leading}</strong> - {detail}
        </div>""",
        unsafe_allow_html=True,
    )


def render(
    history_df: pd.DataFrame,
    predictor,
    client,
    is_authenticated_now: bool,
) -> None:
    """Render the Add Wine tab body.

    Args:
        history_df: Already-normalised wine history. Not used when
            unauthenticated.
        predictor: VinoPredictor instance (cached at app level).
        client: OpenAI client (cached at app level). Passed in for
            vision extraction.
        is_authenticated_now: Auth check captured at the top of main().
            Renamed (vs the function `is_authenticated()`) so the
            local usage is clearly a parameter, not a function reference.
    """
    # Local alias preserving the original variable name used inside this
    # function body. Inside the else-branch (the signed-in UI),
    # `is_guest` is logically always False - but the original code
    # threaded it through the save-button disabled state, so the alias
    # keeps that wiring intact rather than removing dead code as part of
    # a pure-extraction pass.
    is_guest = not is_authenticated_now

    # Auth gate: anonymous users see a sign-in nudge instead of the add UI.
    # This closes the OpenAI abuse vector - no Vision API or extraction
    # calls are reachable without a signed-in session.
    if not is_authenticated_now:
        st.markdown("## Add Wine to Collection")
        st.info(
            "Sign in to add wines and use the AI extraction feature. "
            "Browsing the gallery and palate maps doesn't require an account."
        )
        st.caption("Use the Sign in button at the top right.")
    elif client is None or predictor is None:
        st.markdown("## Add Wine to Collection")
        st.warning(
            "AI wine extraction is disabled because OPENAI_API_KEY is not "
            "configured for this local run."
        )
        st.caption("Browsing the gallery and palate maps still works.")
    else:
        st.markdown("## Add Wine to Collection")
        st.caption("Enter a wine name or upload a photo. AI extracts the rest.")

        # `history_df` is the parameter - no reload needed.

        # Input mode selection
        input_mode = st.radio(
            "Input Method",
            ["Enter Wine Name", "Upload Photo"],
            horizontal=True,
            label_visibility="collapsed"
        )

        if input_mode == "Enter Wine Name":
            # Text input mode
            st.markdown("### Enter Wine Name")
            st.caption("Type or use voice input (tap microphone on mobile keyboard)")

            wine_name_input = st.text_input(
                "Wine Name",
                placeholder="e.g., Fefiñanes Albariño 2022",
                help="Mobile tip: Use voice input for faster entry!",
                label_visibility="collapsed"
            )

            if wine_name_input and st.button("CHECK THIS WINE", type="primary", width="stretch"):
                # Drop the previous wine first, so a failed lookup can't leave
                # its details on screen under the new name.
                _clear_entry()
                with st.spinner("AI is extracting wine details from name..."):
                    # predictor was loaded at app boot and passed in.
                    try:
                        extraction = predictor.extract_wine_data(wine_name_input)
                    except LLMError:
                        # Already logged by the predictor.
                        extraction = None
                        st.error("Couldn't look up this wine. Wait a minute, then try again.")

                    if extraction is not None:

                        # Convert to dict
                        wine_data = {
                            'wine_name': extraction.wine_name,
                            'producer': extraction.producer,
                            'vintage': extraction.vintage,
                            'notes': extraction.notes,
                            'liked': None,  # User will set
                            'price': None,  # User will set
                            # WINE ORIGIN (AI-extracted)
                            'country': extraction.country,
                            'region': extraction.region,
                            'wine_color': extraction.wine_color,
                            'is_sparkling': extraction.is_sparkling,
                            'is_natural': extraction.is_natural,
                            'sweetness': extraction.sweetness,
                            # Core 5 flavor features
                            'acidity': extraction.acidity,
                            'minerality': extraction.minerality,
                            'fruitiness': extraction.fruitiness,
                            'tannin': extraction.tannin,
                            'body': extraction.body
                        }

                        # If the structured extraction didn't produce a
                        # flavour profile (common for text entry - the
                        # name-based extraction focuses on metadata), infer
                        # it ONCE here, at extraction time. Doing it now
                        # rather than at display time is the fix for the
                        # unstable-score bug: the display path reran the
                        # inference on every Streamlit rerun, and the LLM
                        # isn't truly deterministic, so the score drifted
                        # between renders. Inferred once and frozen, the
                        # score is stable.
                        flavor_features = [
                            wine_data['acidity'], wine_data['minerality'],
                            wine_data['fruitiness'], wine_data['tannin'],
                            wine_data['body'],
                        ]
                        if all((v or 0) == 0 for v in flavor_features):
                            inferred = infer_features_from_text(
                                wine_name=wine_data.get('wine_name', ''),
                                region=wine_data.get('region', 'Unknown') or 'Unknown',
                                client=client,
                            )
                            if inferred is not None:
                                wine_data.update(inferred)

                        _start_entry(wine_data)
                        st.success("Wine data extracted.")
                        st.rerun()

        else:
            # Photo upload mode
            st.markdown("### Snap a Photo")
            st.caption("Point your camera at the label. AI does the rest.")

            uploaded_file = st.file_uploader(
                "Tap to open camera or choose photo",
                type=["jpg", "jpeg", "png"],
                help="On mobile: opens camera automatically. On desktop: upload from files.",
                label_visibility="visible",
                accept_multiple_files=False,
                # A new key empties the uploader after a save.
                key=f"photo_{st.session_state.get(_UPLOADER_RUN_KEY, 0)}",
            )

            if uploaded_file:
                # Show image preview
                st.image(uploaded_file, caption="Wine Bottle", width="stretch")

                photo_bytes = uploaded_file.getvalue()
                # Reading costs money and Streamlit reruns this on every click,
                # so a photo that failed waits for the person to ask again.
                failed_before = st.session_state.get("failed_photo") == _photo_id(photo_bytes)
                if failed_before:
                    st.error(
                        "Couldn't read this photo. Try again, use another photo, "
                        "or type the wine's name."
                    )
                if _photo_needs_reading(photo_bytes) and (
                    not failed_before
                    or st.button("TRY AGAIN", type="primary", width="stretch")
                ):
                    # Drop the previous wine first, so a failed read can't
                    # leave its details under this photo.
                    _clear_entry()
                    with st.spinner("AI is analyzing your wine and extracting details..."):
                        uploaded_file.seek(0)
                        wine_data = extract_complete_wine_data(uploaded_file, client)

                        if wine_data:
                            _start_entry(wine_data, photo_bytes)
                        else:
                            st.session_state["failed_photo"] = _photo_id(photo_bytes)
                        st.rerun()

        # Show extracted data if available
        if 'wine_data' in st.session_state:
            wine_data = st.session_state['wine_data']

            # Display wine name prominently with geography
            st.markdown(f"## {wine_data['wine_name']}")

            # Location header with NaN-safe fallbacks
            country = wine_data.get('country', None)
            region = wine_data.get('region', None)

            # Convert None, NaN, empty string, or 'nan' string to 'Unknown'
            if country is None or country == '' or str(country).lower() == 'nan' or (isinstance(country, float) and pd.isna(country)):
                country = 'Unknown'
            else:
                country = str(country)

            if region is None or region == '' or str(region).lower() == 'nan' or (isinstance(region, float) and pd.isna(region)):
                region = 'Unknown'
            else:
                region = str(region)

            # Location line: NOT a section heading. Semantically it is
            # metadata under the wine title, so render it as a styled
            # div with body font.
            if country != 'Unknown' and region != 'Unknown':
                location_text = f"{region}, {country}"
            elif country != 'Unknown':
                location_text = country
            else:
                location_text = None

            if location_text:
                st.markdown(
                    f"<div style='font-family: var(--font-body); "
                    f"font-size: 1.05rem; font-weight: 600; "
                    f"color: var(--text-secondary); margin: 4px 0 16px 0;'>"
                    f"{html.escape(location_text)}</div>",
                    unsafe_allow_html=True,
                )

            # Style header
            wine_color = wine_data.get('wine_color', 'White')
            region = wine_data.get('region', 'Unknown')
            is_sparkling = wine_data.get('is_sparkling', False)
            sweetness = wine_data.get('sweetness', 'Dry')

            # Build style descriptor
            style_type = "Sparkling" if is_sparkling else "Still"
            style_full = f"{sweetness} {style_type}"

            # A past tasting is the one thing here we know to be true. No match
            # score is shown: on real ratings it did no better than chance.
            # See docs/NEXT_STEPS.md.
            prior = find_prior_tasting(
                candidate_name=wine_data.get('wine_name', ''),
                candidate_producer=wine_data.get('producer'),
                candidate_vintage=wine_data.get('vintage'),
                history_df=history_df,
            )
            if prior is not None:
                _render_prior_tasting_badge(prior)

            st.markdown("---")

            # Clean professional presentation: two-column layout.
            st.markdown("### Wine Profile")

            eval_col1, eval_col2 = st.columns(2)

            # LEFT COLUMN: Style, Origin, Vintage
            with eval_col1:
                st.markdown("Style & Origin")
                # Vertical bulleted list format - clean hierarchy
                st.markdown(f"- Type: {wine_color}")
                st.markdown(f"- Style: {style_full}")
                # Show Appellation with region hierarchy
                if region != 'Unknown' and country != 'Unknown':
                    st.markdown(f"- Appellation: {region} ({country})")
                elif region != 'Unknown':
                    st.markdown(f"- Appellation: {region}")
                elif country != 'Unknown':
                    st.markdown(f"- Origin: {country}")
                if should_display_vintage(wine_data.get('vintage')):
                    st.markdown(f"- Vintage: {int(wine_data.get('vintage'))}")
                else:
                    st.markdown("- Vintage: not given. You can add it later in the Wine Gallery")
                if wine_data.get('producer'):
                    st.markdown(f"- Producer: {wine_data.get('producer')}")

            # RIGHT COLUMN: Tasting Notes
            with eval_col2:
                st.markdown("Tasting Notes")
                notes = wine_data.get('notes', 'No tasting notes available')

                # Display full notes with natural wrapping (no truncation).
                # No markdown emphasis wrapper. The CSS baseline keeps
                # all text upright, but plain markdown also makes the
                # intent explicit at the call site.
                st.markdown(notes)

            st.markdown("---")

            # The rating starts blank on purpose. A pre-filled one gets saved
            # untouched, and then the app learns its own guess.
            st.markdown("### Rate it or save it for later")
            st.caption(
                "Tasted it? Add your score and choose Yes or No. "
                "Not yet? Leave both as they are."
            )
            entry_id = st.session_state.get("entry_id", "")

            col1, col2, col3 = st.columns([2, 1, 1])

            with col1:
                score_input = st.number_input(
                    "Your score (1 to 10)",
                    min_value=1.0,
                    max_value=10.0,
                    value=None,
                    step=0.5,
                    format="%.1f",
                    placeholder="Not rated",
                    key=f"add_score_{entry_id}",
                )

            with col2:
                liked_input = LIKED_CHOICES[
                    st.radio(
                        "Did you like it?",
                        list(LIKED_CHOICES),
                        horizontal=True,
                        key=f"add_liked_{entry_id}",
                    )
                ]

            with col3:
                price_input = st.number_input(
                    "Price (€)",
                    min_value=0.0,
                    value=None,
                    placeholder="Not given",
                    step=0.50,
                    help="Retail price in EUR",
                    key=f"add_price_{entry_id}",
                )

            # Advanced details in expander (AI-extracted technical data)
            with st.expander("Technical Details & Edit Data (Optional)"):
                st.markdown("#### Flavor Profile (0-10 Scale)")
                render_feature_profile(
                    "Extracted profile",
                    {
                        "acidity": wine_data["acidity"],
                        "minerality": wine_data["minerality"],
                        "fruitiness": wine_data["fruitiness"],
                        "tannin": wine_data["tannin"],
                        "body": wine_data["body"],
                    },
                    note="0-10 scale",
                    tone=wine_data.get("wine_color", "neutral"),
                )

                st.markdown("---")

                st.markdown("#### Full Technical Specifications")
                tech_col1, tech_col2 = st.columns(2)
                with tech_col1:
                    st.markdown(f"Wine Color: {wine_data.get('wine_color', 'White')}")
                    st.markdown(f"Sparkling: {'Yes' if wine_data.get('is_sparkling', False) else 'No'}")
                    st.markdown(f"Natural: {'Yes' if wine_data.get('is_natural', False) else 'No'}")
                with tech_col2:
                    st.markdown(f"Sweetness: {wine_data.get('sweetness', 'Dry')}")
                    st.markdown(f"Producer: {wine_data.get('producer', 'Unknown')}")
                    if should_display_vintage(wine_data.get('vintage')):
                        st.markdown(f"Vintage: {int(wine_data.get('vintage'))}")
                    else:
                        st.markdown("Vintage: NV")

            # Large, prominent Save button (login required)
            if is_guest:
                st.warning("Log in to save wines to your collection")

            save_for_later = score_input is None and liked_input is None
            if st.button(
                "SAVE FOR LATER" if save_for_later else "SAVE TO MY COLLECTION",
                type="primary",
                width="stretch",
                disabled=is_guest,
                key="save_wine",
            ):
                # Validate and update user inputs
                try:
                    # Type validation with high-dimensional attributes
                    wine_data['score'] = score_input
                    wine_data['liked'] = liked_input
                    wine_data['price'] = price_input

                    # Input validation - catch invalid data early
                    validation_errors = []

                    if not wine_data.get('wine_name') or wine_data['wine_name'].strip() == '':
                        validation_errors.append("Wine name is required")

                    error = rating_error(score_input, liked_input)
                    if error:
                        validation_errors.append(error)

                    # Validate flavor features (must be 1-10)
                    for feature in ['acidity', 'minerality', 'fruitiness', 'tannin', 'body']:
                        value = wine_data.get(feature, 0)
                        if value < 1 or value > 10:
                            validation_errors.append(f"{feature.capitalize()} must be 1-10 (got {value})")

                    if validation_errors:
                        st.error(
                            "Cannot save wine - please fix these issues:\n"
                            + "\n".join(f"• {err}" for err in validation_errors)
                        )
                        st.stop()

                    # Validate high-dimensional fields
                    wine_data['is_sparkling'] = bool(wine_data.get('is_sparkling', False))
                    wine_data['is_natural'] = bool(wine_data.get('is_natural', False))

                    # Save to Supabase wines table (RLS-authenticated session)
                    row_data = {
                        'wine_name': wine_data['wine_name'],
                        'producer': wine_data['producer'],
                        'vintage': wine_data['vintage'],
                        'notes': wine_data['notes'],
                        'price': wine_data['price'],
                        # WINE ORIGIN
                        'country': wine_data.get('country', 'Unknown'),
                        'region': wine_data.get('region', 'Unknown'),
                        # HIGH-DIMENSIONAL ATTRIBUTES
                        'wine_color': wine_data.get('wine_color', 'White'),
                        'is_sparkling': wine_data['is_sparkling'],
                        'is_natural': wine_data['is_natural'],
                        'sweetness': wine_data.get('sweetness', 'Dry'),
                        # Core 5 flavor features
                        'acidity': wine_data['acidity'],
                        'minerality': wine_data['minerality'],
                        'fruitiness': wine_data['fruitiness'],
                        'tannin': wine_data['tannin'],
                        'body': wine_data['body']
                    }

                    sb = get_user_supabase()
                    with st.spinner("Saving..."):
                        saved, is_new = repo_save_wine(
                            sb, row_data, score_input, liked_input
                        )

                    photo_bytes = st.session_state.get('uploaded_photo_bytes')
                    if photo_bytes and not saved.get("photo_path"):
                        try:
                            save_wine_photo(sb, saved["id"], io.BytesIO(photo_bytes))
                        except Exception as photo_error:
                            logger.error("Saving a photo failed: %s", photo_error)
                            st.warning(
                                "The wine is saved, but its photo isn't. "
                                "Add the photo from the Wine Gallery."
                            )

                    name = wine_data['wine_name']
                    if save_for_later and is_new:
                        st.success(
                            f"Saved {name} for later. After you taste it, "
                            "find it in the Wine Gallery under To rate."
                        )
                    elif save_for_later:
                        st.info(f"{name} is already in your cellar.")
                    elif is_new:
                        st.success(f"Saved {name} to your collection.")
                        st.balloons()
                    else:
                        st.success(f"{name} was already in your cellar. Added your new rating.")

                    _clear_entry()
                    st.session_state[_UPLOADER_RUN_KEY] = (
                        st.session_state.get(_UPLOADER_RUN_KEY, 0) + 1
                    )

                    st.info("Ready for next wine. Add another above.")

                except ValueError as e:
                    st.error(f"Validation error: {str(e)}")
                    st.info("Please check that price is a valid number and liked is true/false")
                except Exception as e:
                    logger.error("Saving a wine failed: %s", e)
                    st.error("Couldn't save this. Your entry is still here, so try again.")

            else:
                # No data extracted yet
                st.info("Enter a wine name or upload a photo to get started")
