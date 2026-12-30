"""Wine Gallery tab body.

Browse the household's full wine collection. Anonymous users get a
pure read-only view. Authenticated users can also edit a wine's
metadata in place (vintage, producer, price, score, etc) via an
inline form on each card. Flavour features stay read-only - editing
them affects every downstream palate score, which needs its own
path with explicit user confirmation about the blast radius.

The grid layout is rendered via `apply_gallery_styles()` (scoped CSS
in `decant.ui.styles`), with cards built using Streamlit's native
column primitives plus a small `unsafe_allow_html` layer for the
card image and metadata markup.

Call `render(history_df)` from inside `with tab4:` in `app.py`.
"""

from __future__ import annotations

import base64
import html
import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from decant.services.image_storage import (
    get_wine_image_path,
    get_wine_image_url,
    photo_links,
    save_wine_photo,
)
from decant.constants import Sweetness, WineColor
from decant.supabase_session import get_user_supabase, is_authenticated
from decant.ui.editorial import (
    format_price_eur,
    format_score,
    html_text,
    render_gallery_result_count,
    render_tab_heading,
    tone_class_for_wine_color,
)
from decant.ui.helpers import (
    LIKED_CHOICES,
    rating_error,
    should_display_vintage,
    show_empty_data_diagnostics,
)
from decant.ui.styles import apply_gallery_styles
from decant.wines_repo import repo_rate_wine, repo_update_wine

logger = logging.getLogger(__name__)


# Hard-coded for now. Could move to ui-config later if other tabs
# need similar palettes.
_COLOR_OPTIONS = ["All", "White", "Red", "Rosé", "Orange"]
_LIKED_OPTIONS = ["All", "Liked", "Not Liked", "To rate"]
_CARDS_PER_ROW = 3


def render(history_df: pd.DataFrame) -> None:
    """Render the Wine Gallery tab body.

    Args:
        history_df: Already-normalised wine history (from
            `data_access.normalize`). The caller loads this once at
            the top of `main()` to avoid redundant Supabase round
            trips across tabs.
    """
    render_tab_heading(
        "Wine Gallery",
        "Bottle notes",
        "Browse the cellar by producer, place, preference, and score.",
    )

    if history_df is None or len(history_df) == 0:
        st.info("No wines in your collection yet. Add wines to see them here.")
        show_empty_data_diagnostics()
        return

    filtered_df = _apply_filters(history_df)
    if filtered_df.empty:
        st.info("No wines match the current filters.")
        return

    apply_gallery_styles()
    render_gallery_result_count(len(filtered_df))

    _render_grid(filtered_df, _load_photo_links(filtered_df))


def _load_photo_links(df: pd.DataFrame) -> dict[str, str]:
    """Links for the uploaded photos on this page. Empty if storage is down."""
    paths = [path for path in df["photo_path"] if path]
    if not paths or not is_authenticated():
        return {}
    try:
        return photo_links(get_user_supabase(), paths)
    except Exception as exc:
        logger.error("Loading photo links failed: %s", exc)
        return {}


def _apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Render the filter row and return the filtered DataFrame.

    Three filters: a text search across name/producer/region, a wine
    color selector, and a like/dislike toggle. The result is sorted
    by score descending so the best matches surface first.
    """
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        search_query = st.text_input(
            "Search wines",
            placeholder="Search by name, producer, region...",
        )
    with col2:
        color_filter = st.selectbox("Filter by color", _COLOR_OPTIONS)
    with col3:
        liked_filter = st.selectbox("Filter by preference", _LIKED_OPTIONS)

    out = df.copy()

    if search_query:
        q = search_query.lower()
        out = out[
            out["wine_name"].str.lower().str.contains(q, na=False)
            | out["producer"].str.lower().str.contains(q, na=False)
            | out["region"].str.lower().str.contains(q, na=False)
        ]

    if color_filter != "All":
        out = out[out["wine_color"] == color_filter]

    if liked_filter == "Liked":
        out = out[out["liked"] == True]  # noqa: E712 - pandas needs ==, not `is`
    elif liked_filter == "Not Liked":
        out = out[out["liked"] == False]  # noqa: E712
    elif liked_filter == "To rate":
        out = out[out["liked"].isna()]

    return out.sort_values("score", ascending=False)


def _render_grid(df: pd.DataFrame, links: dict[str, str]) -> None:
    """Render filtered wines as a card grid using batched columns.

    Streamlit doesn't have a "true" grid widget - we fake one by
    creating one row of N columns per batch. Batched (not one big
    columns call) so that incomplete final rows don't render empty
    boxes.
    """
    wines_list = list(df.iterrows())
    num_wines = len(wines_list)

    for batch_start in range(0, num_wines, _CARDS_PER_ROW):
        batch_end = min(batch_start + _CARDS_PER_ROW, num_wines)
        batch_size = batch_end - batch_start
        cols = st.columns([1] * batch_size, gap="medium")

        for col_idx in range(batch_size):
            wine_idx = batch_start + col_idx
            _, wine = wines_list[wine_idx]
            with cols[col_idx]:
                _render_wine_card(wine, wine_idx, links.get(wine.get("photo_path")))


def _render_wine_card(wine: pd.Series, wine_idx: int, photo_link: str | None) -> None:
    """Render a single wine card inside an already-active column."""
    wine_name = wine.get("wine_name", "Unknown")
    # Widgets are keyed by wine, not by place in the grid. Streamlit keeps a
    # keyed input's value, so after a filter or re-sort a place-based key would
    # show one wine's details on another wine's form. The content is part of the
    # key too: a form filled in before the wine changed would otherwise save its
    # old values, and could delete a newer rating. Sample data has no ids.
    card_id = f'{wine.get("id") or f"row{wine_idx}"}_{hash(tuple(wine.astype(str)))}'

    st.markdown('<div class="wine-card">', unsafe_allow_html=True)
    _render_card_image(wine_name, wine.get("wine_color"), photo_link)
    _render_card_meta_editorial(wine, wine_name)
    _render_card_metrics_editorial(wine)
    _render_card_icons(wine)
    _render_card_notes(wine)
    _render_card_edit(wine, card_id)
    _render_card_upload(wine, wine_name, card_id)
    st.markdown("</div>", unsafe_allow_html=True)


def _render_card_image(wine_name: str, wine_color: object, photo_link: str | None) -> None:
    """Render the wine's saved image or a placeholder if none exists."""
    alt = f"Photo of {html.escape(str(wine_name))}"
    if photo_link:
        st.markdown(
            f'<img src="{html.escape(photo_link)}" alt="{alt}" loading="lazy" class="wine-card-img" />',
            unsafe_allow_html=True,
        )
        return

    image_path = get_wine_image_path(wine_name)
    if image_path and Path(image_path).exists():
        with open(image_path, "rb") as img_file:
            img_data = base64.b64encode(img_file.read()).decode()
        img_ext = image_path.split(".")[-1]
        st.markdown(
            f'<img src="data:image/{img_ext};base64,{img_data}" alt="{alt}" class="wine-card-img" />',
            unsafe_allow_html=True,
        )
    else:
        tone_class = tone_class_for_wine_color(wine_color)
        st.markdown(
            (
                f'<div class="wine-card-img-placeholder {tone_class}">'
                '<span class="placeholder-kicker">Decant</span>'
                f'<span class="placeholder-name">{html_text(wine_name, max_chars=44)}</span>'
                "</div>"
            ),
            unsafe_allow_html=True,
        )


def _render_card_meta_editorial(wine: pd.Series, wine_name: str) -> None:
    """Name, producer + vintage, region/country as editorial card copy."""
    st.markdown(
        f"<div class='wine-card-title'>{html_text(wine_name, max_chars=52)}</div>",
        unsafe_allow_html=True,
    )

    vintage_value = wine.get("vintage")
    vintage_suffix = (
        f" / {int(vintage_value)}" if should_display_vintage(vintage_value) else ""
    )
    producer = wine.get("producer", "Unknown") or "Unknown"
    st.markdown(
        f"<p class='wine-card-meta'>{html_text(producer, max_chars=36)}"
        f"{html_text(vintage_suffix, fallback='')}</p>",
        unsafe_allow_html=True,
    )

    location = wine.get("region") or wine.get("country") or "Unknown"
    st.markdown(
        f"<p class='wine-card-location'>{html_text(location, max_chars=42)}</p>",
        unsafe_allow_html=True,
    )


def _render_card_metrics_editorial(wine: pd.Series) -> None:
    """Score and price as compact editorial facts."""
    st.markdown(
        (
            '<div class="wine-card-facts">'
            '<div class="wine-card-fact">'
            "<span>Score</span>"
            f"<strong>{format_score(wine.get('score', 0))}</strong>"
            "</div>"
            '<div class="wine-card-fact">'
            "<span>Price</span>"
            f"<strong>{format_price_eur(wine.get('price', 0))}</strong>"
            "</div>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def _render_card_meta(wine: pd.Series, wine_name: str) -> None:
    """Name, producer + vintage, region/country."""
    # Wine card name: rendered as a div (not h4) with explicit body
    # font. It is not a section heading, and treating card titles as
    # headings makes the visual hierarchy noisy.
    st.markdown(
        f"<div style='margin: 12px 0 4px 0; font-size: 16px; "
        f"font-family: var(--font-body); font-weight: 700; "
        f"color: var(--text-primary); line-height: 1.3;'>"
        f"{wine_name[:40]}</div>",
        unsafe_allow_html=True,
    )

    vintage_value = wine.get("vintage")
    vintage_suffix = (
        f" • {int(vintage_value)}" if should_display_vintage(vintage_value) else ""
    )
    producer = (wine.get("producer", "Unknown") or "Unknown")[:30]
    st.markdown(
        f"<p style='font-size: 13px; color: var(--text-secondary); margin: 0 0 4px 0;'>"
        f"{producer}{vintage_suffix}</p>",
        unsafe_allow_html=True,
    )

    location = wine.get("region") or wine.get("country") or "Unknown"
    st.markdown(
        f"<p style='font-size: 12px; color: var(--text-secondary); margin: 0 0 8px 0;'>"
        f"{str(location)[:35]}</p>",
        unsafe_allow_html=True,
    )


def _render_card_metrics(wine: pd.Series) -> None:
    """Score (left) and price (right) as Streamlit metrics."""
    m1, m2 = st.columns(2)
    with m1:
        st.metric("Score", f"{wine.get('score', 0):.1f}/10")
    with m2:
        st.metric("Price", f"€{wine.get('price', 0):.0f}")


def _render_card_icons(wine: pd.Series) -> None:
    """Liked / sparkling / natural badge row.

    Always renders the row container even if no badges fire - keeps
    card heights consistent across the grid.
    """
    active_icons = []
    if wine.get("liked"):
        active_icons.append('<span class="status-badge">Liked</span>')
    elif pd.isna(wine.get("liked")):
        active_icons.append('<span class="status-badge">To rate</span>')
    if wine.get("is_sparkling"):
        active_icons.append('<span class="status-badge">Sparkling</span>')
    if wine.get("is_natural"):
        active_icons.append('<span class="status-badge">Natural</span>')

    icons_content = " ".join(active_icons) if active_icons else "&nbsp;"
    st.markdown(
        f'<div class="icon-row" style="min-height: 24px; margin: 8px 0;">'
        f"{icons_content}</div>",
        unsafe_allow_html=True,
    )


def _render_card_notes(wine: pd.Series) -> None:
    """Tasting notes inside a collapsible expander, if present."""
    notes = wine.get("notes", "")
    if notes:
        with st.expander("Tasting Notes"):
            st.markdown(notes)


# ---- editable field set ----------------------------------------------
# Mirrors `wines_repo._EDITABLE_FIELDS`. Kept here as a separate
# constant so a UI-side dropdown change doesn't have to round-trip
# through the repo module - the actual security filter is enforced
# server-side by repo_update_wine.
# The database accepts only these values.
_SWEETNESS_OPTIONS = [s.value for s in Sweetness]
_WINE_COLOR_OPTIONS = [c.value for c in WineColor]


def _coerce_vintage(raw: str | int | float | None) -> int | None:
    """Parse a vintage input. Empty / 'NV' / non-numeric -> None.

    Vintage is stored as nullable in Supabase; the user UI accepts a
    free-form string so people can type 'NV' for non-vintage and we
    translate it to NULL.
    """
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return int(raw) if 1800 < raw < 2100 else None
    s = str(raw).strip().upper()
    if not s or s == "NV":
        return None
    try:
        n = int(s)
        return n if 1800 < n < 2100 else None
    except ValueError:
        return None


def _render_card_edit(wine: pd.Series, card_id: str) -> None:
    """Inline edit form for a wine's metadata.

    Only authenticated users see this. Guest mode keeps the gallery
    read-only as before. The form lives inside an expander so it
    doesn't clutter the card's resting state.

    Edits metadata fields only. Flavour features (acidity, body, etc)
    are intentionally absent - changing them affects every downstream
    palate score and needs an explicit blast-radius warning. See
    `wines_repo.repo_update_wine`.
    """
    if not is_authenticated():
        return

    wine_id = wine.get("id")
    if not wine_id:
        # `id` is the int4 primary key from Supabase, normalized to
        # int via data_access.normalize. 0 means "no id available"
        # (shouldn't happen for rows loaded from Supabase, but guard
        # anyway - we can't update a row without a primary key).
        return

    with st.expander("Edit details"):
        # Use a form so the user can change multiple fields and submit
        # them in one batch. Without `st.form`, each input change would
        # trigger a rerun and the in-progress edits would be lost.
        with st.form(f"edit_wine_{card_id}", clear_on_submit=False):
            # Name goes at the top, full-width. It's the wine's
            # identity, not just another attribute - corrections to
            # missing/wrong words in the original extraction live here.
            new_wine_name = st.text_input(
                "Name",
                value=str(wine.get("wine_name") or ""),
                key=f"edit_name_{card_id}",
            )

            # Column A: text inputs only (uniform height -> clean
            # vertical rhythm). Column B: pickers + numerics. The
            # flag checkboxes get their own row below to avoid
            # the previous layout where stacked checkboxes vs a
            # slider made the columns look wonky.
            col_a, col_b = st.columns(2)
            with col_a:
                vintage_raw = wine.get("vintage")
                vintage_default = (
                    str(int(vintage_raw))
                    if should_display_vintage(vintage_raw)
                    else ""
                )
                new_vintage_str = st.text_input(
                    "Vintage",
                    value=vintage_default,
                    placeholder="e.g. 2021 or NV",
                    key=f"edit_vintage_{card_id}",
                )
                new_producer = st.text_input(
                    "Producer",
                    value=str(wine.get("producer") or ""),
                    key=f"edit_producer_{card_id}",
                )
                new_region = st.text_input(
                    "Region",
                    value=str(wine.get("region") or ""),
                    key=f"edit_region_{card_id}",
                )
                new_country = st.text_input(
                    "Country",
                    value=str(wine.get("country") or ""),
                    key=f"edit_country_{card_id}",
                )

            with col_b:
                current_color = wine.get("wine_color")
                color_index = (
                    _WINE_COLOR_OPTIONS.index(current_color)
                    if current_color in _WINE_COLOR_OPTIONS
                    else None
                )
                new_wine_color = st.selectbox(
                    "Colour",
                    _WINE_COLOR_OPTIONS,
                    index=color_index,
                    key=f"edit_color_{card_id}",
                )
                current_sweetness = wine.get("sweetness")
                sweetness_index = (
                    _SWEETNESS_OPTIONS.index(current_sweetness)
                    if current_sweetness in _SWEETNESS_OPTIONS
                    else None
                )
                new_sweetness = st.selectbox(
                    "Sweetness",
                    _SWEETNESS_OPTIONS,
                    index=sweetness_index,
                    key=f"edit_sweetness_{card_id}",
                )
                current_score = wine.get("score")
                new_score = st.number_input(
                    "Your score (1 to 10)",
                    min_value=1.0,
                    max_value=10.0,
                    value=(
                        None
                        if pd.isna(current_score) or current_score < 1
                        else float(current_score)
                    ),
                    step=0.5,
                    format="%.1f",
                    placeholder="Not rated",
                    key=f"edit_score_{card_id}",
                )
                new_price = st.number_input(
                    "Price (€)",
                    min_value=0.0,
                    value=float(wine.get("price") or 0.0),
                    step=1.0,
                    key=f"edit_price_{card_id}",
                )

            current_liked = wine.get("liked")
            current_choice = 0 if pd.isna(current_liked) else 1 if current_liked else 2
            new_liked = LIKED_CHOICES[
                st.radio(
                    "Did you like it?",
                    list(LIKED_CHOICES),
                    index=current_choice,
                    horizontal=True,
                    key=f"edit_liked_{card_id}",
                )
            ]

            # Flags row: two checkboxes side by side keep the
            # whole form compact and reads as "the on/off attributes
            # of this wine" in a single horizontal beat.
            flag_b, flag_c = st.columns(2)
            with flag_b:
                new_sparkling = st.checkbox(
                    "Sparkling",
                    value=bool(wine.get("is_sparkling")),
                    key=f"edit_sparkling_{card_id}",
                )
            with flag_c:
                new_natural = st.checkbox(
                    "Natural",
                    value=bool(wine.get("is_natural")),
                    key=f"edit_natural_{card_id}",
                )

            new_notes = st.text_area(
                "Tasting notes",
                value=str(wine.get("notes") or ""),
                key=f"edit_notes_{card_id}",
                height=80,
            )

            submitted = st.form_submit_button("Save changes")

            if submitted:
                cleaned_name = new_wine_name.strip()
                if not cleaned_name:
                    st.error("Name can't be empty.")
                    return
                error = rating_error(new_score, new_liked)
                if error:
                    st.error(error)
                    return

                fields = {
                    "wine_name": cleaned_name,
                    "vintage": _coerce_vintage(new_vintage_str),
                    "producer": new_producer.strip() or None,
                    "region": new_region.strip() or None,
                    "country": new_country.strip() or None,
                    "wine_color": new_wine_color,
                    "price": float(new_price),
                    "is_sparkling": bool(new_sparkling),
                    "is_natural": bool(new_natural),
                    "sweetness": new_sweetness,
                    "notes": new_notes.strip() or None,
                }
                try:
                    sb = get_user_supabase()
                    result = repo_update_wine(sb, int(wine_id), fields)
                    old_rating = (
                        None if pd.isna(current_score) else float(current_score),
                        None if pd.isna(current_liked) else bool(current_liked),
                    )
                    if result and (new_score, new_liked) != old_rating:
                        repo_rate_wine(
                            sb, int(wine_id), new_score, new_liked,
                            tasting_id=int(wine.get("tasting_id") or 0) or None,
                        )
                except Exception as exc:
                    logger.error("Saving wine %s failed: %s", wine_id, exc)
                    if "unique_cellar_wine_vintage" in str(exc):
                        st.error("Your cellar already has a wine with this name and vintage.")
                    else:
                        st.error("Couldn't save every change. Try again.")
                    return

                if not result:
                    st.error(
                        "Save returned no row. The wine may no longer exist, or you may not have "
                        "permission to edit it."
                    )
                    return

                st.success("Saved.")
                st.rerun()


def _render_card_upload(wine: pd.Series, wine_name: str, card_id: str) -> None:
    """Photo upload + Vivino link, both inside an expander.

    The photo goes to the private bucket. The Vivino
    link goes to an external search URL - useful when the user
    wants to look up something the household hasn't photographed yet.
    """
    if not is_authenticated() or not wine.get("id"):
        return

    with st.expander("Upload Photo"):
        uploaded_image = st.file_uploader(
            "Choose bottle photo",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"upload_{wine_name}_{card_id}",
            label_visibility="collapsed",
        )

        if uploaded_image:
            if st.button("Save Photo", key=f"save_{wine_name}_{card_id}"):
                try:
                    save_wine_photo(
                        get_user_supabase(), wine["id"], uploaded_image, wine.get("photo_path")
                    )
                except Exception as exc:
                    logger.error("Saving a photo of wine %s failed: %s", wine["id"], exc)
                    st.error("Couldn't save this photo. Try another file.")
                else:
                    st.rerun()

        vivino_url = get_wine_image_url(wine_name, wine.get("producer", ""))
        st.markdown(f"[Find on Vivino]({vivino_url})")
