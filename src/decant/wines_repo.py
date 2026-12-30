"""Supabase repository helpers for wines table operations."""

from typing import Any

import pandas as pd
import streamlit as st
from supabase import Client


def _normalize_secret_string(raw_value: Any, secret_name: str) -> str:
    """Normalize a string secret value and guard against common formatting issues."""
    if raw_value is None:
        raise ValueError(f"{secret_name} is missing in Streamlit secrets")

    value = str(raw_value).strip()

    # Handle accidental copied quotes inside TOML string values.
    quote_pairs = [
        ('"', '"'),
        ("'", "'"),
        ("“", "”"),
        ("‘", "’"),
    ]
    for left_quote, right_quote in quote_pairs:
        if value.startswith(left_quote) and value.endswith(right_quote) and len(value) >= 2:
            value = value[1:-1].strip()
            break

    if not value:
        raise ValueError(f"{secret_name} is empty in Streamlit secrets")
    return value


def _get_cellar_id() -> str:
    """Read shared cellar id from Streamlit secrets."""
    return _normalize_secret_string(st.secrets["CELLAR_ID"], "CELLAR_ID")


def _is_debug_enabled() -> bool:
    """Return debug mode from secrets."""
    try:
        debug_value = st.secrets.get("DEBUG", False)
    except (FileNotFoundError, KeyError, AttributeError):
        return False

    if isinstance(debug_value, str):
        return debug_value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(debug_value)


def _latest_rating(tastings: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick the latest rating of a wine. The cellar's members share its ratings."""
    latest = max(tastings, key=lambda t: t["id"], default={})
    return {
        "score": latest.get("score"),
        "liked": latest.get("liked"),
        "tasting_id": latest.get("id"),
    }


def repo_list_wines(sb: Client) -> pd.DataFrame:
    """Return the cellar's wines, newest first, each with its latest rating."""
    cellar_id = _get_cellar_id()
    res = (
        sb.table("wines")
        .select("*, tastings(id, score, liked)")
        .eq("cellar_id", cellar_id)
        .order("created_at", desc=True)
        .execute()
    )
    rows = [
        {**row, **_latest_rating(row.pop("tastings", None) or [])}
        for row in res.data or []
    ]
    df = pd.DataFrame(rows)

    if df.empty:
        diagnostics: dict[str, Any] = {
            "configured_cellar_id": cellar_id,
            "accessible_cellar_ids": [],
            "probe_error": None,
        }
        try:
            probe = sb.table("wines").select("cellar_id").limit(500).execute()
            probe_rows = probe.data or []
            diagnostics["accessible_cellar_ids"] = sorted(
                {
                    row.get("cellar_id")
                    for row in probe_rows
                    if row.get("cellar_id")
                }
            )
        except Exception as probe_error:
            diagnostics["probe_error"] = str(probe_error)
        st.session_state["_wine_df_empty_debug"] = diagnostics
    else:
        st.session_state.pop("_wine_df_empty_debug", None)

    if _is_debug_enabled():
        if not df.empty and "liked" not in df.columns:
            st.session_state["_wine_df_missing_liked_debug"] = {
                "columns": list(df.columns),
                "rows_type": type(rows).__name__,
            }
        else:
            st.session_state.pop("_wine_df_missing_liked_debug", None)

    return df


_FEATURES = frozenset({"acidity", "minerality", "fruitiness", "tannin", "body"})
# `data_access.normalize` fills gaps in these with 0. The database keeps NULL.
_ZERO_MEANS_MISSING = _FEATURES | {"vintage", "price"}


def _clean(fields: dict[str, Any], allowed: frozenset[str]) -> dict[str, Any]:
    """Keep the allowed fields and turn every kind of "missing" into None."""
    out: dict[str, Any] = {}
    for name in sorted(allowed & fields.keys()):
        value = fields[name]
        if hasattr(value, "item"):
            value = value.item()  # numpy scalars can't be sent as JSON
        missing = (
            pd.isna(value)
            or value in ("", "Unknown")
            or (name in _ZERO_MEANS_MISSING and value == 0)
        )
        out[name] = None if missing else value
    return out


def repo_save_wine(
    sb: Client,
    fields: dict[str, Any],
    score: float | None = None,
    liked: bool | None = None,
) -> tuple[dict[str, Any], bool]:
    """Save a wine and, if given, a rating of it.

    A wine already in the cellar under the same name and vintage is reused, so
    a second tasting adds a rating instead of a second wine. That also makes it
    safe to save again if the rating failed after the wine was stored.

    Returns:
        The wine row, and True if the wine is new.
    """
    cellar_id = _get_cellar_id()
    wine = _clean(fields, (_EDITABLE_FIELDS - {"photo_path"}) | _FEATURES)

    query = (
        sb.table("wines").select("*")
        .eq("cellar_id", cellar_id)
        .eq("wine_name", wine["wine_name"])
    )
    if wine.get("vintage") is None:
        query = query.is_("vintage", "null")
    else:
        query = query.eq("vintage", wine["vintage"])
    found = query.limit(1).execute().data or []

    row = found[0] if found else (
        sb.table("wines").insert({**wine, "cellar_id": cellar_id}).execute().data[0]
    )
    if score is not None:
        repo_rate_wine(sb, row["id"], score, liked)
    return row, not found


def repo_rate_wine(
    sb: Client,
    wine_id: int,
    score: float | None,
    liked: bool | None,
    tasting_id: int | None = None,
) -> None:
    """Add, change or remove a rating of a wine.

    With `tasting_id` that rating is changed, or removed if `score` is None.
    The database refuses anyone outside the cellar.
    """
    table = sb.table("tastings")
    if score is None:
        if not tasting_id:
            return
        query = table.delete().eq("id", tasting_id)
    elif tasting_id:
        query = table.update({"score": score, "liked": liked}).eq("id", tasting_id)
    else:
        query = table.insert({"wine_id": wine_id, "score": score, "liked": liked})
    if not query.execute().data:
        # A row the policies hide is skipped without an error.
        raise RuntimeError("The rating was not saved.")


def repo_update_wine(
    sb: Client,
    wine_id: int,
    fields: dict[str, Any],
) -> dict[str, Any]:
    """Update an existing wine row's editable fields.

    Args:
        sb: Authenticated Supabase client.
        wine_id: The wine row's primary key (`id` column, int4).
        fields: Field name -> new value. Only metadata fields are
            allowed; see `_EDITABLE_FIELDS`. Unknown or disallowed
            fields are silently dropped to prevent accidentally
            updating flavour features or identity columns via this
            entry point.

    Returns:
        The updated row, or an empty dict if Supabase returned
        nothing (e.g. the row doesn't exist or doesn't belong to
        the caller's cellar).

    Notes:
        The query filters on both `id` AND `cellar_id` as a defense
        in depth - even if RLS were misconfigured, a caller couldn't
        update a wine outside their cellar via this function.

        Flavour features (acidity/fruitiness/body/tannin/minerality)
        are intentionally NOT editable here. Changing those affects
        every downstream palate-match calculation because they shift
        the population mean and ideal profile. If we ever expose
        feature editing, it needs its own path with explicit user
        confirmation about that blast radius.

        wine_name IS editable. Renaming is needed because the
        original extraction is sometimes wrong, and there's no other
        way to fix it without delete-and-re-add. Side-effects: the
        LLM cache keyed by name goes stale (harmless, expires
        normally); prior-tasting matching uses tokenised wine_name,
        so small corrections still match across the rename but a
        wholesale rename would stop matching prior history; the
        unique index on (cellar_id, wine_name, vintage) rejects
        a rename that collides with an existing wine.
    """
    allowed = _clean(fields, _EDITABLE_FIELDS)
    if not allowed:
        return {}

    cellar_id = _get_cellar_id()
    response = (
        sb.table("wines")
        .update(allowed)
        .eq("id", wine_id)
        .eq("cellar_id", cellar_id)
        .execute()
    )
    data = response.data or []
    return data[0] if data else {}


# Fields that `repo_update_wine` will accept. Everything else is
# silently dropped - see the docstring for why flavour features and
# id are excluded. wine_name IS editable here because the original
# extraction is sometimes wrong (e.g. missing '1er' in a Premier Cru
# name) and there's no other way to fix it. Renaming has a few
# side-effects: the LLM cache keyed by name goes stale (harmless,
# expires in 24h), prior-tasting matching still works as long as
# token overlap survives the rename, and the unique constraint on
# (cellar_id, wine_name, vintage) will reject a rename that collides
# with an existing wine.
_EDITABLE_FIELDS: frozenset[str] = frozenset({
    "wine_name",
    "vintage",
    "producer",
    "region",
    "country",
    "price",
    "notes",
    "wine_color",
    "is_sparkling",
    "is_natural",
    "sweetness",
    "photo_path",
})
