"""Local Streamlit smoke test."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


REPO_ROOT = Path(__file__).parent.parent


def test_app_renders_locally_with_core_tabs():
    """The app should boot on the sample wines and expose all four tabs."""
    at = AppTest.from_file(str(REPO_ROOT / "app.py"))
    # Preview mode, so a local secrets file can't point this at the live cellar.
    at.session_state["_supabase_startup_checked"] = True
    at.session_state["_decant_local_preview_missing_secrets"] = ["SUPABASE_URL"]
    at.run(timeout=30)

    assert len(at.exception) == 0, [exc.value for exc in at.exception]
    assert [err.value for err in at.error] == []
    assert [tab.label for tab in at.tabs] == [
        "Add Wine",
        "My Palate Maps",
        "Stats",
        "Wine Gallery",
    ]

