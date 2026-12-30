"""Ratings must come from a person, and each wine must keep its own data."""

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

from decant.services.data_access import normalize
from decant.ui import tab_add_wine
from decant.ui.helpers import rating_error

FEATURES = {
    "acidity": 7.0, "minerality": 6.0, "fruitiness": 5.0, "tannin": 2.0, "body": 4.0,
}


def _wine(**overrides):
    return {
        "id": 1, "wine_name": "Alpha White", "producer": "Alpha", "vintage": 2020,
        "notes": "", "score": 8.0, "liked": True, "price": 10.0, "country": "Spain",
        "region": "Rueda", "wine_color": "White", "is_sparkling": False,
        "is_natural": False, "sweetness": "Dry", **FEATURES, **overrides,
    }


def _extraction(name):
    data = _wine(wine_name=name)
    data.pop("id")
    return SimpleNamespace(**data)


def _add_wine_page():
    import streamlit as st

    from decant.services.data_access import normalize
    from decant.ui import tab_add_wine

    tab_add_wine.render(normalize(None), st.session_state["predictor"], object(), True)


@pytest.fixture
def add_wine(monkeypatch):
    """The Add Wine tab with a fake extractor. Returns (page, saved ratings)."""
    saved = []

    def save(sb, row, score, liked):
        saved.append({**row, "score": score, "liked": liked})
        return {"id": 1, "photo_path": None}, True

    monkeypatch.setitem(sys.modules, "app", MagicMock())
    monkeypatch.setattr(tab_add_wine, "get_user_supabase", lambda: None)
    monkeypatch.setattr(tab_add_wine, "repo_save_wine", save)
    page = AppTest.from_function(_add_wine_page)
    page.session_state["predictor"] = SimpleNamespace(extract_wine_data=_extraction)
    page.run(timeout=30)
    return page, saved


def _enter(page, name):
    page.text_input[0].set_value(name).run()
    next(b for b in page.button if b.label == "CHECK THIS WINE").click().run()


def _score(page):
    return next(n for n in page.number_input if n.label.startswith("Your score"))


def _liked(page):
    return next(r for r in page.radio if r.label == "Did you like it?")


def _save(page):
    page.button(key="save_wine").click().run()
    assert not page.exception


def test_untouched_form_saves_no_rating(add_wine):
    page, saved = add_wine
    _enter(page, "Alpha")
    assert page.button(key="save_wine").label == "SAVE FOR LATER"
    _save(page)
    assert saved[0]["score"] is None
    assert saved[0]["liked"] is None


def test_person_rating_is_saved(add_wine):
    page, saved = add_wine
    _enter(page, "Alpha")
    _score(page).set_value(6.5)
    _liked(page).set_value("No").run()
    _save(page)
    assert (saved[0]["score"], saved[0]["liked"]) == (6.5, False)


def test_half_a_rating_is_refused(add_wine):
    page, saved = add_wine
    _enter(page, "Alpha")
    _score(page).set_value(6.5).run()
    _save(page)
    assert saved == []
    assert "Yes or No" in page.error[0].value


def test_next_wine_starts_blank(add_wine):
    page, _ = add_wine
    _enter(page, "Alpha")
    _score(page).set_value(9.0)
    _liked(page).set_value("Yes").run()
    _enter(page, "Beta")
    assert _score(page).value is None
    assert _liked(page).value == "Not yet"


def test_no_match_score_is_shown(add_wine):
    page, _ = add_wine
    _enter(page, "Alpha")
    text = " ".join(m.value for m in page.markdown)
    assert "Alpha" in text
    for claim in ("Recommendation Score", "Strong Match", "Why you'll like it"):
        assert claim not in text


def test_failed_save_keeps_the_entry(add_wine, monkeypatch):
    page, _ = add_wine
    monkeypatch.setattr(
        tab_add_wine, "repo_save_wine", MagicMock(side_effect=RuntimeError("secret detail"))
    )
    _enter(page, "Alpha")
    _save(page)
    assert "try again" in page.error[0].value
    assert "secret detail" not in page.error[0].value
    assert "wine_data" in page.session_state


@pytest.mark.parametrize(
    ("score", "liked", "ok"),
    [(None, None, True), (7.0, False, True), (7.0, None, False), (None, True, False)],
)
def test_rating_is_all_or_nothing(score, liked, ok):
    assert (rating_error(score, liked) is None) is ok


def test_photo_is_identified_by_content(monkeypatch):
    monkeypatch.setattr(st, "session_state", {})
    tab_add_wine._start_entry({"wine_name": "A"}, b"bottle a")
    assert not tab_add_wine._photo_needs_reading(b"bottle a")
    assert tab_add_wine._photo_needs_reading(b"bottle b")

    # A typed wine must not inherit the last photo.
    tab_add_wine._start_entry({"wine_name": "B"})
    assert "uploaded_photo_bytes" not in st.session_state


def test_gallery_works_with_the_columns_only_the_new_web_app_uses():
    extra = {"grape": None, "saved_at": None, "bought_at": "2026-12-29T10:00:00+00:00"}
    page = AppTest.from_function(_gallery_page)
    page.session_state["wines"] = normalize(pd.DataFrame([{**_wine(), **extra}]))
    page.run(timeout=30)
    assert not page.exception


def _gallery_page():
    import streamlit as st

    from decant.ui import tab_gallery

    tab_gallery.render(st.session_state["wines"])


def test_filtered_edit_changes_only_the_chosen_wine():
    wines = normalize(pd.DataFrame([
        _wine(id=1, wine_name="Alpha White", score=9.0),
        _wine(id=2, wine_name="Beta Red", producer="Beta", score=4.0, liked=False),
    ]))
    with (
        patch("decant.ui.tab_gallery.is_authenticated", return_value=True),
        patch("decant.ui.tab_gallery.get_user_supabase"),
        patch("decant.ui.tab_gallery.repo_update_wine", return_value={"id": 2}) as update,
        patch("decant.ui.tab_gallery.repo_rate_wine") as rate,
    ):
        page = AppTest.from_function(_gallery_page)
        page.session_state["wines"] = wines
        page.run(timeout=30)
        next(t for t in page.text_input if t.label == "Search wines").set_value("Beta").run()
        next(b for b in page.button if b.label == "Save changes").click().run()

    assert not page.exception
    _, wine_id, fields = update.call_args.args
    assert wine_id == 2
    assert fields["wine_name"] == "Beta Red"
    assert "score" not in fields and "liked" not in fields
    rate.assert_not_called()  # The rating did not change.


def test_unrated_wine_can_be_rated_in_the_gallery():
    wines = normalize(pd.DataFrame([_wine(id=7, score=None, liked=None)]))
    with (
        patch("decant.ui.tab_gallery.is_authenticated", return_value=True),
        patch("decant.ui.tab_gallery.get_user_supabase"),
        patch("decant.ui.tab_gallery.repo_update_wine", return_value={"id": 7}),
        patch("decant.ui.tab_gallery.repo_rate_wine") as rate,
    ):
        page = AppTest.from_function(_gallery_page)
        page.session_state["wines"] = wines
        page.run(timeout=30)
        next(n for n in page.number_input if n.label.startswith("Your score")).set_value(6.0)
        _liked(page).set_value("No")
        next(b for b in page.button if b.label == "Save changes").click().run()
    assert not page.exception
    assert rate.call_args.args[1:] == (7, 6.0, False)
    assert rate.call_args.kwargs == {"tasting_id": None}


def test_unrated_wine_shows_in_gallery_and_stats():
    wines = normalize(pd.DataFrame([_wine(), _wine(id=2, wine_name="Later", score=None, liked=None)]))
    page = AppTest.from_function(_gallery_page)
    page.session_state["wines"] = wines
    page.run(timeout=30)
    next(s for s in page.selectbox if s.label == "Filter by preference").set_value("To rate").run()
    assert not page.exception
    text = " ".join(m.value for m in page.markdown)
    assert "Later" in text and "Not rated" in text and "Alpha White" not in text

    def stats_page():
        import streamlit as st

        from decant.ui import tab_stats
        from decant.ui.editorial import render_cellar_snapshot

        render_cellar_snapshot(st.session_state["wines"])
        tab_stats.render(st.session_state["wines"])

    page = AppTest.from_function(stats_page)
    page.session_state["wines"] = wines
    page.run(timeout=30)
    assert not page.exception
    text = " ".join(m.value for m in page.markdown)
    assert "100% hit rate" in text and "1 to rate" in text


def test_prompts_leave_out_past_wines(tmp_path):
    from decant import predictor as predictor_module
    from decant.services.vision_extract import extract_complete_wine_data
    from decant.utils import LLMCache

    history = normalize(pd.DataFrame([_wine(wine_name="Secretwine", producer="Secretwine")]))
    reply = {**vars(_extraction("New")), "reasoning": ""}
    with (
        patch.dict("os.environ", {"OPENAI_API_KEY": "test-key-not-real"}),
        patch.object(predictor_module, "OpenAI"),
        patch.object(predictor_module, "get_global_limiter"),
        patch.object(predictor_module, "_llm_cache", LLMCache(tmp_path)),
    ):
        predictor = predictor_module.VinoPredictor(history)
        with patch.object(predictor, "_call_openai_with_retry", return_value=reply) as call:
            predictor.extract_wine_data("New wine")
    assert "Secretwine" not in json.dumps(call.call_args.args[0])
    assert "TASTE PROFILE" not in json.dumps(call.call_args.args[0])

    client = MagicMock()
    client.chat.completions.create.return_value.choices = [
        SimpleNamespace(message=SimpleNamespace(content=json.dumps(reply)))
    ]
    photo = io.BytesIO()
    Image.new("RGB", (4, 4)).save(photo, "JPEG")
    photo.seek(0)
    assert extract_complete_wine_data(photo, client)["wine_name"] == "New"
    assert "TASTE PROFILE" not in json.dumps(client.chat.completions.create.call_args.kwargs)


def test_database_error_shows_no_sample_wines():
    page = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"))
    for key in ("SUPABASE_URL", "SUPABASE_KEY", "CELLAR_ID"):
        page.secrets[key] = "test"
    with (
        patch("decant.supabase_session.is_authenticated", return_value=True),
        patch("decant.supabase_session.get_user_supabase"),
        patch("decant.services.data_access.load_history", side_effect=RuntimeError("down")),
    ):
        page.run(timeout=30)
    assert not page.exception
    assert "Can't reach your cellar" in page.error[0].value
    assert len(page.tabs) == 0


def test_guest_sees_only_the_sign_in_prompt():
    page = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"))
    for key in ("SUPABASE_URL", "SUPABASE_KEY", "CELLAR_ID"):
        page.secrets[key] = "test"
    with patch("decant.services.data_access.load_history") as load:
        page.run(timeout=30)
    assert not page.exception
    assert "Sign in to see your cellar" in page.info[0].value
    assert len(page.tabs) == 0
    load.assert_not_called()
