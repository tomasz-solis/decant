"""Regression tests for bugs found when reviewing the rating and photo changes."""

import base64
import io
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from decant.error_handling import LLMError
from decant.services import image_storage
from decant.services.data_access import normalize
from decant.services.vision_extract import extract_complete_wine_data
from decant.ui import tab_add_wine, tab_palate_maps
from tests.test_rating_flow import FEATURES, _add_wine_page, _enter, _gallery_page, _wine


def test_old_form_cannot_delete_a_newer_rating():
    """Rating a wine elsewhere must refresh its edit form, not leave it blank."""
    with (
        patch("decant.ui.tab_gallery.is_authenticated", return_value=True),
        patch("decant.ui.tab_gallery.get_user_supabase"),
        patch("decant.ui.tab_gallery.repo_update_wine", return_value={"id": 1}),
        patch("decant.ui.tab_gallery.repo_rate_wine") as rate,
    ):
        page = AppTest.from_function(_gallery_page)
        page.session_state["wines"] = normalize(pd.DataFrame([_wine(score=None, liked=None)]))
        page.run(timeout=30)
        page.session_state["wines"] = normalize(pd.DataFrame([_wine(tasting_id=9)]))
        page.run()
        next(b for b in page.button if b.label == "Save changes").click().run()
    assert not page.exception
    rate.assert_not_called()


def test_restore_never_adds_a_rating_to_a_wine_you_already_have(monkeypatch):
    """The uploader keeps its file, so this code runs again on every click."""
    monkeypatch.setitem(sys.modules, "app", MagicMock())
    with (
        patch("decant.supabase_session.get_user_supabase"),
        patch("decant.wines_repo.repo_save_wine", return_value=({"id": 1}, False)) as save,
        patch("decant.wines_repo.repo_rate_wine") as rate,
    ):
        tab_palate_maps._import_new_wines(pd.DataFrame([_wine()]))
    assert len(save.call_args.args) == 2, "the rating must wait until the wine is known to be new"
    rate.assert_not_called()


def test_photo_counts_as_saved_when_only_the_cleanup_fails():
    sb = MagicMock()
    sb.storage.from_.return_value.remove.side_effect = RuntimeError("down")
    with (
        patch.object(image_storage, "repo_update_wine", return_value={"id": 7}),
        patch.object(image_storage, "to_jpeg", return_value=b"x"),
    ):
        image_storage.save_wine_photo(sb, 7, io.BytesIO(b"x"), "7/old.jpg")


def _photo_client(**reply):
    client = MagicMock()
    client.chat.completions.create.return_value.choices = [
        SimpleNamespace(message=SimpleNamespace(content=json.dumps(reply)))
    ]
    return client


def _photo():
    exif = Image.Exif()
    exif[0x010F] = "PhoneMaker"
    exif.get_ifd(0x8825)[1] = "N"  # Location block.
    photo = io.BytesIO()
    Image.new("RGB", (2400, 1200)).save(photo, "JPEG", exif=exif)
    photo.seek(0)
    return photo


def test_photo_sent_to_openai_has_no_location():
    assert Image.open(_photo()).getexif().get_ifd(0x8825)
    client = _photo_client(**_wine())
    extract_complete_wine_data(_photo(), client)
    content = client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    header, data = content[1]["image_url"]["url"].split(",")
    sent = Image.open(io.BytesIO(base64.b64decode(data)))
    assert header == "data:image/jpeg;base64"
    assert sent.size == (1600, 800)
    assert not sent.getexif() and b"PhoneMaker" not in base64.b64decode(data)


def test_failed_photo_lookup_returns_nothing_instead_of_crashing():
    client = MagicMock()
    client.chat.completions.create.side_effect = RuntimeError("secret detail")
    with patch("decant.services.vision_extract.st") as ui:
        assert extract_complete_wine_data(_photo(), client) is None
    assert "secret detail" not in str(ui.mock_calls)


def test_photo_lookup_never_returns_a_guessed_price():
    client = _photo_client(**{**_wine(), "price": 15.0})
    assert not extract_complete_wine_data(_photo(), client).get("price")
    assert '"price"' not in str(client.chat.completions.create.call_args)


def _photo_page():
    import streamlit as st

    from decant.services.data_access import normalize
    from decant.ui import tab_add_wine

    tab_add_wine.st.file_uploader = lambda *a, **k: st.session_state["photo"]
    tab_add_wine.render(normalize(None), object(), object(), True)


def test_failed_photo_is_not_paid_for_again_until_asked(monkeypatch):
    read = MagicMock(return_value=None)
    monkeypatch.setattr(tab_add_wine, "extract_complete_wine_data", read)
    monkeypatch.setattr(tab_add_wine.st, "file_uploader", None)
    monkeypatch.setattr(tab_add_wine.st, "image", lambda *a, **k: None)
    page = AppTest.from_function(_photo_page)
    page.session_state["photo"] = _photo()
    page.run(timeout=30)
    page.radio[0].set_value("Upload Photo").run()
    assert "Couldn't read this photo" in page.error[0].value
    page.run()
    assert not page.exception
    assert read.call_count == 1
    next(b for b in page.button if b.label == "TRY AGAIN").click().run()
    assert read.call_count == 2


def test_failed_name_lookup_explains_and_drops_the_previous_wine():
    def lookup(name):
        if name == "Beta":
            raise LLMError("secret detail")
        return SimpleNamespace(**{k: v for k, v in _wine(wine_name=name).items() if k != "id"})

    page = AppTest.from_function(_add_wine_page)
    page.session_state["predictor"] = SimpleNamespace(extract_wine_data=lookup)
    page.run(timeout=30)
    _enter(page, "Alpha")
    _enter(page, "Beta")
    assert not page.exception
    assert "try again" in page.error[0].value
    assert "secret detail" not in page.error[0].value
    assert "wine_data" not in page.session_state


@pytest.mark.parametrize(
    ("typed", "reply_name", "reply_vintage", "name", "vintage"),
    [
        ("Alpha", "Alpha 2026", 2026, "Alpha", None),
        ("Alpha 2019", "Alpha 2019", 2019, "Alpha 2019", 2019),
        ("Alpha 2019", "Alpha 2021", 2021, "Alpha", None),
        ("Alpha NV", "Alpha NV", None, "Alpha NV", None),
    ],
)
def test_vintage_comes_only_from_what_was_typed(
    tmp_path, typed, reply_name, reply_vintage, name, vintage
):
    from decant import predictor as module
    from decant.utils import LLMCache

    reply = {**_wine(wine_name=reply_name, vintage=reply_vintage), **FEATURES, "notes": "x"}
    with (
        patch.dict("os.environ", {"OPENAI_API_KEY": "test-key-not-real"}),
        patch.object(module, "OpenAI"),
        patch.object(module, "get_global_limiter"),
        patch.object(module, "_llm_cache", LLMCache(tmp_path)),
    ):
        predictor = module.VinoPredictor(normalize(None))
        with patch.object(predictor, "_call_openai_with_retry", return_value=reply):
            first = predictor.extract_wine_data(typed)
            again = predictor.extract_wine_data(typed)
    assert (first.wine_name, first.vintage) == (name, vintage)
    assert again == first


def test_price_starts_blank(monkeypatch):
    page = AppTest.from_function(_add_wine_page)
    page.session_state["predictor"] = SimpleNamespace(
        extract_wine_data=lambda n: SimpleNamespace(**_wine(wine_name=n))
    )
    page.run(timeout=30)
    _enter(page, "Alpha")
    assert next(n for n in page.number_input if n.label.startswith("Price")).value is None
