"""Photos are cleaned, kept per wine, and never left half-saved."""

import io
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from decant.services import image_storage


def _photo(mode="RGB", size=(1600, 800), **save):
    out = io.BytesIO()
    Image.new(mode, size).save(out, **{"format": "PNG", **save})
    out.seek(0)
    return out


def test_jpeg_is_upright_small_and_has_no_metadata():
    exif = Image.Exif()
    exif[0x0112] = 6  # Rotated a quarter turn, as phones store portrait photos.
    exif[0x010F] = "Phone maker"
    result = Image.open(io.BytesIO(image_storage.to_jpeg(_photo(format="JPEG", exif=exif))))
    assert result.format == "JPEG"
    assert result.size == (800, 1600)
    assert not result.getexif()


def test_transparent_photo_gets_a_white_background():
    result = Image.open(io.BytesIO(image_storage.to_jpeg(_photo("RGBA", (10, 10)))))
    assert result.getpixel((5, 5)) == (255, 255, 255)


def test_photo_goes_in_the_wines_folder_and_replaces_the_old_one():
    sb = MagicMock()
    bucket = sb.storage.from_.return_value
    with patch.object(image_storage, "repo_update_wine", return_value={"id": 7}) as update:
        image_storage.save_wine_photo(sb, 7, _photo(), "7/old.jpg")
    path = bucket.upload.call_args.args[0]
    assert path.startswith("7/") and path.endswith(".jpg")
    update.assert_called_once_with(sb, 7, {"photo_path": path})
    bucket.remove.assert_called_once_with(["7/old.jpg"])


def test_unlinked_photo_is_removed_and_reported():
    sb = MagicMock()
    bucket = sb.storage.from_.return_value
    with patch.object(image_storage, "repo_update_wine", return_value={}):
        with pytest.raises(RuntimeError):
            image_storage.save_wine_photo(sb, 7, _photo(), "7/old.jpg")
    bucket.remove.assert_called_once_with([bucket.upload.call_args.args[0]])


def test_links_are_reused_until_they_expire(monkeypatch):
    monkeypatch.setattr(image_storage.st, "session_state", {})
    sb = MagicMock()
    sign = sb.storage.from_.return_value.create_signed_urls
    sign.side_effect = lambda paths, _: [
        {"path": p, "signedURL": f"https://x/{p}", "error": None} for p in paths
    ]
    with patch.object(image_storage.time, "time", return_value=0) as clock:
        assert image_storage.photo_links(sb, ["1/a.jpg"]) == {"1/a.jpg": "https://x/1/a.jpg"}
        image_storage.photo_links(sb, ["1/a.jpg"])
        assert sign.call_count == 1
        clock.return_value = image_storage.LINK_SECONDS
        image_storage.photo_links(sb, ["1/a.jpg"])
        assert sign.call_count == 2
