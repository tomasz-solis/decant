"""Bottle photos in a private Supabase bucket.

Each wine has its own folder, `<wine id>/<random name>.jpg`, and
`wines.photo_path` points at the current photo. The database lets only cellar
members read or add them, so the browser gets links that expire.

Photos that came with the repo in `data/wine_images/` still show for wines
without an uploaded one.
"""

from __future__ import annotations

import io
import logging
import re
import time
import uuid
from pathlib import Path
from typing import BinaryIO, Optional

import streamlit as st
from PIL import Image, ImageOps
from supabase import Client

from decant.wines_repo import repo_update_wine


logger = logging.getLogger(__name__)

BUCKET = "wine-images"
LINK_SECONDS = 3600
_LINKS_KEY = "_photo_links"
WINE_IMAGE_DIR = Path("data/wine_images")
SUPPORTED_EXTENSIONS = ("jpg", "jpeg", "png", "webp")
MAX_IMAGE_WIDTH = 800
JPEG_QUALITY = 85


def _safe_filename(wine_name: str) -> str:
    """Slugify a wine name for filesystem use."""
    safe = re.sub(r"[^\w\s-]", "", wine_name.lower())
    safe = re.sub(r"[-\s]+", "_", safe)
    return safe


def get_wine_image_url(wine_name: str, producer: str) -> Optional[str]:
    """Build a Vivino search URL for a wine.

    Returns a search-page URL, not a direct image URL. The original
    code is named `_url` because the intent was to fetch a thumbnail
    in future; for now it's just a deep link to Vivino's search.
    """
    try:
        search_query = f"{producer} {wine_name}".replace(" ", "+")
        return f"https://www.vivino.com/search/wines?q={search_query}"
    except Exception:
        return None


def get_wine_image_path(wine_name: str) -> Optional[str]:
    """Return the path of a photo that came with the repo, or None if absent.

    Looks for files matching the slugified name with any of the
    supported extensions.
    """
    safe_name = _safe_filename(wine_name)
    for ext in SUPPORTED_EXTENSIONS:
        image_path = WINE_IMAGE_DIR / f"{safe_name}.{ext}"
        if image_path.exists():
            return str(image_path)
    return None


def to_jpeg(photo: BinaryIO, max_width: int = MAX_IMAGE_WIDTH) -> bytes:
    """Return the photo as a small upright JPEG without its metadata.

    Phone photos carry the place they were taken. Saving a fresh image drops it.
    """
    image = ImageOps.exif_transpose(Image.open(photo)).convert("RGBA")
    if image.width > max_width:
        height = max(1, int(image.height * max_width / image.width))
        image = image.resize((max_width, height), Image.Resampling.LANCZOS)
    flat = Image.new("RGB", image.size, (255, 255, 255))
    flat.paste(image, mask=image.getchannel("A"))
    out = io.BytesIO()
    flat.save(out, "JPEG", quality=JPEG_QUALITY, optimize=True)
    return out.getvalue()


def save_wine_photo(
    sb: Client, wine_id: int, photo: BinaryIO, old_path: Optional[str] = None
) -> None:
    """Upload a photo and make it the wine's current one. Raises on failure."""
    bucket = sb.storage.from_(BUCKET)
    path = f"{int(wine_id)}/{uuid.uuid4().hex}.jpg"
    bucket.upload(path, to_jpeg(photo), {"content-type": "image/jpeg"})
    if not repo_update_wine(sb, int(wine_id), {"photo_path": path}):
        bucket.remove([path])
        raise RuntimeError("The photo was not saved.")
    if old_path:
        try:
            bucket.remove([old_path])
        except Exception as exc:
            # The new photo is in place. A leftover file is private and harmless.
            logger.warning("Removing an old photo failed: %s", exc)


def photo_links(sb: Client, paths: list[str]) -> dict[str, str]:
    """Return a temporary link for each photo, reusing links that still work."""
    now = time.time()
    links = {
        path: link
        for path, link in st.session_state.get(_LINKS_KEY, {}).items()
        if link[1] > now
    }
    new = [path for path in paths if path not in links]
    if new:
        # Renew ten minutes early, so an open page doesn't lose its photos.
        good_until = now + LINK_SECONDS - 600
        for item in sb.storage.from_(BUCKET).create_signed_urls(new, LINK_SECONDS):
            if not item["error"]:
                links[item["path"]] = (item["signedURL"], good_until)
    st.session_state[_LINKS_KEY] = links
    return {path: links[path][0] for path in paths if path in links}
