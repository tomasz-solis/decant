#!/usr/bin/env python3
"""Upload the photos in data/wine_images/ to the private Supabase bucket.

Run once, after sql/personal_ratings.sql, from the repo root:

    python scripts/migrate_images_to_supabase.py

It asks for your Decant sign-in. Wines that already have an uploaded photo are
skipped, so it is safe to run again. Local files are not deleted.
"""

import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from decant.services.image_storage import get_wine_image_path, save_wine_photo
from decant.supabase_session import _new_client
from decant.wines_repo import repo_list_wines


def upload_local_photos(sb) -> tuple[int, int]:
    """Upload each wine's local photo. Returns how many worked and failed."""
    done = failed = 0
    wines = repo_list_wines(sb)
    for wine in wines.to_dict("records"):
        path = get_wine_image_path(wine["wine_name"])
        if wine.get("photo_path") or not path:
            continue
        try:
            with open(path, "rb") as photo:
                save_wine_photo(sb, wine["id"], photo)
            done += 1
            print(f"Uploaded {Path(path).name}")
        except Exception as error:
            failed += 1
            print(f"Failed {Path(path).name}: {error}")
    return done, failed


def main() -> int:
    """Sign in, upload, and report."""
    sb = _new_client()
    sb.auth.sign_in_with_password(
        {"email": input("Email: ").strip(), "password": getpass.getpass("Password: ")}
    )
    done, failed = upload_local_photos(sb)
    print(f"{done} uploaded, {failed} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
