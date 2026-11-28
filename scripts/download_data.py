"""Fetch the course archive (gdown) into data/raw and unzip it.

On the development machine the archive is reused from a local cache instead of
re-downloading. The OpenML API top-up happens inside the main pipeline
(``python -m meta_recommender.cli download-data``), not here.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

GDRIVE_ID = "1o-NfyfWJAzEsSntTUcnZZHa3GBDz068P"
REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
TARGET_DIR = RAW_DIR / "OpenML_extracted"
LOCAL_CACHE = Path("/Users/thedpk/automl-labs/_cache/OpenML_extracted")


def main() -> int:
    """Copy from the local cache when available, otherwise gdown + unzip."""
    if TARGET_DIR.exists():
        print(f"Archive already present at {TARGET_DIR}")
        return 0
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if LOCAL_CACHE.exists():
        print(f"Copying cached archive from {LOCAL_CACHE}")
        shutil.copytree(LOCAL_CACHE, TARGET_DIR)
        return 0
    zip_path = RAW_DIR / "OpenML.zip"
    command = [sys.executable, "-m", "gdown", GDRIVE_ID, "-O", str(zip_path)]
    completed = subprocess.run(command, check=False)  # noqa: S603 - fixed argv
    if completed.returncode != 0:
        print("gdown failed; fall back to the OpenML API source (see DECISIONS.md)")
        return completed.returncode
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(TARGET_DIR)
    print(f"Extracted to {TARGET_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
