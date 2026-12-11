"""Download a local copy of JSME into frontend/vendor/jsme/ for offline use."""

from __future__ import annotations

import re
import zipfile
from io import BytesIO
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
VENDOR_DIR = ROOT / "frontend" / "vendor" / "jsme"
JSME_BASE = "https://jsme-editor.github.io/dist/jsme/"
GITHUB_ZIP_URL = "https://github.com/jsme-editor/jsme-editor.github.io/archive/refs/heads/master.zip"


def _download_from_github_archive() -> bool:
    """Download the official jsme-editor.github.io archive and extract dist/jsme/."""
    print(f"Downloading JSME distribution from {GITHUB_ZIP_URL}...")
    resp = requests.get(GITHUB_ZIP_URL, timeout=30)
    resp.raise_for_status()
    VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(BytesIO(resp.content)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            marker = "/dist/jsme/"
            if marker not in info.filename:
                continue
            rel = info.filename.split(marker, 1)[1]
            if not rel:
                continue
            target = VENDOR_DIR / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info.filename))
            extracted += 1
    print(f"Extracted {extracted} JSME files to {VENDOR_DIR}")
    return (VENDOR_DIR / "jsme.nocache.js").exists()


def _download_direct_nocache() -> bool:
    """Fallback: fetch jsme.nocache.js and referenced cache.js bundles directly."""
    print(f"Fetching {JSME_BASE}jsme.nocache.js...")
    resp = requests.get(f"{JSME_BASE}jsme.nocache.js", timeout=15)
    resp.raise_for_status()
    VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    text = resp.text
    (VENDOR_DIR / "jsme.nocache.js").write_text(text, encoding="utf-8")

    # Find GWT strongName hashes referenced in jsme.nocache.js
    hashes = set(re.findall(r"[0-9A-F]{32}", text))
    for h in hashes:
        cache_name = f"{h}.cache.js"
        try:
            r = requests.get(f"{JSME_BASE}{cache_name}", timeout=15)
            if r.status_code == 200:
                (VENDOR_DIR / cache_name).write_bytes(r.content)
                print(f"  Fetched {cache_name}")
        except requests.RequestException:
            pass
    return (VENDOR_DIR / "jsme.nocache.js").exists()


def main() -> int:
    try:
        if _download_from_github_archive():
            return 0
    except Exception as exc:
        print(f"GitHub archive download failed ({exc}); trying direct fetch...")

    try:
        if _download_direct_nocache():
            return 0
    except Exception as exc:
        print(f"Could not download JSME ({exc}).")
        print("AmesDraw will fall back to CDN or the SMILES text box.")
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
