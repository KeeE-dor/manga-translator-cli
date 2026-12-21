"""Page data."""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any


def get_work_json_path(image_path: str) -> Path:
    """Return the canonical ``manga_translator_work/json/<stem>_translations.json`` path."""
    img = Path(image_path).expanduser().resolve()
    canonical = img.parent / "manga_translator_work" / "json" / f"{img.stem}_translations.json"
    if canonical.is_file():
        return canonical
    legacy = img.parent / f"{img.stem}_translations.json"
    if legacy.is_file():
        return legacy
    return canonical


def get_original_txt_paths(image_path: str) -> list[Path]:
    """Return existing ``manga_translator_work/originals/<stem>_original.*`` files for an image."""
    img = Path(image_path).expanduser().resolve()
    originals_dir = img.parent / "manga_translator_work" / "originals"
    if not originals_dir.is_dir():
        return []
    hits = sorted(originals_dir.glob(f"{glob.escape(img.stem)}_original.*"))
    return [p for p in hits if p.is_file()]


def _read_page_json(json_path: Path) -> tuple[dict[str, Any], str, dict[str, Any], list[dict[str, Any]]]:
    """Load a page ``*_translations.json`` file returning root, image_key, entry, and regions."""
    with open(json_path, "r", encoding="utf-8") as handle:
        root = json.load(handle)
    if not isinstance(root, dict) or not root:
        raise ValueError(f"Invalid translations JSON: {json_path}")
    image_key = next(iter(root.keys()))
    entry = root[image_key]
    if isinstance(entry, list):
        entry = {"regions": entry}
        root[image_key] = entry
    if not isinstance(entry, dict):
        raise ValueError(f"Invalid image entry in JSON: {json_path}")
    regions = entry.get("regions")
    if not isinstance(regions, list):
        raise ValueError(f"Missing 'regions' list in JSON: {json_path}")
    return root, image_key, entry, regions


def _is_page_font_scaling_locked(entry: dict[str, Any]) -> bool:
    """Return True if a manual editor flag locks ``skip_font_scaling`` on this page."""
    return bool(
        entry.get("editor_locked")
        or entry.get("skip_font_scaling_locked")
        or entry.get("lock_font_scaling")
        or entry.get("manual_font_scaling_locked")
    )
