"""Page artifacts."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path
from typing import Any, Optional

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})

_SKIP_SUBDIRS: frozenset[str] = frozenset({"chinese", "manga_translator_work", ".git", "__pycache__"})
_NATURAL_CHUNK_RE = re.compile(r"(\d+)")


def _natural_sort_key(path: Path) -> list[Any]:
    """Build a case-insensitive natural sort key splitting numeric runs as integers."""
    text = path.name.lower()
    return [int(part) if part.isdigit() else part for part in _NATURAL_CHUNK_RE.split(text)]


def scan_input_images(inputs: list[str]) -> list[Path]:
    """Expand files and directories into a naturally sorted, deduplicated image list.

    Subdirectories named ``Chinese``, ``chinese``, ``manga_translator_work``, or ``.git``
    are skipped during recursion unless directly supplied as the root input directory.
    """
    collected: list[Path] = []
    seen: set[str] = set()

    def _add_if_image(candidate: Path) -> None:
        if candidate.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return
        resolved = candidate.resolve()
        norm_key = os.path.normcase(str(resolved))
        if norm_key not in seen:
            seen.add(norm_key)
            collected.append(resolved)

    for raw_input in inputs:
        target = Path(raw_input).expanduser()
        if not target.exists():
            raise FileNotFoundError(f"Input path does not exist: {raw_input}")

        if target.is_file():
            _add_if_image(target)
            continue

        root_dir = target.resolve()
        dir_images: list[Path] = []
        for current_root, dirnames, filenames in os.walk(root_dir):
            current_path = Path(current_root).resolve()
            # Skip generated/internal subdirectories, but never skip the root explicitly passed by user.
            dirnames[:] = sorted(
                [
                    d
                    for d in dirnames
                    if d.lower() not in _SKIP_SUBDIRS or (current_path / d).resolve() == root_dir
                ],
                key=lambda name: [int(p) if p.isdigit() else p.lower() for p in _NATURAL_CHUNK_RE.split(name)],
            )
            for fname in sorted(
                filenames,
                key=lambda name: [int(p) if p.isdigit() else p.lower() for p in _NATURAL_CHUNK_RE.split(name)],
            ):
                candidate = current_path / fname
                if candidate.suffix.lower() in SUPPORTED_EXTENSIONS:
                    dir_images.append(candidate)

        dir_images.sort(
            key=lambda p: (
                [
                    int(x) if x.isdigit() else x.lower()
                    for x in _NATURAL_CHUNK_RE.split(str(p.relative_to(root_dir)))
                ]
            )
        )
        for img in dir_images:
            _add_if_image(img)

    return collected


def resolve_page_artifacts(
    image_path: str | Path, *, output_format: Optional[str] = None
) -> dict[str, Optional[str]]:
    """Compute canonical work JSON, inpainted image, and Chinese output paths for one page."""
    img = Path(image_path).expanduser().resolve()
    parent = img.parent
    work_dir = parent / "manga_translator_work"

    canonical_json = work_dir / "json" / f"{img.stem}_translations.json"
    legacy_json = parent / f"{img.stem}_translations.json"
    json_path: Optional[str]
    if canonical_json.is_file():
        json_path = str(canonical_json)
    elif legacy_json.is_file():
        json_path = str(legacy_json)
    else:
        json_path = str(canonical_json)

    inpainted_candidate = work_dir / "inpainted" / f"{img.stem}_inpainted{img.suffix}"
    inpainted_path = str(inpainted_candidate) if inpainted_candidate.is_file() else None

    chinese_dir = parent if parent.name.lower() == "chinese" else parent / "Chinese"
    out_ext = f".{output_format.lstrip('.')}" if output_format and output_format.lower() != "none" else img.suffix
    output_candidate = chinese_dir / f"{img.stem}{out_ext}"
    output_path = str(output_candidate) if output_candidate.is_file() else None

    return {
        "json_path": json_path,
        "inpainted_path": inpainted_path,
        "output_path": output_path,
    }


def validate_work_paths(images: list[Path]) -> None:
    owners: dict[Path, Path] = {}
    for image in images:
        key = image.resolve().with_suffix("")
        previous = owners.setdefault(key, image)
        if previous != image:
            raise ValueError(f"Shared translation JSON for {previous} and {image}. Rename one image.")


def read_page_regions(path: Path) -> Optional[list[dict[str, Any]]]:
    """Return None for missing or malformed data, [] for a valid blank page."""
    try:
        root = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(root, dict) or not root:
        return None
    entry = next(iter(root.values()))
    regions = entry.get("regions") if isinstance(entry, dict) else entry
    if not isinstance(regions, list) or not all(isinstance(r, dict) for r in regions):
        return None
    return regions


def _infer_page_status(
    image_path: str, json_path: Optional[str], output_path: Optional[str], inpainted_path: Optional[str]
) -> str:
    """Infer a concise lifecycle status label for a project page."""
    regions = None
    if json_path and Path(json_path).is_file():
        regions = read_page_regions(Path(json_path))
        if regions is None:
            return "corrupted"
    if output_path and Path(output_path).is_file():
        return "rendered"
    if regions is not None:
        translated = sum(bool(str(reg.get("translation") or "").strip()) for reg in regions)
        if translated:
            return "translated" if translated == len(regions) else "partial"
        return "extracted"
    if inpainted_path and Path(inpainted_path).is_file():
        return "inpainted"
    if Path(image_path).is_file():
        return "pending"
    return "missing"


def refresh_project_pages(project: dict[str, Any]) -> dict[str, Any]:
    """Refresh on-disk artifact paths and statuses for all pages in ``project``."""
    fmt = ((project.get("config_overrides") or {}).get("cli") or {}).get("format")
    for page in project.get("pages", []):
        img_path = page.get("image_path", "")
        if not img_path:
            continue
        artifacts = resolve_page_artifacts(img_path, output_format=fmt)
        page["json_path"] = artifacts["json_path"]
        for key in ("inpainted_path", "output_path"):
            existing = page.get(key)
            if not existing or not Path(existing).is_file():
                page[key] = artifacts[key]
        page["status"] = _infer_page_status(
            img_path,
            page.get("json_path"),
            page.get("output_path"),
            page.get("inpainted_path"),
        )
    project["updated_at"] = _utc_now_iso()
    return project


def parse_pages_spec(spec: Optional[str], total_pages: int) -> list[int]:
    """Parse a page selection expression such as ``"0,2-4"`` into sorted page indices."""
    if not spec or not spec.strip():
        return list(range(total_pages))

    indices: set[int] = set()
    for token in spec.split(","):
        part = token.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            left, right = bounds[0].strip(), bounds[1].strip()
            if not left.isdigit() or not right.isdigit():
                raise ValueError(
                    f"Invalid page range '{part}' in specification '{spec}'. Expected non-negative integers."
                )
            start, end = int(left), int(right)
            if start > end:
                start, end = end, start
            indices.update(range(start, min(end + 1, total_pages)))
        else:
            if not part.isdigit():
                raise ValueError(
                    f"Invalid page index '{part}' in specification '{spec}'. Expected non-negative integer."
                )
            idx = int(part)
            if 0 <= idx < total_pages:
                indices.add(idx)

    if not indices and total_pages > 0:
        raise ValueError(f"Page specification '{spec}' matched no valid pages (0..{total_pages - 1}).")
    return sorted(indices)


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
