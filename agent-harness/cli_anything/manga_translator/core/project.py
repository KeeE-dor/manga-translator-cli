"""Project creation, scanning, profiles, and persistence for manga-translator-ui-cli."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.core.session import _locked_save_json

from .page_artifacts import _NATURAL_CHUNK_RE as _NATURAL_CHUNK_RE
from .page_artifacts import _SKIP_SUBDIRS as _SKIP_SUBDIRS
from .page_artifacts import SUPPORTED_EXTENSIONS as SUPPORTED_EXTENSIONS
from .page_artifacts import _infer_page_status as _infer_page_status
from .page_artifacts import _natural_sort_key as _natural_sort_key
from .page_artifacts import _utc_now_iso
from .page_artifacts import parse_pages_spec as parse_pages_spec
from .page_artifacts import read_page_regions as read_page_regions
from .page_artifacts import refresh_project_pages as refresh_project_pages
from .page_artifacts import resolve_page_artifacts as resolve_page_artifacts
from .page_artifacts import scan_input_images as scan_input_images
from .page_artifacts import validate_work_paths as validate_work_paths

SCHEMA_VERSION = 1


PROJECT_PROFILES: dict[str, dict[str, Any]] = {
    "default": {
        "name": "default",
        "description": "Inherit repository config/config.json settings without overrides.",
        "config_overrides": {},
    },
    "hayai_fast": {
        "name": "hayai_fast",
        "description": "Fast extraction profile using hayai_ocr_v2_7.",
        "config_overrides": {
            "ocr": {"ocr": "hayai_ocr_v2_7"},
        },
    },
    "baberu_jp": {
        "name": "baberu_jp",
        "description": "Japanese OCR profile using baberu_ocr.",
        "config_overrides": {
            "ocr": {"ocr": "baberu_ocr"},
        },
    },
    "hq_blur": {
        "name": "hq_blur",
        "description": "Blur inpainter profile with blur_radius=15.",
        "config_overrides": {
            "inpainter": {"inpainter": "blur", "blur_radius": 15},
        },
    },
}


def _empty_dedup_state() -> dict[str, Any]:
    """Return an empty cross-page deduplication and punctuation passthrough state."""
    return {
        "dedup_map": {},
        "dedup_texts": {},
        "punct_passthrough": {},
        "last_exported_at": None,
    }


def list_profiles() -> list[dict[str, Any]]:
    """Return available project profiles as a list of dictionaries."""
    return [copy.deepcopy(spec) for spec in PROJECT_PROFILES.values()]


def create_project(
    source_inputs: list[str],
    *,
    name: Optional[str] = None,
    profile: str = "default",
    config_overrides: Optional[dict[str, Any]] = None,
    output_path: Optional[str] = None,
) -> dict[str, Any]:
    """Create a new manga-translator project dictionary from input files/directories.

    Args:
        source_inputs: One or more image paths or directories to scan.
        name: Optional display name for the project.
        profile: Profile name from ``PROJECT_PROFILES``.
        config_overrides: Additional nested overrides merged on top of the profile.
        output_path: Optional JSON file path to immediately persist the new project.

    Returns:
        Project dictionary conforming to ``schema_version == 1``.
    """
    if profile not in PROJECT_PROFILES:
        raise ValueError(f"Unknown profile '{profile}'. Available profiles: {', '.join(sorted(PROJECT_PROFILES))}")

    images = scan_input_images(source_inputs)
    if not images:
        raise ValueError("No supported image files found in the provided input paths.")

    validate_work_paths(images)
    now = _utc_now_iso()
    merged_overrides = copy.deepcopy(PROJECT_PROFILES[profile]["config_overrides"])
    if config_overrides:
        for key, value in config_overrides.items():
            if isinstance(value, dict) and isinstance(merged_overrides.get(key), dict):
                merged_overrides[key].update(copy.deepcopy(value))
            else:
                merged_overrides[key] = copy.deepcopy(value)

    resolved_name = name or (Path(source_inputs[0]).resolve().name if source_inputs else "manga_project")
    pages: list[dict[str, Any]] = []
    for idx, img_path in enumerate(images):
        artifacts = resolve_page_artifacts(img_path)
        status = _infer_page_status(
            str(img_path),
            artifacts["json_path"],
            artifacts["output_path"],
            artifacts["inpainted_path"],
        )
        pages.append(
            {
                "page_index": idx,
                "image_path": str(img_path),
                "json_path": artifacts["json_path"],
                "output_path": artifacts["output_path"],
                "inpainted_path": artifacts["inpainted_path"],
                "status": status,
            }
        )

    project: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "name": resolved_name,
        "profile": profile,
        "created_at": now,
        "updated_at": now,
        "source_inputs": [str(Path(p).expanduser().resolve()) for p in source_inputs],
        "config_overrides": merged_overrides,
        "pages": pages,
        "dedup_state": _empty_dedup_state(),
        "glossary": {},
    }

    if output_path:
        save_project(project, output_path)
    return project


def open_project(path: str | Path) -> dict[str, Any]:
    """Load and validate an existing project JSON file."""
    project_path = Path(path).expanduser().resolve()
    if not project_path.is_file():
        raise FileNotFoundError(f"Project file not found: {project_path}")

    with open(project_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid project file structure: {project_path}")
    if "pages" not in data or not isinstance(data["pages"], list):
        raise ValueError(f"Project file is missing a valid 'pages' list: {project_path}")

    validate_work_paths([Path(page["image_path"]) for page in data["pages"] if page.get("image_path")])
    data.setdefault("schema_version", SCHEMA_VERSION)
    data.setdefault("profile", "default")
    data.setdefault("config_overrides", {})
    data.setdefault("dedup_state", _empty_dedup_state())
    data.setdefault("glossary", {})
    return data


def save_project(project: dict[str, Any], path: str | Path) -> Path:
    """Persist ``project`` atomically to ``path`` using locked JSON write."""
    project["updated_at"] = _utc_now_iso()
    target = Path(path).expanduser().resolve()
    _locked_save_json(target, project, ensure_ascii=False, indent=2)
    return target


def project_info(project: dict[str, Any], project_path: Optional[Path] = None) -> dict[str, Any]:
    """Return a concise summary dictionary describing a loaded project."""
    pages = project.get("pages", [])
    status_counts: dict[str, int] = {}
    for page in pages:
        status = str(page.get("status") or "pending")
        status_counts[status] = status_counts.get(status, 0) + 1

    dedup_state = project.get("dedup_state") or {}
    return {
        "schema_version": project.get("schema_version", SCHEMA_VERSION),
        "name": project.get("name", ""),
        "project_path": str(project_path) if project_path else None,
        "profile": project.get("profile", "default"),
        "created_at": project.get("created_at"),
        "updated_at": project.get("updated_at"),
        "source_inputs": list(project.get("source_inputs") or []),
        "page_count": len(pages),
        "status_counts": status_counts,
        "config_overrides": copy.deepcopy(project.get("config_overrides") or {}),
        "dedup_keys": len(dedup_state.get("dedup_map") or {}),
        "punct_passthrough_count": len(dedup_state.get("punct_passthrough") or {}),
        "glossary_terms": len(project.get("glossary") or {}),
    }
