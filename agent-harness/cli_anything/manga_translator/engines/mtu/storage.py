"""MTU project, style, session, and page-manifest storage wrappers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.contracts.models import TextBlock
from cli_anything.manga_translator.core.manifest import (
    _read_page_json,
    apply_translations,
    audit_project_translations,
    build_prev_context_turns,
    clean_translation_text,
    escape_tsv_field,
    export_manifest,
    format_compact_tsv,
    format_prev_context_block,
    get_original_txt_paths,
    get_work_json_path,
    is_punctuation_only,
    load_context_size_default,
    parse_patch_text,
    unescape_tsv_field,
)
from cli_anything.manga_translator.core.project import (
    PROJECT_PROFILES,
    SCHEMA_VERSION,
    SUPPORTED_EXTENSIONS,
    create_project,
    list_profiles,
    open_project,
    parse_pages_spec,
    save_project,
    scan_input_images,
)
from cli_anything.manga_translator.core.session import (
    Session,
    _locked_save_json,
    capture_page_snapshot,
)
from cli_anything.manga_translator.core.styles import (
    apply_style_to_region,
    load_style_presets,
)
from cli_anything.manga_translator.engines.mtu.reading_order import (
    detect_manga_panels,
    order_regions_for_reading,
)


def _compute_xyxy(lines: Any) -> Optional[tuple[float, float, float, float]]:
    if not isinstance(lines, list) or not lines:
        return None
    xs: list[float] = []
    ys: list[float] = []
    for poly in lines:
        if not isinstance(poly, (list, tuple)):
            continue
        for pt in poly:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                try:
                    xs.append(float(pt[0]))
                    ys.append(float(pt[1]))
                except (TypeError, ValueError):
                    continue
    if not xs or not ys:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def read_page_blocks(
    image_path: str | Path,
    *,
    ordered: bool = True,
    right_to_left: bool = True,
) -> list[TextBlock]:
    """Read MTU ``*_translations.json`` regions for an image as neutral ``TextBlock`` items."""
    img_str = str(image_path)
    json_path = get_work_json_path(img_str)
    if not json_path.is_file():
        return []
    _root, _img_key, _entry, regions = _read_page_json(json_path)
    indices = (
        order_regions_for_reading(regions, right_to_left=right_to_left, image_path=img_str)
        if ordered
        else list(range(len(regions)))
    )
    blocks: list[TextBlock] = []
    for rid in indices:
        if not (0 <= rid < len(regions)):
            continue
        reg = regions[rid]
        if not isinstance(reg, dict):
            continue
        lines = reg.get("lines") if isinstance(reg.get("lines"), list) else []
        font_size_raw = reg.get("font_size")
        try:
            font_size = int(font_size_raw) if font_size_raw is not None else None
        except (TypeError, ValueError):
            font_size = None
        try:
            angle = float(reg.get("angle", 0.0) or 0.0)
        except (TypeError, ValueError):
            angle = 0.0
        blocks.append(
            TextBlock(
                text=str(reg.get("text") or ""),
                translation=str(reg.get("translation") or ""),
                lines=list(lines),
                xyxy=_compute_xyxy(lines),
                angle=angle,
                font_size=font_size,
                direction=str(reg["direction"]) if reg.get("direction") is not None else None,
                alignment=str(reg["alignment"]) if reg.get("alignment") is not None else None,
                fg_color=str(reg["font_color"]) if reg.get("font_color") is not None else None,
                bg_color=str(reg["stroke_color"]) if reg.get("stroke_color") is not None else None,
                metadata={"region_id": rid, "json_path": str(json_path)},
            )
        )
    return blocks


read_page_json = _read_page_json

__all__ = [
    "PROJECT_PROFILES",
    "SCHEMA_VERSION",
    "SUPPORTED_EXTENSIONS",
    "Session",
    "_locked_save_json",
    "_read_page_json",
    "apply_style_to_region",
    "apply_translations",
    "audit_project_translations",
    "build_prev_context_turns",
    "capture_page_snapshot",
    "clean_translation_text",
    "create_project",
    "detect_manga_panels",
    "escape_tsv_field",
    "export_manifest",
    "format_compact_tsv",
    "format_prev_context_block",
    "get_original_txt_paths",
    "get_work_json_path",
    "is_punctuation_only",
    "list_profiles",
    "load_context_size_default",
    "load_style_presets",
    "open_project",
    "order_regions_for_reading",
    "parse_pages_spec",
    "parse_patch_text",
    "read_page_blocks",
    "read_page_json",
    "save_project",
    "scan_input_images",
    "unescape_tsv_field",
]
