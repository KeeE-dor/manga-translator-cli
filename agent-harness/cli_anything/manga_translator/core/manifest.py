"""Ultra-low-token Compact TSV manifest export, deduplication, and atomic JSON apply."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.core.project import parse_pages_spec
from cli_anything.manga_translator.engines.mtu.reading_order import (
    _PANEL_CACHE as _PANEL_CACHE,
)
from cli_anything.manga_translator.engines.mtu.reading_order import (
    _PANEL_CACHE_MAX as _PANEL_CACHE_MAX,
)
from cli_anything.manga_translator.engines.mtu.reading_order import (
    _panel_center_and_area as _panel_center_and_area,
)
from cli_anything.manga_translator.engines.mtu.reading_order import (
    _sort_panels_reading_order as _sort_panels_reading_order,
)
from cli_anything.manga_translator.engines.mtu.reading_order import (
    _sort_valid_items_band_rtl as _sort_valid_items_band_rtl,
)
from cli_anything.manga_translator.engines.mtu.reading_order import (
    detect_manga_panels as detect_manga_panels,
)
from cli_anything.manga_translator.engines.mtu.reading_order import (
    order_regions_for_reading,
)

from .page_artifacts import _utc_now_iso
from .page_data import _is_page_font_scaling_locked as _is_page_font_scaling_locked
from .page_data import _read_page_json as _read_page_json
from .page_data import get_original_txt_paths as get_original_txt_paths
from .page_data import get_work_json_path as get_work_json_path
from .translation_audit import _RESIDUAL_KANA_RE as _RESIDUAL_KANA_RE
from .translation_audit import audit_project_translations as audit_project_translations
from .translation_context import build_prev_context_turns as build_prev_context_turns
from .translation_context import format_prev_context_block as format_prev_context_block
from .translation_context import load_context_size_default as load_context_size_default
from .translation_patch import _DEDUP_ID_RE as _DEDUP_ID_RE
from .translation_patch import _PAGE_HEADER_RE as _PAGE_HEADER_RE
from .translation_patch import _STYLE_FIELDS as _STYLE_FIELDS
from .translation_patch import _coerce_entry_dict as _coerce_entry_dict
from .translation_patch import apply_translations as apply_translations
from .translation_patch import parse_patch_text as parse_patch_text
from .translation_text import _LEXICAL_CATEGORIES as _LEXICAL_CATEGORIES
from .translation_text import _OPENCC_CACHE as _OPENCC_CACHE
from .translation_text import _TRAILING_CLOSERS as _TRAILING_CLOSERS
from .translation_text import (
    _TRAILING_REMOVABLE_PUNCT_CHARS as _TRAILING_REMOVABLE_PUNCT_CHARS,
)
from .translation_text import _convert_zh_script as _convert_zh_script
from .translation_text import _has_terminal_punctuation as _has_terminal_punctuation
from .translation_text import _load_postprocess_flags as _load_postprocess_flags
from .translation_text import _normalize_source_text as _normalize_source_text
from .translation_text import _remove_trailing_period as _remove_trailing_period
from .translation_text import _split_text_tail as _split_text_tail
from .translation_text import clean_translation_text as clean_translation_text
from .translation_text import escape_tsv_field as escape_tsv_field
from .translation_text import format_compact_tsv as format_compact_tsv
from .translation_text import is_punctuation_only as is_punctuation_only
from .translation_text import unescape_tsv_field as unescape_tsv_field


def _extract_region_line_count(reg: dict[str, Any]) -> int:
    """Prefer ``estimated_line_count`` (accurate for single-box OCR/detectors like koharu/hayai)."""
    est = reg.get("estimated_line_count")
    try:
        est_int = int(est) if est is not None and not isinstance(est, bool) else 0
    except (TypeError, ValueError):
        est_int = 0
    if est_int >= 1:
        return est_int
    reg_lines = reg.get("lines")
    return len(reg_lines) if isinstance(reg_lines, list) and reg_lines else 1


def export_manifest(
    project: dict[str, Any],
    *,
    pages_spec: Optional[str] = None,
    untranslated_only: bool = True,
    dedup: bool = True,
    skip_punct: bool = True,
    with_meta: bool = False,
    include_line_counts: bool = False,
) -> dict[str, Any]:
    """Export minimal, mask-free translation entries as Compact TSV + dedup metadata.

    Updates ``project["dedup_state"]`` in place so a subsequent ``text apply`` call can
    expand ``#D`` entries and fill punctuation passthrough bubbles without extra files.
    """
    pages = project.get("pages") or []
    selected_indices = parse_pages_spec(pages_spec, len(pages))

    candidates: list[tuple[int, int, str, dict[str, Any]]] = []
    punct_passthrough: dict[str, str] = {}
    meta_by_page: dict[str, list[dict[str, Any]]] = {}

    for page_idx in selected_indices:
        page = pages[page_idx]
        image_path = page.get("image_path", "")
        json_path = Path(page["json_path"]) if page.get("json_path") else get_work_json_path(image_path)
        if not json_path.is_file():
            continue
        _root, _img_key, _entry, regions = _read_page_json(json_path)
        page_meta: list[dict[str, Any]] = []

        for region_id in order_regions_for_reading(regions, image_path=image_path):
            if not (0 <= region_id < len(regions)):
                continue
            region = regions[region_id]
            if not isinstance(region, dict):
                continue
            src_text = str(region.get("text") or "")
            existing_trans = str(region.get("translation") or "").strip()
            if untranslated_only and existing_trans:
                continue
            if not src_text.strip():
                continue

            if skip_punct and is_punctuation_only(src_text):
                punct_passthrough[f"{page_idx}:{region_id}"] = src_text
                continue

            candidates.append((page_idx, region_id, src_text, region))
            if with_meta:
                page_meta.append(
                    {
                        "region_id": region_id,
                        "direction": region.get("direction", "auto"),
                        "angle": region.get("angle", 0),
                        "font_size": region.get("font_size"),
                        "char_len": len(src_text.strip()),
                    }
                )
        if with_meta and page_meta:
            meta_by_page[str(page_idx)] = page_meta

    dedup_map: dict[str, list[list[int]]] = {}
    dedup_texts: dict[str, str] = {}
    dedup_line_counts: dict[str, int] = {}
    norm_to_did: dict[str, str] = {}

    if dedup:
        counts: dict[str, int] = {}
        first_sample: dict[str, str] = {}
        first_lines: dict[str, int] = {}
        for _pidx, _rid, src_text, reg in candidates:
            norm = _normalize_source_text(src_text)
            counts[norm] = counts.get(norm, 0) + 1
            first_sample.setdefault(norm, src_text.strip())
            lc = _extract_region_line_count(reg)
            first_lines.setdefault(norm, lc)

        dedup_counter = 0
        for _pidx, _rid, src_text, _reg in candidates:
            norm = _normalize_source_text(src_text)
            if counts[norm] >= 2 and norm not in norm_to_did:
                did = f"D{dedup_counter}"
                dedup_counter += 1
                norm_to_did[norm] = did
                dedup_texts[did] = first_sample[norm]
                dedup_line_counts[did] = first_lines.get(norm, 1)
                dedup_map[did] = []

    page_entries: dict[int, list[tuple[int, str]]] = {}
    page_line_counts: dict[int, dict[int, int]] = {}
    dedup_saved_regions = 0
    for page_idx, region_id, src_text, reg in candidates:
        norm = _normalize_source_text(src_text)
        lc = _extract_region_line_count(reg)
        if dedup and norm in norm_to_did:
            did = norm_to_did[norm]
            dedup_map[did].append([page_idx, region_id])
            dedup_saved_regions += 1
        else:
            page_entries.setdefault(page_idx, []).append((region_id, src_text.strip()))
            page_line_counts.setdefault(page_idx, {})[region_id] = lc

    tsv = format_compact_tsv(
        dedup_texts,
        page_entries,
        dedup_line_counts=dedup_line_counts if include_line_counts else None,
        page_line_counts=page_line_counts if include_line_counts else None,
    )
    project["dedup_state"] = {
        "dedup_map": dedup_map,
        "dedup_texts": dedup_texts,
        "punct_passthrough": punct_passthrough,
        "last_exported_at": _utc_now_iso(),
    }

    result: dict[str, Any] = {
        "ok": True,
        "pages": selected_indices,
        "total_candidates": len(candidates),
        "dedup_count": len(dedup_texts),
        "dedup_saved_regions": max(0, dedup_saved_regions - len(dedup_texts)),
        "punct_skipped": len(punct_passthrough),
        "dedup_map": dedup_map,
        "dedup_texts": dedup_texts,
        "punct_passthrough": punct_passthrough,
        "tsv": tsv,
        "entries": {
            "dedup": dedup_texts,
            "dedup_lines": dedup_line_counts,
            "pages": {
                str(pidx): [
                    {"id": rid, "text": txt, "lines": (page_line_counts.get(pidx) or {}).get(rid, 1)}
                    for rid, txt in rows
                ]
                for pidx, rows in sorted(page_entries.items())
            },
        },
    }
    if with_meta:
        result["meta"] = meta_by_page
    return result
