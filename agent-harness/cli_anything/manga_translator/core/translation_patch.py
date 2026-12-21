"""Translation patch."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.core.session import Session, _locked_save_json
from cli_anything.manga_translator.core.styles import (
    apply_style_to_region,
    load_style_presets,
)

from .page_artifacts import _utc_now_iso
from .page_data import (
    _is_page_font_scaling_locked,
    _read_page_json,
    get_original_txt_paths,
    get_work_json_path,
)
from .translation_text import (
    _load_postprocess_flags,
    clean_translation_text,
    unescape_tsv_field,
)

_DEDUP_ID_RE = re.compile(r"^D(\d+)$")
_PAGE_HEADER_RE = re.compile(r"^#P(\d+)$")
_STYLE_FIELDS = frozenset(
    {
        "font_family",
        "font_size",
        "font_color",
        "fg_colors",
        "stroke_color",
        "bg_colors",
        "stroke_width",
        "line_spacing",
        "letter_spacing",
        "direction",
        "alignment",
        "angle",
    }
)


def _coerce_entry_dict(value: Any) -> dict[str, Any]:
    """Normalize a JSON patch entry (string or dict) into a standard dict."""
    if isinstance(value, str):
        return {"translation": unescape_tsv_field(value)}
    if isinstance(value, dict):
        item = dict(value)
        if "translation" in item and isinstance(item["translation"], str):
            item["translation"] = unescape_tsv_field(item["translation"])
        return item
    return {"translation": str(value)}


def parse_patch_text(content: str) -> dict[str, Any]:
    """Parse either Compact TSV or JSON patch content into normalized dedup/page updates.

    TSV supports optional third-column style preset names (``id<TAB>translation<TAB>preset``).
    Literal ``\\n`` sequences are unescaped into real newlines.
    """
    stripped = str(content or "").lstrip("\ufeff").strip()
    dedup_out: dict[str, dict[str, Any]] = {}
    pages_out: dict[int, dict[int, dict[str, Any]]] = {}

    if not stripped:
        return {"dedup": dedup_out, "pages": pages_out}

    if stripped.startswith("{") or stripped.startswith("["):
        data = json.loads(stripped)
        if isinstance(data, dict):
            if "dedup" in data and isinstance(data["dedup"], dict):
                for did, val in data["dedup"].items():
                    dedup_out[str(did).strip()] = _coerce_entry_dict(val)
            if "pages" in data and isinstance(data["pages"], dict):
                for pkey, regions_map in data["pages"].items():
                    page_idx = int(pkey)
                    if isinstance(regions_map, dict):
                        for rkey, val in regions_map.items():
                            pages_out.setdefault(page_idx, {})[int(rkey)] = _coerce_entry_dict(val)
                    elif isinstance(regions_map, list):
                        for row in regions_map:
                            if isinstance(row, dict) and "id" in row:
                                pages_out.setdefault(page_idx, {})[int(row["id"])] = _coerce_entry_dict(row)
            if "translations" in data and isinstance(data["translations"], list):
                for row in data["translations"]:
                    if not isinstance(row, dict):
                        continue
                    raw_id = str(row.get("id", "")).strip()
                    if _DEDUP_ID_RE.match(raw_id):
                        dedup_out[raw_id] = _coerce_entry_dict(row)
                    elif ":" in raw_id:
                        p_str, r_str = raw_id.split(":", 1)
                        pages_out.setdefault(int(p_str), {})[int(r_str)] = _coerce_entry_dict(row)
            for key, val in data.items():
                if key in {"dedup", "pages", "translations"}:
                    continue
                k_str = str(key).strip()
                if _DEDUP_ID_RE.match(k_str):
                    dedup_out[k_str] = _coerce_entry_dict(val)
                elif ":" in k_str:
                    p_str, r_str = k_str.split(":", 1)
                    if p_str.isdigit() and r_str.isdigit():
                        pages_out.setdefault(int(p_str), {})[int(r_str)] = _coerce_entry_dict(val)
        return {"dedup": dedup_out, "pages": pages_out}

    mode: Optional[str] = None
    current_page: Optional[int] = None
    for raw_line in stripped.splitlines():
        line = raw_line.strip("\r")
        if not line.strip():
            continue
        if line.strip().startswith("//") or line.strip().startswith("# "):
            continue
        if line.strip() == "#D":
            mode = "dedup"
            current_page = None
            continue
        page_match = _PAGE_HEADER_RE.match(line.strip())
        if page_match:
            mode = "page"
            current_page = int(page_match.group(1))
            pages_out.setdefault(current_page, {})
            continue

        parts = line.split("\t")
        if len(parts) < 2:
            continue
        raw_id = parts[0].strip()
        # Tolerate models accidentally echoing the optional L<n> line-count column.
        if len(parts) >= 3 and re.match(r"^L\d+$", parts[1].strip()):
            translation = unescape_tsv_field(parts[2])
            preset_col = parts[3].strip() if len(parts) >= 4 else ""
        else:
            translation = unescape_tsv_field(parts[1])
            preset_col = parts[2].strip() if len(parts) >= 3 else ""
        entry: dict[str, Any] = {"translation": translation}
        if preset_col:
            entry["style_preset"] = preset_col

        if _DEDUP_ID_RE.match(raw_id) or mode == "dedup":
            dedup_out[raw_id] = entry
        elif mode == "page" and current_page is not None and raw_id.isdigit():
            pages_out.setdefault(current_page, {})[int(raw_id)] = entry
        elif ":" in raw_id:
            p_str, r_str = raw_id.split(":", 1)
            if p_str.isdigit() and r_str.isdigit():
                pages_out.setdefault(int(p_str), {})[int(r_str)] = entry

    return {"dedup": dedup_out, "pages": pages_out}


def apply_translations(
    project: dict[str, Any],
    patch: dict[str, Any],
    *,
    keep_original_txt: bool = False,
    styles_presets: Optional[dict[str, dict[str, Any]]] = None,
    session: Optional[Session] = None,
    postprocess: bool = True,
) -> dict[str, Any]:
    """Expand dedup/punctuation mappings and atomically write translations to page JSONs.

    Preserves all mask and editor overlay fields (``mask_raw``, ``mask_is_refined``,
    ``paint_overlay``, ``stamp_overlay``, ``paste_overlays``, image dimensions, etc.).
    Removes stale ``originals/<stem>_original.*`` files unless ``keep_original_txt=True``.
    """
    dedup_state = project.get("dedup_state") or {}
    dedup_map: dict[str, list[list[int]]] = dedup_state.get("dedup_map") or {}
    punct_map: dict[str, str] = dedup_state.get("punct_passthrough") or {}

    presets = styles_presets if styles_presets is not None else load_style_presets()
    rm_period, to_simp, to_trad = _load_postprocess_flags() if postprocess else (False, False, False)

    per_page_updates: dict[int, dict[int, dict[str, Any]]] = {}
    dedup_expanded = 0
    missing: list[str] = []

    patch_dedup = patch.get("dedup") or {}
    for did, targets in dedup_map.items():
        if did not in patch_dedup:
            missing.append(did)
            continue
        entry = patch_dedup[did]
        for pair in targets:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            pidx, rid = int(pair[0]), int(pair[1])
            per_page_updates.setdefault(pidx, {})[rid] = dict(entry)
            dedup_expanded += 1

    # Also allow explicit page entries to override dedup entries cleanly.
    patch_pages = patch.get("pages") or {}
    for pidx_raw, region_updates in patch_pages.items():
        pidx = int(pidx_raw)
        for rid_raw, entry in (region_updates or {}).items():
            rid = int(rid_raw)
            per_page_updates.setdefault(pidx, {})[rid] = dict(entry)

    punct_targets: dict[int, dict[int, str]] = {}
    for key, text in punct_map.items():
        if ":" not in key:
            continue
        p_str, r_str = key.split(":", 1)
        if p_str.isdigit() and r_str.isdigit():
            punct_targets.setdefault(int(p_str), {})[int(r_str)] = text

    pages = project.get("pages") or []
    touched_indices = sorted(set(per_page_updates.keys()) | set(punct_targets.keys()))

    json_paths_to_snapshot: list[Path] = []
    for pidx in touched_indices:
        if 0 <= pidx < len(pages):
            page = pages[pidx]
            jp = Path(page["json_path"]) if page.get("json_path") else get_work_json_path(page["image_path"])
            if jp.is_file():
                json_paths_to_snapshot.append(jp)
    if session is not None and json_paths_to_snapshot:
        session.snapshot("text_apply", page_files=json_paths_to_snapshot)

    pages_updated = 0
    regions_updated = 0
    punct_filled = 0
    original_txt_removed = 0

    for pidx in touched_indices:
        if not (0 <= pidx < len(pages)):
            missing.append(f"page:{pidx}")
            continue
        page = pages[pidx]
        image_path = page.get("image_path", "")
        json_path = Path(page["json_path"]) if page.get("json_path") else get_work_json_path(image_path)
        if not json_path.is_file():
            missing.append(f"json:{pidx}")
            continue

        root, _img_key, entry, regions = _read_page_json(json_path)
        page_changed = False

        for rid, upd in sorted((per_page_updates.get(pidx) or {}).items()):
            if not (0 <= rid < len(regions)) or not isinstance(regions[rid], dict):
                missing.append(f"{pidx}:{rid}")
                continue
            region = regions[rid]
            if "translation" in upd:
                cleaned = clean_translation_text(
                    str(region.get("text") or ""),
                    str(upd["translation"]),
                    remove_trailing_period=rm_period,
                    convert_to_simplified=to_simp,
                    convert_to_traditional=to_trad,
                )
                region["translation"] = cleaned
            preset_name = upd.get("style_preset")
            if preset_name and preset_name in presets:
                apply_style_to_region(region, presets[preset_name])
            style_patch = {k: v for k, v in upd.items() if k in _STYLE_FIELDS}
            if style_patch:
                apply_style_to_region(region, style_patch)
            regions_updated += 1
            page_changed = True

        for rid, punct_text in sorted((punct_targets.get(pidx) or {}).items()):
            if rid in (per_page_updates.get(pidx) or {}):
                continue
            if not (0 <= rid < len(regions)) or not isinstance(regions[rid], dict):
                continue
            region = regions[rid]
            if not str(region.get("translation") or "").strip():
                region["translation"] = punct_text
                punct_filled += 1
                page_changed = True

        if page_changed:
            if not _is_page_font_scaling_locked(entry):
                entry["skip_font_scaling"] = False
            entry["skip_text_replacements"] = False
            _locked_save_json(json_path, root, ensure_ascii=False, indent=2)
            pages_updated += 1

            translated_count = sum(
                1 for reg in regions if isinstance(reg, dict) and str(reg.get("translation") or "").strip()
            )
            page["json_path"] = str(json_path)
            if regions and translated_count == len(regions):
                page["status"] = "translated"
            elif translated_count > 0:
                page["status"] = "partial"

        if not keep_original_txt and image_path:
            for orig_txt in get_original_txt_paths(image_path):
                try:
                    orig_txt.unlink()
                    original_txt_removed += 1
                except OSError:
                    pass

    project["updated_at"] = _utc_now_iso()
    return {
        "ok": True,
        "pages_updated": pages_updated,
        "regions_updated": regions_updated,
        "dedup_expanded": dedup_expanded,
        "punct_filled": punct_filled,
        "original_txt_removed": original_txt_removed,
        "missing": missing,
    }
