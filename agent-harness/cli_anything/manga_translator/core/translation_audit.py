"""Translation audit."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from .page_data import _read_page_json, get_work_json_path
from .translation_text import is_punctuation_only

_RESIDUAL_KANA_RE = re.compile(r"[\u3041-\u3096\u30A1-\u30FA]+")


def audit_project_translations(
    project: dict[str, Any],
    *,
    target_lang: str = "CHS",
    page_indices: Optional[list[int]] = None,
) -> dict[str, Any]:
    """Audit translated regions for empty translations and residual Japanese kana."""
    pages = project.get("pages") or []
    if page_indices is None:
        selected = list(range(len(pages)))
    else:
        selected = [int(i) for i in page_indices if 0 <= int(i) < len(pages)]

    norm_target = str(target_lang or "CHS").strip().upper()
    skip_kana_check = norm_target in {"JPN", "JA", "JP", "JAPANESE"}

    pages_checked = 0
    pages_skipped_missing_json = 0
    regions_checked = 0
    empty_count = 0
    residual_kana_count = 0
    issues: list[dict[str, Any]] = []

    for pidx in selected:
        page = pages[pidx]
        if not isinstance(page, dict):
            continue
        image_path = str(page.get("image_path") or "")
        json_path = Path(page["json_path"]) if page.get("json_path") else get_work_json_path(image_path)
        if not json_path.is_file():
            pages_skipped_missing_json += 1
            continue
        try:
            _root, _img_key, _entry, regions = _read_page_json(json_path)
        except Exception:
            continue
        pages_checked += 1
        for rid, reg in enumerate(regions):
            if not isinstance(reg, dict):
                continue
            src = str(reg.get("text") or "").strip()
            if not src or is_punctuation_only(src):
                continue
            regions_checked += 1
            trans = str(reg.get("translation") or "").strip()
            if not trans:
                empty_count += 1
                issues.append(
                    {
                        "page_index": pidx,
                        "region_id": rid,
                        "kind": "empty_translation",
                        "source": src,
                    }
                )
            elif not skip_kana_check:
                matches = _RESIDUAL_KANA_RE.findall(trans)
                if matches:
                    residual_kana_count += 1
                    issues.append(
                        {
                            "page_index": pidx,
                            "region_id": rid,
                            "kind": "residual_kana",
                            "source": src,
                            "translation": trans,
                            "kana_matches": matches,
                        }
                    )

    total_issues = empty_count + residual_kana_count
    return {
        "ok": total_issues == 0,
        "target_lang": norm_target,
        "pages_checked": pages_checked,
        "pages_skipped_missing_json": pages_skipped_missing_json,
        "regions_checked": regions_checked,
        "empty_count": empty_count,
        "residual_kana_count": residual_kana_count,
        "total_issues": total_issues,
        "issues": issues,
    }
