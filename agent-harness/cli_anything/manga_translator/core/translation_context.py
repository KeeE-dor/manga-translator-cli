"""Translation context."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.engines.mtu.reading_order import (
    order_regions_for_reading,
)

from .page_data import _read_page_json, get_work_json_path
from .translation_text import escape_tsv_field
from .translation_text import format_compact_tsv as format_compact_tsv


def load_context_size_default(repo_root: Optional[Path] = None) -> int:
    """Read ``cli.context_size`` from ``config/config.json`` (fallback ``3``, clamped ``>= 0``)."""
    try:
        from cli_anything.manga_translator.utils.manga_backend import find_repo_root

        root = repo_root if repo_root is not None else find_repo_root()
        cfg_path = root / "config" / "config.json"
        if cfg_path.is_file():
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cli_cfg = data.get("cli")
                if isinstance(cli_cfg, dict) and "context_size" in cli_cfg:
                    val = cli_cfg.get("context_size")
                    if val is not None:
                        return max(0, int(val))
    except Exception:
        pass
    return 3


def build_prev_context_turns(
    project: dict[str, Any],
    before_page_idx: int,
    *,
    context_size: int = 3,
) -> list[dict[str, Any]]:
    """Return up to ``context_size`` most recent non-empty already-translated pages before ``before_page_idx``."""
    limit = max(0, int(context_size))
    if limit <= 0 or before_page_idx <= 0:
        return []
    pages = project.get("pages") or []
    upper = min(int(before_page_idx), len(pages))
    collected: list[dict[str, Any]] = []

    for pidx in range(upper - 1, -1, -1):
        page = pages[pidx]
        if not isinstance(page, dict):
            continue
        image_path = str(page.get("image_path") or "")
        json_path = Path(page["json_path"]) if page.get("json_path") else get_work_json_path(image_path)
        if not json_path.is_file():
            continue
        try:
            _root, _img_key, _entry, regions = _read_page_json(json_path)
        except Exception:
            continue
        order = order_regions_for_reading(regions, image_path=image_path)
        rows: list[tuple[int, str, str]] = []
        for rid in order:
            if not (0 <= rid < len(regions)):
                continue
            reg = regions[rid]
            if not isinstance(reg, dict):
                continue
            src = str(reg.get("text") or "").strip()
            tr = str(reg.get("translation") or "").strip()
            if src and tr:
                rows.append((rid, src, tr))
        if not rows:
            continue
        user_tsv = format_compact_tsv({}, {pidx: [(rid, src) for rid, src, _tr in rows]})
        assistant_tsv = format_compact_tsv({}, {pidx: [(rid, tr) for rid, _src, tr in rows]})
        collected.append(
            {
                "page_index": pidx,
                "rows": rows,
                "user_tsv": user_tsv,
                "assistant_tsv": assistant_tsv,
            }
        )
        if len(collected) >= limit:
            break

    collected.reverse()
    return collected


def format_prev_context_block(turns: list[dict[str, Any]]) -> str:
    """Format previous context turns into a single-prompt reference block."""
    if not turns:
        return ""
    lines: list[str] = [
        "PREVIOUS PAGES CONTEXT (READ-ONLY, DO NOT RE-TRANSLATE; for speaker/tone/pronoun continuity):"
    ]
    for turn in turns:
        pidx = turn.get("page_index")
        rows = turn.get("rows") or []
        if not rows:
            continue
        lines.append(f"[Page {pidx}]")
        for _rid, src, tr in rows:
            lines.append(f"- {escape_tsv_field(src)} => {escape_tsv_field(tr)}")
    return "\n".join(lines) if len(lines) > 1 else ""
