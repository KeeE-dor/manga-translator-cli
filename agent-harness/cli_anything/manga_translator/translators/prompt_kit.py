"""Shared prompt building, batch slicing, and reply parsing helpers for translators."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.core.manifest import (
    build_prev_context_turns,
    format_compact_tsv,
    format_prev_context_block,
)
from cli_anything.manga_translator.infra.paths import find_repo_root
from cli_anything.manga_translator.infra.run_logger import append_run_log

_START_MARKER = "<<<TRANSLATIONS_START>>>"
_END_MARKER = "<<<TRANSLATIONS_END>>>"
_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n(.*?)\n```\s*$", re.DOTALL)

_EXIT_CODE_LABELS: dict[int, str] = {
    4: "needs_human",
    10: "gateway_unreachable",
    12: "cdp_unavailable",
    13: "gate_mismatch",
    15: "rate_limited",
}

_HARD_FATAL_EXIT_CODES = frozenset({4, 10, 12, 13, 15})
_REFUSAL_PATTERN = re.compile(
    r"(cannot fulfill|can't fulfill|unable to fulfill|cannot translate|can't translate|"
    r"unable to translate|content policy|safety policy|safety filter|safety guidelines|"
    r"violates? (?:our|my|the) (?:policy|guidelines)|blocked by safety|"
    r"permission_denied|guardian_agent_3p_mcp_sensitive_info_policy|"
    r"sexually explicit|not able to help with|i must refuse|i cannot assist|"
    r"无法翻译|不能翻译|无法满足|无法处理|无法协助|触发审核|内容审核|违反.*政策|违反.*准则|不适当内容|涉黄|安全策略|被拦截)",
    re.IGNORECASE,
)

_TRANSIENT_TOOL_ERROR_PATTERN = re.compile(
    r"(maximum number of tool calls|no tool calls remaining|DEADLINE_EXCEEDED|"
    r"get_pending_task|did not respond within\s+\d[\d,]*\s*ms|"
    r"no response received within\s+\d[\d,]*\s*ms)",
    re.IGNORECASE,
)

_DEFAULT_PROMPT_FILENAME = "system_prompt_hq.yaml"


def _iter_strings(obj: Any, depth: int = 0) -> list[str]:
    """Collect candidate text fields recursively from a translation report dict."""
    if depth > 4:
        return []
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, list):
        out: list[str] = []
        for item in obj:
            out.extend(_iter_strings(item, depth + 1))
        return out
    if isinstance(obj, dict):
        out = []
        for val in obj.values():
            out.extend(_iter_strings(val, depth + 1))
        return out
    return []


def _is_transient_tool_error(payload: Any) -> bool:
    """Return True if a report/error indicates MCP tunnel timeout or tool-call exhaustion."""
    if payload is None:
        return False
    if isinstance(payload, str):
        return bool(_TRANSIENT_TOOL_ERROR_PATTERN.search(payload))
    if isinstance(payload, dict):
        texts = _iter_strings(payload, depth=0)
        return any(_TRANSIENT_TOOL_ERROR_PATTERN.search(t) for t in texts)
    return bool(_TRANSIENT_TOOL_ERROR_PATTERN.search(str(payload)))


def _is_moderation_refusal(payload: Any) -> bool:
    """Return True if a report or error message looks like a safety/moderation refusal."""
    if payload is None:
        return False
    if isinstance(payload, str):
        return bool(_REFUSAL_PATTERN.search(payload))
    if isinstance(payload, dict):
        texts = _iter_strings(payload, depth=0)
        return any(_REFUSAL_PATTERN.search(t) for t in texts)
    return bool(_REFUSAL_PATTERN.search(str(payload)))


def resolve_default_prompt_file(
    prompt_file: Optional[str],
    repo_root: Optional[Path] = None,
) -> Optional[str]:
    """Return explicit ``prompt_file`` or fall back to ``dict/system_prompt_hq.yaml`` if present.

    Passing an empty string ``""`` explicitly disables the default prompt file.
    """
    if prompt_file is not None:
        return prompt_file or None
    try:
        root = repo_root if repo_root is not None else find_repo_root()
    except Exception:
        return None
    candidate = root / "dict" / _DEFAULT_PROMPT_FILENAME
    if candidate.is_file():
        return str(candidate)
    return None


def load_prompt_instructions(prompt_file: Optional[str], *, repo_root: Optional[Path] = None) -> str:
    """Load optional translation guidelines from YAML, JSON, Markdown, or text files."""
    resolved = resolve_default_prompt_file(prompt_file, repo_root=repo_root)
    if not resolved:
        return ""
    path = Path(resolved).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")

    raw = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore

            loaded = yaml.safe_load(raw)
            if isinstance(loaded, dict):
                sys_prompt = loaded.get("system_prompt")
                if isinstance(sys_prompt, str) and sys_prompt.strip():
                    return sys_prompt.strip()
                parts: list[str] = []
                for key, val in loaded.items():
                    if isinstance(val, str) and val.strip():
                        parts.append(f"[{key}]\n{val.strip()}")
                    elif val:
                        parts.append(f"[{key}]\n{json.dumps(val, ensure_ascii=False)}")
                return "\n\n".join(parts)
            if isinstance(loaded, str):
                return loaded.strip()
        except Exception:
            return raw.strip()
    elif suffix == ".json":
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                sys_prompt = loaded.get("system_prompt")
                if isinstance(sys_prompt, str) and sys_prompt.strip():
                    return sys_prompt.strip()
            if isinstance(loaded, str):
                return loaded.strip()
            return json.dumps(loaded, ensure_ascii=False, indent=2)
        except json.JSONDecodeError:
            return raw.strip()
    return raw.strip()


def _load_semantic_linebreak_config(repo_root: Optional[Path] = None) -> tuple[bool, str]:
    """Read ``render.semantic_linebreak`` from config.json and ``dict/system_prompt_line_break.yaml``."""
    try:
        root = repo_root if repo_root is not None else find_repo_root()
    except Exception:
        return False, ""

    enabled = False
    cfg_path = root / "config" / "config.json"
    if not cfg_path.is_file():
        cfg_path = root / "config" / "config-example.json"
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            render_cfg = data.get("render") if isinstance(data, dict) else {}
            if isinstance(render_cfg, dict):
                enabled = bool(render_cfg.get("semantic_linebreak", False))
        except Exception:
            enabled = False

    lb_prompt = ""
    lb_path = root / "dict" / "system_prompt_line_break.yaml"
    if lb_path.is_file():
        try:
            lb_prompt = load_prompt_instructions(str(lb_path))
        except Exception:
            lb_prompt = ""
    return enabled, lb_prompt


def _make_batch_obj(
    dedup_entries: dict[str, str],
    pages: dict[int, list[tuple[int, str]]],
    *,
    dedup_line_counts: Optional[dict[str, int]] = None,
    page_line_counts: Optional[dict[int, dict[int, int]]] = None,
) -> dict[str, Any]:
    """Assemble one batch descriptor with expected keys and Compact TSV payload."""
    expected_regions = [
        [pidx, rid]
        for pidx in sorted(pages.keys())
        for rid, _text in pages[pidx]
    ]
    return {
        "dedup_entries": dedup_entries,
        "pages": pages,
        "dedup_line_counts": dedup_line_counts,
        "page_line_counts": page_line_counts,
        "expected_dedup_ids": list(dedup_entries.keys()),
        "expected_page_regions": expected_regions,
        "region_count": len(dedup_entries) + len(expected_regions),
        "tsv": format_compact_tsv(
            dedup_entries,
            pages,
            dedup_line_counts=dedup_line_counts,
            page_line_counts=page_line_counts,
        ),
    }


def slice_manifest_batches(
    manifest_data: dict[str, Any],
    max_regions_per_batch: int = 150,
    *,
    include_line_counts: bool = False,
    max_pages: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Split a manifest into bounded batches while trying to keep whole pages intact."""
    limit = max(1, int(max_regions_per_batch))
    page_limit = max(1, int(max_pages)) if max_pages is not None else None
    entries = manifest_data.get("entries") or {}
    dedup_texts: dict[str, str] = dict(entries.get("dedup") or manifest_data.get("dedup_texts") or {})
    all_dedup_lines: dict[str, int] = dict(entries.get("dedup_lines") or {})
    raw_pages = entries.get("pages") or {}

    parsed_pages: list[tuple[int, list[tuple[int, str]]]] = []
    all_page_lines: dict[int, dict[int, int]] = {}
    for pkey, rows in sorted(raw_pages.items(), key=lambda kv: int(kv[0])):
        pidx = int(pkey)
        tuples = [(int(row["id"]), str(row["text"])) for row in rows if isinstance(row, dict)]
        if tuples:
            parsed_pages.append((pidx, tuples))
            all_page_lines[pidx] = {
                int(row["id"]): max(1, int(row.get("lines") or 1))
                for row in rows
                if isinstance(row, dict)
            }

    def _emit_batch(d_map: dict[str, str], p_map: dict[int, list[tuple[int, str]]]) -> dict[str, Any]:
        if not include_line_counts:
            return _make_batch_obj(d_map, p_map)
        d_lines = {did: all_dedup_lines.get(did, 1) for did in d_map}
        p_lines = {pidx: all_page_lines.get(pidx, {}) for pidx in p_map}
        return _make_batch_obj(d_map, p_map, dedup_line_counts=d_lines, page_line_counts=p_lines)

    batches: list[dict[str, Any]] = []
    cur_dedup: dict[str, str] = {}
    cur_pages: dict[int, list[tuple[int, str]]] = {}
    cur_count = 0

    if limit == 1:
        if dedup_texts:
            batches.append(_emit_batch(dedup_texts, {}))
        for pidx, rows in parsed_pages:
            batches.append(_emit_batch({}, {pidx: rows}))
        return batches

    for did, text in dedup_texts.items():
        if cur_count >= limit and (cur_dedup or cur_pages):
            batches.append(_emit_batch(cur_dedup, cur_pages))
            cur_dedup, cur_pages, cur_count = {}, {}, 0
        cur_dedup[did] = text
        cur_count += 1

    for pidx, rows in parsed_pages:
        if len(rows) > limit:
            if cur_dedup or cur_pages:
                batches.append(_emit_batch(cur_dedup, cur_pages))
                cur_dedup, cur_pages, cur_count = {}, {}, 0
            for start in range(0, len(rows), limit):
                chunk = rows[start : start + limit]
                batches.append(_emit_batch({}, {pidx: chunk}))
            continue

        page_cap_reached = page_limit is not None and len(cur_pages) >= page_limit
        if (cur_count + len(rows) > limit or page_cap_reached) and (cur_dedup or cur_pages):
            batches.append(_emit_batch(cur_dedup, cur_pages))
            cur_dedup, cur_pages, cur_count = {}, {}, 0
        cur_pages[pidx] = rows
        cur_count += len(rows)

    if cur_dedup or cur_pages:
        batches.append(_emit_batch(cur_dedup, cur_pages))

    return batches


build_batches = slice_manifest_batches


def extract_translation_block(report_data: dict[str, Any]) -> Optional[str]:
    """Extract the delimited TSV translation block from a translation report JSON."""
    if not isinstance(report_data, dict):
        return None
    priority_keys = ("summary", "details", "web_reply", "web_reply_excerpt", "result")
    candidates: list[str] = []
    for key in priority_keys:
        if key in report_data:
            candidates.extend(_iter_strings(report_data[key]))
    if not candidates:
        candidates.extend(_iter_strings(report_data))

    for text in candidates:
        start_idx = text.find(_START_MARKER)
        if start_idx == -1:
            continue
        end_idx = text.find(_END_MARKER, start_idx + len(_START_MARKER))
        if end_idx == -1:
            continue
        block = text[start_idx + len(_START_MARKER) : end_idx].strip()
        fence_match = _FENCE_RE.match(block)
        if fence_match:
            block = fence_match.group(1).strip()
        return block
    return None


def find_missing_entries(
    expected_batch: dict[str, Any],
    parsed_patch: dict[str, Any],
) -> dict[str, Any]:
    """Compare expected dedup IDs and ``(page_index, region_id)`` items against parsed results."""
    parsed_dedup = parsed_patch.get("dedup") or {}
    parsed_pages = parsed_patch.get("pages") or {}

    missing_dedup: list[str] = []
    for did in expected_batch.get("expected_dedup_ids") or []:
        entry = parsed_dedup.get(did)
        if not isinstance(entry, dict) or not str(entry.get("translation") or "").strip():
            missing_dedup.append(did)

    missing_regions: list[list[int]] = []
    for pair in expected_batch.get("expected_page_regions") or []:
        pidx, rid = int(pair[0]), int(pair[1])
        entry = (parsed_pages.get(pidx) or {}).get(rid)
        if not isinstance(entry, dict) or not str(entry.get("translation") or "").strip():
            missing_regions.append([pidx, rid])

    return {
        "missing_dedup": missing_dedup,
        "missing_regions": missing_regions,
        "missing_count": len(missing_dedup) + len(missing_regions),
    }


def _build_subset_batch(
    original_batch: dict[str, Any],
    missing_info: dict[str, Any],
) -> dict[str, Any]:
    """Create a retry batch containing strictly the missing entries."""
    missing_dedup_set = set(missing_info.get("missing_dedup") or [])
    dedup_subset = {
        did: text
        for did, text in (original_batch.get("dedup_entries") or {}).items()
        if did in missing_dedup_set
    }
    missing_pair_set = {
        (int(p[0]), int(p[1])) for p in (missing_info.get("missing_regions") or [])
    }
    pages_subset: dict[int, list[tuple[int, str]]] = {}
    for pidx, rows in (original_batch.get("pages") or {}).items():
        kept = [(rid, text) for rid, text in rows if (pidx, rid) in missing_pair_set]
        if kept:
            pages_subset[pidx] = kept
    return _make_batch_obj(
        dedup_subset,
        pages_subset,
        dedup_line_counts=original_batch.get("dedup_line_counts"),
        page_line_counts=original_batch.get("page_line_counts"),
    )


def _build_task_prompt(
    batch: dict[str, Any],
    *,
    target_lang: str,
    prompt_instructions: str,
    glossary: dict[str, str],
    batch_index: int,
    total_batches: int,
    is_retry: bool,
    include_guidelines: bool = True,
    line_break_instructions: str = "",
    multimodal: bool = False,
    extract_glossary: bool = False,
) -> str:
    """Build a crisp, zero-ambiguity translation task specification."""
    use_lb = bool(line_break_instructions)
    mm_note = (
        "Attached manga page image(s) provide visual context (speakers, expressions, gender, SFX, layout). "
        "Use them to make translations accurate and natural.\n"
        if multimodal
        else ""
    )
    if include_guidelines:
        lb_input_note = (
            "Input rows include `L<n>` (original_region_count): `<ID>\\tL<n>\\t<source>`. "
            "Output strictly `<ID>\\t<translation>` (do NOT repeat `L<n>`), inserting `[BR]` markers per the line-break rules below.\n"
            if use_lb
            else "Use strictly TAB-separated format: `<ID>\\t<translation>`. Escape multiline text with literal `\\n`.\n"
        )
        header = (
            f"You are translating manga dialogue into target language: {target_lang}.\n"
            f"Batch: {batch_index}/{total_batches}" + (" (MISSING-ENTRY RETRY)" if is_retry else "") + "\n"
            + mm_note
            + "\n"
            "STRICT RULES:\n"
            "1. Translate ONLY. Do NOT call any file-write, edit, or patch tools.\n"
            "2. Preserve the EXACT structure and IDs (#D with D0, D1... and #P<n> with integer region IDs).\n"
            f"3. {lb_input_note}"
            "4. Do NOT skip any ID. Output ONLY translated text (no notes, no original text, and NEVER echo the task JSON).\n"
            f"5. Put the complete translated TSV strictly between `{_START_MARKER}` and `{_END_MARKER}` directly in your final assistant message (inside the required GL_RESULT delimiters if requested). Do NOT call `report_task_done`.\n"
            "COHERENCE RULES:\n"
            "- Read all bubbles on the page together first; when adjacent bubbles form a split sentence (e.g., ending with `を/が/て/から/けど/のに/…`), translate as one natural Chinese sentence and split cleanly back into their original IDs WITHOUT repeating subjects/conjunctions.\n"
            "- Use Japanese first-person pronouns (`俺/僕/私/あたし`) and sentence endings to keep speaker identity, gender tone, and honorifics consistent.\n"
        )
        parts = [header]
        if prompt_instructions:
            rendered_prompt = prompt_instructions.replace("{{{target_lang}}}", target_lang)
            parts.append(f"STYLE / TRANSLATION GUIDELINES:\n{rendered_prompt}\n")
        if use_lb:
            parts.append(f"SEMANTIC LINE-BREAK RULES ([BR]):\n{line_break_instructions}\n")
        if glossary:
            gloss_lines = "\n".join(f"- {k} => {v}" for k, v in glossary.items())
            parts.append(f"GLOSSARY:\n{gloss_lines}\n")
        if extract_glossary:
            parts.append(
                "GLOSSARY EXTRACTION:\n"
                "If new proper nouns (Person/Location/Org/Item/Skill/Creature) appear in this batch, "
                "append <<<NEW_TERMS_START>>> ... <<<NEW_TERMS_END>>> after the translation block with "
                "lines `Category\\tOriginal\\tTranslation` (omit if none).\n"
            )
    else:
        header = (
            f"Continue translating manga dialogue into {target_lang} using the EXACT same style, glossary, "
            + ("`[BR]` line-break rules (L<n> = original_region_count), " if use_lb else "")
            + "and rules from batch 1.\n"
            + mm_note
            + f"Batch: {batch_index}/{total_batches}" + (" (MISSING-ENTRY RETRY)" if is_retry else "") + "\n"
            f"Do NOT echo the task JSON or call `report_task_done`. Put ONLY the translated TSV strictly between `{_START_MARKER}` and `{_END_MARKER}` in your final assistant message.\n"
        )
        parts = [header]
        if glossary:
            gloss_lines = "\n".join(f"- {k} => {v}" for k, v in glossary.items())
            parts.append(f"GLOSSARY:\n{gloss_lines}\n")
        if extract_glossary:
            parts.append(
                "Continue outputting <<<NEW_TERMS_START>>> ... <<<NEW_TERMS_END>>> with `Category\\tOriginal\\tTranslation` for any new proper nouns.\n"
            )
    parts.append(f"SOURCE TSV TO TRANSLATE:\n{batch['tsv']}\n")
    return "\n".join(parts)


def _prepare_batch_attachments(
    project: dict[str, Any],
    batch: dict[str, Any],
    tmp_dir: Path,
    max_size: int = 1280,
) -> list[str]:
    """Prepare lightweight resized JPEG attachments for the pages present in ``batch``."""
    pages_list = project.get("pages") or []
    page_indices = sorted(int(k) for k in (batch.get("pages") or {}).keys())
    attachments: list[str] = []
    for pidx in page_indices:
        if not (0 <= pidx < len(pages_list)):
            continue
        raw_path = pages_list[pidx].get("image_path")
        if not raw_path:
            continue
        img_path = Path(raw_path)
        if not img_path.is_file():
            continue
        try:
            from PIL import Image  # type: ignore

            out_jpg = tmp_dir / f"page_{pidx:04d}.jpg"
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                if max_size > 0 and max(rgb.size) > max_size:
                    rgb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
                rgb.save(out_jpg, format="JPEG", quality=85, optimize=True)
            attachments.append(str(out_jpg))
        except Exception:
            attachments.append(str(img_path))
    return attachments


_prepare_multimodal_images = _prepare_batch_attachments


def _merge_patch(target: dict[str, Any], incoming: dict[str, Any]) -> None:
    """Merge ``incoming`` normalized patch into ``target`` in place."""
    target.setdefault("dedup", {}).update(incoming.get("dedup") or {})
    for pidx, region_map in (incoming.get("pages") or {}).items():
        target.setdefault("pages", {}).setdefault(int(pidx), {}).update(region_map)


def _format_combined_tsv(combined_patch: dict[str, Any]) -> str:
    """Format a normalized combined patch back into Compact TSV."""
    dedup_texts = {
        did: str(entry.get("translation") or "")
        for did, entry in (combined_patch.get("dedup") or {}).items()
    }
    page_entries: dict[int, list[tuple[int, str]]] = {}
    for pidx, region_map in sorted((combined_patch.get("pages") or {}).items()):
        page_entries[int(pidx)] = [
            (int(rid), str(entry.get("translation") or ""))
            for rid, entry in sorted(region_map.items())
        ]
    return format_compact_tsv(dedup_texts, page_entries)


def _extract_reply_meta(rep: Any) -> dict[str, Any]:
    """Extract normalized telemetry/warning metadata from a translation reply dict."""
    if not isinstance(rep, dict):
        return {}
    out: dict[str, Any] = {}
    for k in (
        "provider",
        "model",
        "slot",
        "usage",
        "slot_attempts",
        "delete_old_chat_ok",
        "attachment_verified",
        "prompt_truncated",
        "prompt_expected_len",
        "prompt_inserted_len",
        "retried_after_thinking_stall",
        "model_switch",
    ):
        if k in rep and rep[k] is not None:
            out[k] = rep[k]
    return out


def _warn_cdp_reply_meta(log_path: Optional[Path], rep: Any, *, context: str = "") -> None:
    """Log ``cdp_warning`` and print a concise stderr notice for CDP integrity issues."""
    if not isinstance(rep, dict):
        return
    truncated = rep.get("prompt_truncated") is True
    attach_failed = rep.get("attachment_verified") is False
    if not (truncated or attach_failed):
        return
    reasons: list[str] = []
    if truncated:
        exp_len = rep.get("prompt_expected_len")
        ins_len = rep.get("prompt_inserted_len")
        if exp_len is not None and ins_len is not None:
            reasons.append(f"prompt_truncated ({ins_len}/{exp_len} chars)")
        else:
            reasons.append("prompt_truncated")
    if attach_failed:
        reasons.append("attachment_verified=false")
    detail = ", ".join(reasons)
    prefix = f"[{context}] " if context else ""
    print(f"{prefix}CDP warning: {detail}", file=sys.stderr)
    append_run_log(
        log_path,
        {
            "event": "cdp_warning",
            "context": context,
            "prompt_truncated": truncated,
            "prompt_expected_len": rep.get("prompt_expected_len"),
            "prompt_inserted_len": rep.get("prompt_inserted_len"),
            "attachment_verified": rep.get("attachment_verified"),
        },
    )


__all__ = [
    "_DEFAULT_PROMPT_FILENAME",
    "_END_MARKER",
    "_EXIT_CODE_LABELS",
    "_FENCE_RE",
    "_HARD_FATAL_EXIT_CODES",
    "_REFUSAL_PATTERN",
    "_START_MARKER",
    "_TRANSIENT_TOOL_ERROR_PATTERN",
    "_build_subset_batch",
    "_build_task_prompt",
    "_extract_reply_meta",
    "_format_combined_tsv",
    "_is_moderation_refusal",
    "_is_transient_tool_error",
    "_iter_strings",
    "_load_semantic_linebreak_config",
    "_make_batch_obj",
    "_merge_patch",
    "_prepare_batch_attachments",
    "_prepare_multimodal_images",
    "_warn_cdp_reply_meta",
    "build_batches",
    "build_prev_context_turns",
    "extract_translation_block",
    "find_missing_entries",
    "format_prev_context_block",
    "load_prompt_instructions",
    "resolve_default_prompt_file",
    "slice_manifest_batches",
]
