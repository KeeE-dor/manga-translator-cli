"""Bounded CDP batches for engines that expose editable text blocks."""

from typing import Any

from cli_anything.manga_translator.translators.cdp.profiles import WebCdpError

from cli_anything.manga_translator.core.manifest import parse_patch_text
from cli_anything.manga_translator.translators.prompt_kit import (
    _build_task_prompt,
    extract_translation_block,
    load_prompt_instructions,
)
from .batch_executor import build_batch_payload


def translate_pages(translator, rows, *, batch_pages, max_retries, target_lang, prompt_file, timeout):
    """Preserve original page/region IDs. Only retry missing rows from their own page."""
    limit = max(1, int(batch_pages))
    pages = list(rows)
    total = (len(pages) + limit - 1) // limit
    instructions = load_prompt_instructions(prompt_file)
    translated: dict[int, dict[int, Any]] = {}
    stats = {
        "ok": True,
        "provider": "cdp",
        "pages": len(pages),
        "dedup_entries": 0,
        "elapsed_ms": 0,
        "batches": total,
        "requests": 0,
        "transient_failures": 0,
    }

    def send(group, index, retry, retries_left):
        prompt = _build_task_prompt(
            build_batch_payload(group),
            target_lang=target_lang,
            prompt_instructions=instructions,
            glossary=None,
            batch_index=index,
            total_batches=total,
            is_retry=retry,
            include_guidelines=True,
        )
        stats["requests"] += 1
        try:
            reply = translator.send_batch(prompt, timeout_sec=timeout)
        except WebCdpError as exc:
            if exc.error not in {"cdp_timeout", "cdp_connection_error", "cdp_no_response", "cdp_incomplete", "cdp_thinking_stall"}:
                raise
            if not retries_left:
                raise
            stats["transient_failures"] += 1
            return
        stats["elapsed_ms"] += reply.elapsed_ms
        stats["provider"] = reply.provider or "cdp"
        text = extract_translation_block({"summary": reply.text}) or reply.text
        patch = parse_patch_text(text).get("pages") or {}
        for page, requested in group.items():
            answers = patch.get(page) or {}
            for region, _ in requested:
                entry = answers.get(region)
                value = entry.get("translation") if isinstance(entry, dict) else entry
                if isinstance(value, str) and value.strip():
                    translated.setdefault(page, {})[region] = entry

    for offset in range(0, len(pages), limit):
        group = {page: rows[page] for page in pages[offset : offset + limit]}
        index = offset // limit + 1
        send(group, index, False, max_retries > 0)
        for page, items in group.items():
            for attempt in range(max(0, int(max_retries)) + 1):
                missing = [row for row in items if row[0] not in translated.get(page, {})]
                if not missing:
                    break
                if attempt >= max_retries:
                    raise ValueError(f"CDP missing translations on page {page}: {[r[0] for r in missing]}")
                send({page: missing}, index, True, attempt + 1 < max_retries)
    return {"pages": translated, "dedup": {}}, stats
