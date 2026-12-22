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
    initial_batches = [pages[offset : offset + limit] for offset in range(0, len(pages), limit)]
    total = len(initial_batches)
    check = getattr(translator, "health_check", None)
    if pages and callable(check):
        status = check(timeout_sec=min(5.0, timeout))
        if not status.ok:
            raise WebCdpError(status.detail or "CDP is unavailable",
                              error=status.error or "cdp_unreachable")
    # load_prompt_instructions discovers the project root for default prompts.
    instructions = load_prompt_instructions(prompt_file)
    translated: dict[int, dict[int, Any]] = {}
    stats = {
        "ok": False,
        "provider": "cdp",
        "pages": len(pages),
        "dedup_entries": 0,
        "elapsed_ms": 0,
        "batches": total,
        "initial_batches": [list(b) for b in initial_batches],
        "initial_batch_sizes": [len(b) for b in initial_batches],
        "requests": 0,
        "retries": 0,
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
        if retry:
            stats["retries"] += 1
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

    for index, batch_page_ids in enumerate(initial_batches, start=1):
        group = {page: rows[page] for page in batch_page_ids}
        send(group, index, False, max_retries > 0)
        for page, items in group.items():
            for attempt in range(max(0, int(max_retries)) + 1):
                missing = [row for row in items if row[0] not in translated.get(page, {})]
                if not missing:
                    break
                if attempt >= max_retries:
                    raise ValueError(f"CDP missing translations on page {page}: {[r[0] for r in missing]}")
                send({page: missing}, index, True, attempt + 1 < max_retries)
    stats["ok"] = True
    return {"pages": translated, "dedup": {}}, stats
