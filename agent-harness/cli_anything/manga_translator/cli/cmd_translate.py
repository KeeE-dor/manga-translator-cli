"""Translation Click command group (GemLatch, CDP, API, and Agent self-translation)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

import click

from cli_anything.manga_translator.cli.app import (
    _PASS_STATE,
    _CliState,
    _emit,
    _handle_errors,
    _require_project,
    cli,
)
from cli_anything.manga_translator.core.agent_translator import (
    abort_agent_session,
    get_current_agent_batch,
    submit_agent_batch,
)
from cli_anything.manga_translator.core.api_translator import (
    inspect_api_config,
    translate_via_api,
)
from cli_anything.manga_translator.core.gemlatch_translator import (
    check_gemlatch_health,
    translate_via_gemlatch,
)
from cli_anything.manga_translator.core.manifest import (
    apply_translations,
    export_manifest,
)


@cli.group()
def translate() -> None:
    """Delegate translation through GemLatch with zero API popups."""


@translate.command("check-gemlatch")
@click.option("--port", type=int, default=3006, show_default=True)
@_PASS_STATE
@_handle_errors
def translate_check_gemlatch(state: _CliState, port: int) -> None:
    """Verify local GemLatch gateway health (bypasses system proxies)."""
    res = check_gemlatch_health(port=port)
    _emit(state, res, f"GemLatch health ok={res['ok']} url={res['url']}")
    if not res["ok"] and not state.repl_mode:
        sys.exit(int(res.get("exit_code") or 10))


@translate.command("check-api")
@click.option("--api-provider", type=click.Choice(["openai", "gemini", "sakura"]), default=None, help="Override desktop API provider.")
@click.option("--api-model", default=None, help="Override desktop API model.")
@click.option("--api-base", default=None, help="Override desktop API base URL.")
@_PASS_STATE
@_handle_errors
def translate_check_api(
    state: _CliState,
    api_provider: Optional[str],
    api_model: Optional[str],
    api_base: Optional[str],
) -> None:
    """Inspect resolved .env / config/config.json API configuration (sanitized, never prints keys)."""
    res = inspect_api_config(provider=api_provider, model=api_model, base_url=api_base)
    _emit(
        state,
        res,
        f"API config ok={res['ok']} provider={res['provider']} model={res['model']} "
        f"base={res['base_url']} slots={res['slot_count']} has_key={res['has_api_key']}",
    )
    if not res["ok"] and not state.repl_mode:
        sys.exit(2)


@translate.command("api")
@click.option("--pages", "pages_spec", default=None, help="Page subset expression.")
@click.option("--target-lang", default="CHS", show_default=True)
@click.option("--prompt-file", type=click.Path(exists=True, dir_okay=False), default=None)
@click.option("--batch-regions", type=int, default=150, show_default=True)
@click.option("--batch-pages", type=int, default=5, show_default=True)
@click.option("--timeout-sec", type=int, default=180, show_default=True)
@click.option("--max-retries", type=int, default=3, show_default=True)
@click.option("--semantic-linebreak/--no-semantic-linebreak", default=None)
@click.option("--multimodal/--no-multimodal", default=False, show_default=True)
@click.option("--glossary", "glossary_file", default=None)
@click.option("--extract-glossary/--no-extract-glossary", default=None)
@click.option("--save-glossary/--no-save-glossary", default=False, show_default=True)
@click.option("--save-glossary-name", default=None)
@click.option("--api-provider", type=click.Choice(["openai", "gemini", "sakura"]), default=None)
@click.option("--api-model", default=None)
@click.option("--api-base", default=None)
@click.option("--context-size", type=int, default=None, help="Previous translated pages to include as multi-turn context (defaults to config.json cli.context_size).")
@click.option("--all", "include_all", is_flag=True, help="Re-translate regions that already have translations.")
@click.option("--no-apply", is_flag=True, help="Return translated TSV/JSON without writing page JSONs.")
@click.option("--keep-original-txt", is_flag=True, help="Keep originals/*_original.txt after apply.")
@_PASS_STATE
@_handle_errors
def translate_api_cmd(
    state: _CliState,
    pages_spec: Optional[str],
    target_lang: str,
    prompt_file: Optional[str],
    batch_regions: int,
    batch_pages: int,
    timeout_sec: int,
    max_retries: int,
    semantic_linebreak: Optional[bool],
    multimodal: bool,
    glossary_file: Optional[str],
    extract_glossary: Optional[bool],
    save_glossary: bool,
    save_glossary_name: Optional[str],
    api_provider: Optional[str],
    api_model: Optional[str],
    api_base: Optional[str],
    context_size: Optional[int],
    include_all: bool,
    no_apply: bool,
    keep_original_txt: bool,
) -> None:
    """Export manifest, translate via desktop-configured API in batches, and apply."""
    proj = _require_project(state)
    manifest = export_manifest(
        proj,
        pages_spec=pages_spec,
        untranslated_only=not include_all,
        dedup=True,
        skip_punct=True,
    )
    batch_apply_receipts: list[dict[str, Any]] = []
    snapshot_taken = False

    def _apply_batch_immediately(
        batch_idx: int,
        total_batches: int,
        batch_patch: dict[str, Any],
        missing_info: dict[str, Any],
    ) -> None:
        nonlocal snapshot_taken
        if no_apply or state.dry_run:
            return
        has_any = bool(batch_patch.get("dedup")) or any(
            bool(v) for v in (batch_patch.get("pages") or {}).values()
        )
        if not has_any:
            return
        receipt = apply_translations(
            proj,
            batch_patch,
            keep_original_txt=keep_original_txt,
            session=state.session if not snapshot_taken else None,
            postprocess=True,
        )
        snapshot_taken = True
        state.session.mark_modified(True)
        batch_apply_receipts.append(receipt)
        click.echo(
            f"[api batch {batch_idx}/{total_batches}] applied {receipt['regions_updated']} regions "
            f"across {receipt['pages_updated']} pages (missing={missing_info.get('missing_count', 0)})",
            err=True,
        )

    trans_res = translate_via_api(
        proj,
        manifest,
        target_lang=target_lang,
        prompt_file=prompt_file,
        batch_regions=batch_regions,
        batch_pages=batch_pages,
        max_retries=max_retries,
        timeout_sec=timeout_sec,
        on_batch_done=_apply_batch_immediately,
        semantic_linebreak=semantic_linebreak,
        multimodal=multimodal,
        glossary_file=glossary_file,
        extract_glossary=extract_glossary,
        save_glossary=save_glossary,
        save_glossary_name=save_glossary_name,
        api_provider=api_provider,
        api_model=api_model,
        api_base=api_base,
        context_size=context_size,
    )
    if not no_apply and not state.dry_run:
        trans_res["batch_apply_receipts"] = batch_apply_receipts
        trans_res["apply"] = {
            "ok": True,
            "batches_applied": len(batch_apply_receipts),
            "regions_updated": sum(r.get("regions_updated", 0) for r in batch_apply_receipts),
        }
    _emit(
        state,
        trans_res,
        f"API ({trans_res['provider']}/{trans_res['model']}) translated {trans_res['translated_dedup']} dedup + "
        f"{trans_res['translated_regions']} regions in {trans_res['batches']} batches "
        f"(missing={trans_res['missing']['missing_count']}).",
    )


@translate.command("check-cdp")
@click.option("--cdp-port", type=int, default=9333, show_default=True, help="Local Chromium/Edge CDP debugging port.")
@click.option("--cdp-url", default=None, help="Optional full HTTP CDP endpoint URL (overrides --cdp-port).")
@click.option(
    "--cdp-site",
    type=click.Choice(["auto", "gemini", "chatgpt", "claude", "aistudio", "deepseek", "qwen"]),
    default="auto",
    show_default=True,
    help="Target web AI site profile to match.",
)
@_PASS_STATE
@_handle_errors
def translate_check_cdp(state: _CliState, cdp_port: int, cdp_url: Optional[str], cdp_site: str) -> None:
    """Check local Chromium/Edge CDP connectivity and detected web AI tabs."""
    from cli_anything.manga_translator.core.web_cdp_translator import check_cdp_health

    health = check_cdp_health(cdp_port=cdp_port, cdp_url=cdp_url, site=cdp_site)
    sites = ", ".join(health.get("detected_sites") or []) or "none"
    msg = (
        f"CDP reachable at {health.get('url')} ({health.get('browser')}, tabs={health.get('total_tabs')}, sites={sites})."
        if health.get("ok")
        else f"CDP unreachable at {health.get('url')}: {health.get('detail', health.get('error'))}"
    )
    _emit(state, health, msg)
    if not health.get("ok"):
        sys.exit(int(health.get("exit_code") or 12))


@translate.command("gemlatch")
@click.option("--pages", "pages_spec", default=None, help="Page subset expression.")
@click.option("--target-lang", default="CHS", show_default=True)
@click.option("--prompt-file", type=click.Path(exists=True, dir_okay=False), default=None)
@click.option("--batch-regions", type=int, default=150, show_default=True)
@click.option("--port", type=int, default=3006, show_default=True)
@click.option("--cdp-port", type=int, default=9333, show_default=True)
@click.option("--mention", default="Gemlatch", show_default=True)
@click.option("--web-model", default=None)
@click.option("--ui-mode", default=None)
@click.option("--gemlatch-bin", default=None)
@click.option("--timeout-sec", type=int, default=600, show_default=True)
@click.option("--max-retries", type=int, default=3, show_default=True)
@click.option("--batch-pages", type=int, default=5, show_default=True, help="Number of pages per GemLatch batch (auto-falls back to 1 page at a time on failure/refusal).")
@click.option("--prompt-refresh-every", type=int, default=30, show_default=True, help="Re-send guidelines/prompt every N batches (0 = first batch only).")
@click.option("--semantic-linebreak/--no-semantic-linebreak", default=None, help="Include [BR] semantic line-break rules (defaults to config.json).")
@click.option("--multimodal/--no-multimodal", default=False, show_default=True, help="Attach resized manga page image(s) to Gemini Web for visual context.")
@click.option("--delete-old-chat/--no-delete-old-chat", default=True, show_default=True, help="Delete the previous GemLatch-created Gemini chat from sidebar when opening a new chat.")
@click.option("--all", "include_all", is_flag=True, help="Re-translate regions that already have translations.")
@click.option("--no-apply", is_flag=True, help="Return translated TSV/JSON without writing page JSONs.")
@click.option("--keep-original-txt", is_flag=True, help="Keep originals/*_original.txt after apply.")
@_PASS_STATE
@_handle_errors
def translate_gemlatch_cmd(
    state: _CliState,
    pages_spec: Optional[str],
    target_lang: str,
    prompt_file: Optional[str],
    batch_regions: int,
    port: int,
    cdp_port: int,
    mention: str,
    web_model: Optional[str],
    ui_mode: Optional[str],
    gemlatch_bin: Optional[str],
    timeout_sec: int,
    max_retries: int,
    batch_pages: int,
    prompt_refresh_every: int,
    semantic_linebreak: Optional[bool],
    multimodal: bool,
    delete_old_chat: bool,
    include_all: bool,
    no_apply: bool,
    keep_original_txt: bool,
) -> None:
    """Export manifest, translate via GemLatch batches, retry missing lines, and apply."""
    proj = _require_project(state)
    manifest = export_manifest(
        proj,
        pages_spec=pages_spec,
        untranslated_only=not include_all,
        dedup=True,
        skip_punct=True,
    )
    batch_apply_receipts: list[dict[str, Any]] = []
    snapshot_taken = False

    def _apply_batch_immediately(
        batch_idx: int,
        total_batches: int,
        batch_patch: dict[str, Any],
        missing_info: dict[str, Any],
    ) -> None:
        nonlocal snapshot_taken
        if no_apply or state.dry_run:
            return
        has_any = bool(batch_patch.get("dedup")) or any(
            bool(v) for v in (batch_patch.get("pages") or {}).values()
        )
        if not has_any:
            return
        receipt = apply_translations(
            proj,
            batch_patch,
            keep_original_txt=keep_original_txt,
            session=state.session if not snapshot_taken else None,
        )
        snapshot_taken = True
        state.session.mark_modified(True)
        batch_apply_receipts.append(receipt)
        click.echo(
            f"[batch {batch_idx}/{total_batches}] applied {receipt['regions_updated']} regions "
            f"across {receipt['pages_updated']} pages (missing={missing_info.get('missing_count', 0)})",
            err=True,
        )

    trans_res = translate_via_gemlatch(
        proj,
        manifest,
        target_lang=target_lang,
        prompt_file=prompt_file,
        batch_regions=batch_regions,
        cdp_port=cdp_port,
        port=port,
        mention=mention,
        web_model=web_model,
        ui_mode=ui_mode,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
        gemlatch_bin=gemlatch_bin,
        on_batch_done=_apply_batch_immediately,
        prompt_refresh_every=prompt_refresh_every,
        semantic_linebreak=semantic_linebreak,
        multimodal=multimodal,
        delete_old_chat=delete_old_chat,
        batch_pages=batch_pages,
    )
    if not no_apply and not state.dry_run:
        trans_res["batch_apply_receipts"] = batch_apply_receipts
        trans_res["apply"] = {
            "ok": True,
            "batches_applied": len(batch_apply_receipts),
            "regions_updated": sum(r.get("regions_updated", 0) for r in batch_apply_receipts),
            "pages_updated": len({
                p for r in batch_apply_receipts for p in (r.get("updated_pages") or [])
            }) if any("updated_pages" in r for r in batch_apply_receipts) else max(
                (r.get("pages_updated", 0) for r in batch_apply_receipts), default=0
            ),
        }
    _emit(
        state,
        trans_res,
        f"GemLatch translated {trans_res['translated_dedup']} dedup + {trans_res['translated_regions']} regions "
        f"in {trans_res['batches']} batches (missing={trans_res['missing']['missing_count']}).",
    )


@translate.command("agent-submit")
@click.argument("translated_source")
@click.option("--skip-missing", is_flag=True, help="Proceed even if some regions are missing in this batch.")
@_PASS_STATE
@_handle_errors
def translate_agent_submit_cmd(
    state: _CliState,
    translated_source: str,
    skip_missing: bool,
) -> None:
    """Submit Agent-translated Compact TSV for the active batch, render completed pages, and advance."""
    proj = _require_project(state)
    if translated_source == "-":
        raw_text = sys.stdin.read()
    else:
        src_path = Path(translated_source).expanduser()
        if src_path.is_file():
            raw_text = src_path.read_text(encoding="utf-8")
        else:
            raise FileNotFoundError(f"Translated TSV file not found: {src_path}")
    res = submit_agent_batch(proj, raw_text, skip_missing=skip_missing)
    _emit(
        state,
        res,
        f"Agent batch status={res.get('status')} batch={res.get('batch_index', '-')}/{res.get('total_batches', '-')}",
    )


@translate.command("agent-next")
@_PASS_STATE
@_handle_errors
def translate_agent_next_cmd(state: _CliState) -> None:
    """Show or resume the active batch in an Agent self-translation session."""
    proj = _require_project(state)
    res = get_current_agent_batch(proj)
    _emit(
        state,
        res,
        f"Agent batch status={res.get('status')} batch={res.get('batch_index', '-')}/{res.get('total_batches', '-')} tsv={res.get('source_tsv_file', '')}",
    )


@translate.command("agent-abort")
@click.option("--save-glossary/--no-save-glossary", default=None, help="Override whether to persist session glossary on abort.")
@_PASS_STATE
@_handle_errors
def translate_agent_abort_cmd(state: _CliState, save_glossary: Optional[bool]) -> None:
    """Abort the active Agent self-translation session and clean up temporary files."""
    proj = _require_project(state)
    res = abort_agent_session(proj, save_glossary_override=save_glossary)
    _emit(state, res, f"Agent session aborted (saved_glossary={res.get('saved_glossary_path') or 'none'})")


@translate.command("agent-status")
@_PASS_STATE
@_handle_errors
def translate_agent_status_cmd(state: _CliState) -> None:
    """Show Agent self-translation session progress and GPU daemon status."""
    from cli_anything.manga_translator.core.agent_translator import get_agent_status

    proj = _require_project(state)
    res = get_agent_status(proj)
    _emit(
        state,
        res,
        f"Agent status active={res.get('active_session')} daemon_running={res.get('daemon_running')} "
        f"batch={res.get('current_batch_index', 0)}/{res.get('total_batches', 0)}",
    )
