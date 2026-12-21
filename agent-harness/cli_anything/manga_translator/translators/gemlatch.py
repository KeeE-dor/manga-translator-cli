"""Zero-popup GemLatch delegation translator for Compact TSV manga manifests."""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

from cli_anything.manga_translator.contracts.errors import MangaCliError
from cli_anything.manga_translator.contracts.models import (
    HealthStatus,
    TranslateReply,
    TranslatorCapabilities,
)
from cli_anything.manga_translator.core.manifest import (
    build_prev_context_turns,
    format_compact_tsv,
    format_prev_context_block,
    load_context_size_default,
    parse_patch_text,
)
from cli_anything.manga_translator.infra.glossary import (
    SessionGlossary,
    load_extract_glossary_default,
    parse_new_terms_block,
)
from cli_anything.manga_translator.infra.paths import find_repo_root
from cli_anything.manga_translator.infra.run_logger import (
    append_run_log,
    build_config_snapshot,
    build_translation_pairs,
    create_run_log_path,
    format_missing_ids,
    get_readable_log_path,
)
from cli_anything.manga_translator.translators.prompt_kit import (
    _DEFAULT_PROMPT_FILENAME,
    _END_MARKER,
    _EXIT_CODE_LABELS,
    _FENCE_RE,
    _HARD_FATAL_EXIT_CODES,
    _REFUSAL_PATTERN,
    _START_MARKER,
    _TRANSIENT_TOOL_ERROR_PATTERN,
    _build_subset_batch,
    _build_task_prompt,
    _extract_reply_meta,
    _format_combined_tsv,
    _is_moderation_refusal,
    _is_transient_tool_error,
    _iter_strings,
    _load_semantic_linebreak_config,
    _make_batch_obj,
    _merge_patch,
    _prepare_batch_attachments,
    _prepare_multimodal_images,
    _warn_cdp_reply_meta,
    build_batches,
    extract_translation_block,
    find_missing_entries,
    load_prompt_instructions,
    resolve_default_prompt_file,
    slice_manifest_batches,
)
from cli_anything.manga_translator.utils.manga_backend import find_gemlatch_binary

_LOG_LOCK = threading.Lock()


def create_gemlatch_log_path(
    prefix: str = "cli_gemlatch",
    repo_root: Optional[Path] = None,
) -> Optional[Path]:
    """Create a timestamped JSONL log path (backward-compatible alias for ``create_run_log_path``)."""
    return create_run_log_path(prefix=prefix, repo_root=repo_root)


def append_gemlatch_log(log_path: Optional[Path], event: dict[str, Any]) -> None:
    """Append one structured JSON event line (backward-compatible alias for ``append_run_log``)."""
    append_run_log(log_path, event)


class GemlatchError(MangaCliError):
    """Structured error raised when GemLatch delegation cannot complete."""

    def __init__(
        self,
        message: str,
        *,
        exit_code: int = 1,
        error: str = "gemlatch_error",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message, exit_code=exit_code, error=error, details=details)


def check_gemlatch_health(port: int = 3006, timeout_sec: float = 5.0) -> dict[str, Any]:
    """Check local GemLatch gateway health bypassing system proxies."""
    url = f"http://127.0.0.1:{int(port)}/health"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(url, method="GET")
    try:
        with opener.open(request, timeout=timeout_sec) as response:
            status_code = getattr(response, "status", 200)
            body = response.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        return {
            "ok": False,
            "error": "gateway_unreachable",
            "exit_code": 10,
            "url": url,
            "detail": str(exc),
        }

    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "error": "gateway_invalid_response",
            "exit_code": 10,
            "url": url,
            "status_code": status_code,
            "detail": f"Non-JSON response: {exc}",
        }

    is_ok = (
        status_code == 200
        and isinstance(payload, dict)
        and payload.get("status") == "ok"
        and payload.get("delegate") is True
    )
    return {
        "ok": is_ok,
        "error": None if is_ok else "gateway_delegate_disabled",
        "exit_code": 0 if is_ok else 10,
        "url": url,
        "status_code": status_code,
        "payload": payload,
    }


def _local_no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _list_cdp_pages(cdp_port: int, timeout_sec: float = 2.0) -> list[dict[str, Any]]:
    """Return all open page targets from Chrome CDP ``/json/list`` (best-effort)."""
    if not cdp_port or int(cdp_port) <= 0:
        return []
    url = f"http://127.0.0.1:{int(cdp_port)}/json/list"
    try:
        opener = _local_no_proxy_opener()
        with opener.open(url, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict) and item.get("type") == "page"]
    except Exception:
        pass
    return []


def _list_cdp_gemini_tab_ids(cdp_port: int, timeout_sec: float = 2.0) -> list[str]:
    """Return IDs of open ``gemini.google.com`` page tabs on the CDP browser."""
    ids: list[str] = []
    for page in _list_cdp_pages(cdp_port, timeout_sec=timeout_sec):
        tab_id = str(page.get("id") or "").strip()
        tab_url = str(page.get("url") or "").lower()
        if tab_id and "gemini.google.com" in tab_url:
            ids.append(tab_id)
    return ids


def _close_stale_cdp_gemini_tabs(
    cdp_port: int,
    old_tab_ids: list[str],
    *,
    keep_chat_url: Optional[str] = None,
    timeout_sec: float = 2.0,
) -> int:
    """Close previous Gemini tabs after ``--new-chat``, always keeping at least one page open."""
    if not old_tab_ids:
        return 0
    old_set = set(old_tab_ids)
    current_pages = _list_cdp_pages(cdp_port, timeout_sec=timeout_sec)
    if len(current_pages) <= 1:
        return 0

    keep_norm = str(keep_chat_url or "").strip().rstrip("/").lower()
    remaining_total = len(current_pages)
    closed = 0
    for page in current_pages:
        if remaining_total <= 1:
            break
        tab_id = str(page.get("id") or "").strip()
        tab_url = str(page.get("url") or "").strip()
        tab_url_norm = tab_url.rstrip("/").lower()
        if not tab_id or tab_id not in old_set:
            continue
        if "gemini.google.com" not in tab_url_norm:
            continue
        if keep_norm and (tab_url_norm == keep_norm or keep_norm in tab_url_norm):
            continue
        try:
            close_url = f"http://127.0.0.1:{int(cdp_port)}/json/close/{tab_id}"
            opener = _local_no_proxy_opener()
            with opener.open(close_url, timeout=timeout_sec):
                pass
            closed += 1
            remaining_total -= 1
        except Exception:
            continue
    return closed


def _extract_gemini_chat_id(chat_url: Optional[str]) -> Optional[str]:
    """Extract the conversation ID from a ``https://gemini.google.com/app/<id>`` URL."""
    text = str(chat_url or "").strip()
    if not text:
        return None
    m = re.search(r"/app/([A-Za-z0-9_-]{6,})", text)
    return m.group(1) if m else None


async def _delete_cdp_gemini_chat_async(ws_url: str, chat_id: str, timeout_sec: float = 8.0) -> bool:
    """Use Chrome CDP Runtime.evaluate on an open Gemini tab to delete ``chat_id`` from sidebar."""
    import websockets  # type: ignore

    js = f"""(async () => {{
      const sleep = (ms) => new Promise(r => setTimeout(r, ms));
      const chatId = {json.dumps(chat_id)};
      const findLink = () => Array.from(document.querySelectorAll('a[href*="/app/"]'))
        .find(a => (a.getAttribute('href') || '').includes('/app/' + chatId));

      let link = findLink();
      if (!link) {{
        const openBtn = document.querySelector(
          'button[data-test-id="side-nav-sparkle-button"], button[aria-label*="Open sidebar"], button[aria-label*="打开侧边栏"], button[aria-label*="Menu"]'
        );
        if (openBtn) {{
          openBtn.click();
          await sleep(450);
          link = findLink();
        }}
      }}
      if (!link) return {{ ok: false, reason: 'link_not_found' }};

      const container = link.closest('[data-test-id="conversation"]') || link.parentElement;
      const menuBtn = container && container.querySelector('button[data-test-id="actions-menu-button"]');
      if (!menuBtn) return {{ ok: false, reason: 'menu_btn_not_found' }};
      menuBtn.click();
      await sleep(300);

      const isDeleteText = (el) => {{
        const t = ((el.innerText || el.textContent || '') + ' ' + (el.getAttribute('aria-label') || '')).trim().toLowerCase();
        return t === 'delete' || t === '删除' || t.includes('delete') || t.includes('删除');
      }};
      let delBtn = document.querySelector('[data-test-id="delete-button"]');
      if (!delBtn) {{
        const candidates = Array.from(document.querySelectorAll('[role="menuitem"], [role="menu"] button, .mat-mdc-menu-content button'));
        delBtn = candidates.find(isDeleteText) || null;
      }}
      if (!delBtn) return {{ ok: false, reason: 'delete_btn_not_found' }};
      delBtn.click();
      await sleep(300);

      let confirmBtn = document.querySelector('[data-test-id="confirm-button"]');
      if (!confirmBtn) {{
        const dialogs = Array.from(document.querySelectorAll('[role="dialog"], mat-dialog-container, [aria-modal="true"]'));
        for (const dlg of dialogs) {{
          const btns = Array.from(dlg.querySelectorAll('button'));
          confirmBtn = btns.find(isDeleteText) || null;
          if (confirmBtn) break;
        }}
      }}
      if (!confirmBtn) return {{ ok: false, reason: 'confirm_btn_not_found' }};
      confirmBtn.click();
      await sleep(350);
      return {{ ok: true }};
    }})()"""

    async with websockets.connect(ws_url, open_timeout=timeout_sec, close_timeout=2.0, max_size=4 * 1024 * 1024) as ws:
        req = {
            "id": 1,
            "method": "Runtime.evaluate",
            "params": {"expression": js, "awaitPromise": True, "returnByValue": True},
        }
        await ws.send(json.dumps(req))
        raw = await asyncio.wait_for(ws.recv(), timeout=timeout_sec)
        resp = json.loads(raw)
        val = ((resp.get("result") or {}).get("result") or {}).get("value")
        return bool(isinstance(val, dict) and val.get("ok"))


def _delete_cdp_gemini_chat(cdp_port: int, chat_url_or_id: Optional[str], timeout_sec: float = 8.0) -> bool:
    """Best-effort delete a specific Gemini conversation ID from the sidebar via CDP."""
    chat_id = _extract_gemini_chat_id(chat_url_or_id) or (
        str(chat_url_or_id).strip()
        if chat_url_or_id and re.fullmatch(r"[A-Za-z0-9_-]{6,}", str(chat_url_or_id).strip())
        else None
    )
    if not chat_id:
        return False
    pages = _list_cdp_pages(cdp_port, timeout_sec=2.0)
    target = next(
        (
            p
            for p in pages
            if "gemini.google.com" in str(p.get("url") or "").lower()
            and p.get("webSocketDebuggerUrl")
        ),
        None,
    )
    if not target:
        return False
    try:
        return bool(
            asyncio.run(
                _delete_cdp_gemini_chat_async(
                    str(target["webSocketDebuggerUrl"]),
                    chat_id,
                    timeout_sec=timeout_sec,
                )
            )
        )
    except Exception:
        return False


def _invoke_gemlatch(
    binary: str,
    task_text: str,
    *,
    port: int,
    cdp_port: int,
    timeout_sec: int,
    continue_chat: bool,
    mention: str,
    web_model: Optional[str],
    ui_mode: Optional[str],
    attach_files: Optional[list[str]] = None,
    delete_old_chat_url: Optional[str] = None,
) -> dict[str, Any]:
    """Execute one ``gemlatch delegate`` invocation and return its parsed report JSON."""
    old_gemini_tabs = _list_cdp_gemini_tab_ids(cdp_port) if not continue_chat else []
    new_chat_url: Optional[str] = None
    result_report: Optional[dict[str, Any]] = None
    raised_exc: Optional[GemlatchError] = None
    try:
        with tempfile.TemporaryDirectory(prefix="mt_gemlatch_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            task_file = tmp_dir / "task.md"
            report_file = tmp_dir / "report.json"
            task_file.write_text(task_text, encoding="utf-8")

            cmd = [
                binary,
                "delegate",
                "--template",
                "recon",
                "--task-file",
                str(task_file),
                "--report-path",
                str(report_file),
                "--port",
                str(int(port)),
                "--cdp-port",
                str(int(cdp_port)),
                "--timeout-sec",
                str(int(timeout_sec)),
                "--format",
                "json",
                "--allow-text-sentinel",
            ]
            if continue_chat:
                cmd.append("--continue")
            else:
                cmd.extend(["--new-chat", "--mention", mention])
            if web_model:
                cmd.extend(["--web-model", web_model])
            if ui_mode:
                cmd.extend(["--ui-mode", ui_mode])
            if attach_files:
                for att in attach_files:
                    cmd.extend(["--attach", str(att)])
                cmd.append("--attach-any")

            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=int(timeout_sec) + 60,
                check=False,
            )

            if proc.returncode != 0:
                code_label = _EXIT_CODE_LABELS.get(proc.returncode, "gemlatch_failed")
                detail_payload: dict[str, Any] = {
                    "returncode": proc.returncode,
                    "stdout": proc.stdout.strip()[:1000],
                    "stderr": proc.stderr.strip()[:1000],
                }
                if report_file.is_file():
                    try:
                        detail_payload["report"] = json.loads(report_file.read_text(encoding="utf-8"))
                        if isinstance(detail_payload["report"], dict):
                            new_chat_url = detail_payload["report"].get("chat_url")
                    except (OSError, json.JSONDecodeError):
                        pass
                raised_exc = GemlatchError(
                    f"GemLatch exited with code {proc.returncode} ({code_label}).",
                    exit_code=proc.returncode,
                    error=code_label,
                    details=detail_payload,
                )
                raise raised_exc

            if report_file.is_file():
                try:
                    loaded = json.loads(report_file.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        new_chat_url = loaded.get("chat_url")
                        result_report = loaded
                        return loaded
                except json.JSONDecodeError:
                    pass

            if proc.stdout.strip():
                try:
                    loaded = json.loads(proc.stdout.strip())
                    if isinstance(loaded, dict):
                        new_chat_url = loaded.get("chat_url")
                        result_report = loaded
                        return loaded
                except json.JSONDecodeError:
                    result_report = {"summary": proc.stdout}
                    return result_report

            raised_exc = GemlatchError(
                "GemLatch completed without producing a readable report JSON.",
                exit_code=1,
                error="missing_report",
            )
            raise raised_exc
    finally:
        if not continue_chat and delete_old_chat_url:
            old_id = _extract_gemini_chat_id(delete_old_chat_url)
            new_id = _extract_gemini_chat_id(new_chat_url)
            deleted_ok: Optional[bool] = None
            if old_id and old_id != new_id:
                deleted_ok = _delete_cdp_gemini_chat(cdp_port, old_id)
                print(
                    f"[gemlatch] delete_old_chat id={old_id} new_id={new_id or 'none'} deleted={deleted_ok}",
                    file=sys.stderr,
                )
            elif old_id:
                print(
                    f"[gemlatch] skip delete_old_chat id={old_id} (same as new chat id)",
                    file=sys.stderr,
                )
            if deleted_ok is not None:
                if isinstance(result_report, dict):
                    result_report["delete_old_chat_ok"] = deleted_ok
                if raised_exc is not None and isinstance(raised_exc.details, dict):
                    raised_exc.details["delete_old_chat_ok"] = deleted_ok
        if old_gemini_tabs:
            _close_stale_cdp_gemini_tabs(cdp_port, old_gemini_tabs, keep_chat_url=new_chat_url)


class GemlatchTranslator:
    """GemLatch delegation translator implementing ``contracts.protocols.TranslatorBackend``."""

    name: str = "gemlatch"

    def __init__(
        self,
        *,
        port: int = 3006,
        cdp_port: int = 9333,
        mention: str = "Gemlatch",
        web_model: Optional[str] = None,
        ui_mode: Optional[str] = None,
        gemlatch_bin: Optional[str] = None,
    ) -> None:
        self.port = int(port)
        self.cdp_port = int(cdp_port)
        self.mention = mention
        self.web_model = web_model
        self.ui_mode = ui_mode
        self.gemlatch_bin = gemlatch_bin
        self._capabilities = TranslatorCapabilities(
            name=self.name,
            supports_continue_chat=True,
            supports_multimodal=True,
            supports_delete_old_chat=True,
            preferred_idle_flush_sec=1.5,
            requires_gateway=True,
            requires_browser=True,
        )

    def capabilities(self) -> TranslatorCapabilities:
        """Return advertised capabilities for this GemLatch translator backend."""
        return self._capabilities

    def health_check(self, *, timeout_sec: float = 5.0) -> HealthStatus:
        """Check whether the local GemLatch gateway is reachable."""
        raw = check_gemlatch_health(port=self.port, timeout_sec=timeout_sec)
        ok = bool(raw.get("ok"))
        return HealthStatus(
            ok=ok,
            backend=self.name,
            detail=str(raw.get("detail") or raw.get("url") or ""),
            error=raw.get("error"),
            exit_code=int(raw.get("exit_code") or (0 if ok else 10)),
            extra=raw,
        )

    check_health = health_check

    def translate_batch(
        self,
        prompt: str,
        *,
        attachments: Optional[list[str]] = None,
        continue_chat: bool = False,
        timeout_sec: int = 600,
        delete_old_chat_url: Optional[str] = None,
        **kwargs: Any,
    ) -> TranslateReply:
        """Send one batch prompt via GemLatch CLI and return a normalized ``TranslateReply``."""
        _ = kwargs
        binary = find_gemlatch_binary(self.gemlatch_bin)
        t0 = time.monotonic()
        raw = _invoke_gemlatch(
            binary,
            prompt,
            port=self.port,
            cdp_port=self.cdp_port,
            timeout_sec=int(timeout_sec),
            continue_chat=bool(continue_chat),
            mention=self.mention,
            web_model=self.web_model,
            ui_mode=self.ui_mode,
            attach_files=attachments,
            delete_old_chat_url=delete_old_chat_url,
        )
        elapsed_ms = int(round((time.monotonic() - t0) * 1000.0))
        return TranslateReply(
            text=str(raw.get("summary") or ""),
            raw_payload=raw,
            chat_url=raw.get("chat_url"),
            model=self.web_model,
            provider=self.name,
            elapsed_ms=elapsed_ms,
        )

    send_batch = translate_batch


def translate_via_gemlatch(
    project: dict[str, Any],
    manifest_data: dict[str, Any],
    *,
    target_lang: str = "CHS",
    prompt_file: Optional[str] = None,
    batch_regions: int = 150,
    cdp_port: int = 9333,
    port: int = 3006,
    mention: str = "Gemlatch",
    web_model: Optional[str] = None,
    ui_mode: Optional[str] = None,
    timeout_sec: int = 600,
    max_retries: int = 3,
    gemlatch_bin: Optional[str] = None,
    repo_root: Optional[Path] = None,
    on_batch_done: Optional[Any] = None,
    prompt_refresh_every: int = 30,
    skip_on_refusal: bool = True,
    semantic_linebreak: Optional[bool] = None,
    multimodal: bool = False,
    multimodal_max_size: int = 1280,
    delete_old_chat: bool = True,
    batch_pages: Optional[int] = None,
    glossary_file: Optional[str] = None,
    extract_glossary: Optional[bool] = None,
    save_glossary: bool = False,
    save_glossary_name: Optional[str] = None,
    context_size: Optional[int] = None,
    invoke_fn: Optional[Callable[..., dict[str, Any]]] = None,
    skip_gateway_check: bool = False,
) -> dict[str, Any]:
    """Translate a Compact TSV manifest end-to-end via GemLatch with missing-line retries.

    Never falls back silently if the gateway is unreachable or returns a non-zero exit code.
    """
    if not (skip_gateway_check and invoke_fn is not None):
        health = check_gemlatch_health(port=port)
        if not health.get("ok"):
            raise GemlatchError(
                f"GemLatch gateway unavailable at http://127.0.0.1:{port}/health "
                f"({health.get('error')}: {health.get('detail', '')}).",
                exit_code=10,
                error="gateway_unreachable",
                details=health,
            )

        binary = find_gemlatch_binary(gemlatch_bin)
    else:
        binary = ""
    caller = invoke_fn or _invoke_gemlatch
    resolved_prompt = resolve_default_prompt_file(prompt_file, repo_root=repo_root)
    prompt_instructions = load_prompt_instructions(prompt_file, repo_root=repo_root)
    cfg_lb_enabled, cfg_lb_prompt = _load_semantic_linebreak_config(repo_root)
    use_semantic_lb = cfg_lb_enabled if semantic_linebreak is None else bool(semantic_linebreak)
    lb_instructions = cfg_lb_prompt if use_semantic_lb else ""
    extra_glossary = project.get("glossary") if isinstance(project.get("glossary"), dict) else {}
    use_extract_glossary = (
        load_extract_glossary_default(repo_root) if extract_glossary is None else bool(extract_glossary)
    )
    session_glossary = SessionGlossary()
    session_glossary.load_initial(glossary_file, repo_root=repo_root, extra_flat=extra_glossary)

    def _batch_source_texts(b_obj: dict[str, Any]) -> list[str]:
        texts: list[str] = []
        for _did, t in (b_obj.get("dedup_entries") or {}).items():
            texts.append(str(t or ""))
        for _pidx, rows in (b_obj.get("pages") or {}).items():
            for _rid, t in rows:
                texts.append(str(t or ""))
        return texts

    extracted_terms_count = 0
    saved_glossary_path = ""
    if batch_pages is not None and int(batch_pages) > 0:
        pages_per_batch = int(batch_pages)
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
        batches = []
        if dedup_texts:
            d_lines = {did: all_dedup_lines.get(did, 1) for did in dedup_texts} if use_semantic_lb else None
            batches.append(_make_batch_obj(dedup_texts, {}, dedup_line_counts=d_lines, page_line_counts=None))
        for start in range(0, len(parsed_pages), pages_per_batch):
            chunk = parsed_pages[start : start + pages_per_batch]
            p_map = {pidx: rows for pidx, rows in chunk}
            p_lines = {pidx: all_page_lines.get(pidx, {}) for pidx, _ in chunk} if use_semantic_lb else None
            batches.append(_make_batch_obj({}, p_map, dedup_line_counts=None, page_line_counts=p_lines))
    else:
        batches = slice_manifest_batches(
            manifest_data,
            max_regions_per_batch=batch_regions,
            include_line_counts=use_semantic_lb,
        )
    session_t0 = time.monotonic()
    log_path = create_gemlatch_log_path("cli_gemlatch", repo_root=repo_root)
    readable_log_file = str(get_readable_log_path(log_path)) if log_path else ""
    append_gemlatch_log(
        log_path,
        {
            "event": "session_start",
            "batches": len(batches),
            "target_lang": target_lang,
            "prompt_file": resolved_prompt,
            "prompt_chars": len(prompt_instructions),
            "semantic_linebreak": use_semantic_lb,
            "multimodal": bool(multimodal),
            "delete_old_chat": bool(delete_old_chat),
            "max_retries": int(max_retries),
            "prompt_refresh_every": int(prompt_refresh_every),
            "config_snapshot": build_config_snapshot(repo_root=repo_root),
        },
    )

    if not batches:
        empty_patch: dict[str, Any] = {"dedup": {}, "pages": {}}
        append_gemlatch_log(
            log_path,
            {
                "event": "session_end",
                "batches": 0,
                "translated_regions": 0,
                "total_elapsed_ms": round((time.monotonic() - session_t0) * 1000.0, 2),
            },
        )
        return {
            "ok": True,
            "batches": 0,
            "translated_dedup": 0,
            "translated_regions": 0,
            "missing": {"missing_dedup": [], "missing_regions": [], "missing_count": 0},
            "skipped_batches": [],
            "log_file": str(log_path) if log_path else "",
            "readable_log_file": readable_log_file,
            "patch": empty_patch,
            "tsv": "",
        }

    combined_patch: dict[str, Any] = {"dedup": {}, "pages": {}}
    final_missing_dedup: list[str] = []
    final_missing_regions: list[list[int]] = []
    skipped_batches: list[dict[str, Any]] = []

    def _record_skipped_batch(b_idx: int, b_obj: dict[str, Any], reason: str) -> None:
        page_keys = sorted(b_obj.get("pages", {}).keys())
        skipped_batches.append(
            {
                "batch": b_idx,
                "pages": page_keys,
                "dedup_ids": list(b_obj.get("expected_dedup_ids") or []),
                "region_count": b_obj.get("region_count", 0),
                "reason": reason,
            }
        )
        final_missing_dedup.extend(b_obj.get("expected_dedup_ids") or [])
        final_missing_regions.extend(b_obj.get("expected_page_regions") or [])
        print(
            f"[batch {b_idx}/{len(batches)}] skipped (pages={page_keys}): {reason}",
            file=sys.stderr,
        )
        append_gemlatch_log(
            log_path,
            {
                "event": "batch_skipped",
                "batch": b_idx,
                "pages": page_keys,
                "region_count": b_obj.get("region_count", 0),
                "reason": reason,
            },
        )

    refresh_interval = max(0, int(prompt_refresh_every))
    effective_ctx_size = (
        load_context_size_default(repo_root) if context_size is None else max(0, int(context_size))
    )
    active_chat_url: Optional[str] = None
    try:
        for batch_idx, batch in enumerate(batches, start=1):
            include_guidelines = (
                batch_idx == 1
                or (refresh_interval > 0 and (batch_idx - 1) % refresh_interval == 0)
            )
            batch_glossary = session_glossary.match_for_texts(_batch_source_texts(batch))
            task_text = _build_task_prompt(
                batch,
                target_lang=target_lang,
                prompt_instructions=prompt_instructions,
                glossary=batch_glossary,
                batch_index=batch_idx,
                total_batches=len(batches),
                is_retry=False,
                include_guidelines=include_guidelines,
                line_break_instructions=lb_instructions,
                multimodal=bool(multimodal and batch.get("pages")),
                extract_glossary=use_extract_glossary,
            )
            batch_page_keys = sorted(int(k) for k in (batch.get("pages") or {}).keys())
            ctx_pages: list[Any] = []
            ctx_block = ""
            if batch_idx == 1 and batch_page_keys and min(batch_page_keys) > 0 and effective_ctx_size > 0:
                ctx_turns = build_prev_context_turns(project, min(batch_page_keys), context_size=effective_ctx_size)
                ctx_pages = [t.get("page") for t in ctx_turns if isinstance(t, dict)]
                ctx_block = format_prev_context_block(ctx_turns)
                if ctx_block:
                    task_text = f"{ctx_block}\n\n{task_text}"
            with tempfile.TemporaryDirectory(prefix="mt_mm_") as mm_dir:
                batch_attachments = (
                    _prepare_batch_attachments(project, batch, Path(mm_dir), max_size=multimodal_max_size)
                    if multimodal
                    else []
                )
                append_gemlatch_log(
                    log_path,
                    {
                        "event": "batch_request",
                        "batch": batch_idx,
                        "attempt": 0,
                        "pages": sorted(batch.get("pages", {}).keys()),
                        "region_count": batch.get("region_count", 0),
                        "continue_chat": bool(batch_idx > 1),
                        "include_guidelines": bool(include_guidelines),
                        "prompt_chars": len(task_text),
                        "prompt": task_text,
                        "context_pages": ctx_pages,
                        "context_chars": len(ctx_block),
                        "previous_context": ctx_block,
                        "matched_glossary": batch_glossary,
                        "attachments": len(batch_attachments),
                    },
                )
                call_t0 = time.monotonic()
                try:
                    report = caller(
                        binary,
                        task_text,
                        port=port,
                        cdp_port=cdp_port,
                        timeout_sec=timeout_sec,
                        continue_chat=(batch_idx > 1),
                        mention=mention,
                        web_model=web_model,
                        ui_mode=ui_mode,
                        attach_files=batch_attachments or None,
                    )
                    _warn_cdp_reply_meta(log_path, report, context=f"batch {batch_idx}")
                    if isinstance(report, dict) and report.get("chat_url"):
                        active_chat_url = str(report["chat_url"])
                except GemlatchError as exc:
                    call_elapsed_ms = round((time.monotonic() - call_t0) * 1000.0, 2)
                    append_gemlatch_log(
                        log_path,
                        {
                            "event": "batch_error",
                            "batch": batch_idx,
                            "attempt": 0,
                            "exit_code": exc.exit_code,
                            "error": exc.error,
                            "message": str(exc)[:500],
                            "elapsed_ms": call_elapsed_ms,
                            "details": exc.details,
                            "delete_old_chat_ok": exc.details.get("delete_old_chat_ok") if isinstance(exc.details, dict) else None,
                            "traceback": traceback.format_exc(),
                        },
                    )
                    if isinstance(exc.details, dict):
                        rep = exc.details.get("report")
                        if isinstance(rep, dict) and rep.get("chat_url"):
                            active_chat_url = str(rep["chat_url"])
                    if not skip_on_refusal or exc.exit_code in _HARD_FATAL_EXIT_CODES:
                        raise
                    report = {"summary": str(exc)}
                call_elapsed_ms = round((time.monotonic() - call_t0) * 1000.0, 2)

            new_terms_0: list[dict[str, Any]] = []
            if use_extract_glossary:
                new_terms_0 = parse_new_terms_block(report)
                extracted_terms_count += session_glossary.merge_terms(new_terms_0)

            block = extract_translation_block(report)
            batch_patch = parse_patch_text(block) if block else {"dedup": {}, "pages": {}}
            _merge_patch(combined_patch, batch_patch)

            missing_info = find_missing_entries(batch, batch_patch)
            retry_round = 0
            last_refusal = (not block) and _is_moderation_refusal(report)
            last_tool_error = (not block) and _is_transient_tool_error(report)
            raw_reply_0 = str(report.get("summary") or "") if isinstance(report, dict) else ""
            append_gemlatch_log(
                log_path,
                {
                    "event": "batch_response",
                    "batch": batch_idx,
                    "attempt": 0,
                    "elapsed_ms": call_elapsed_ms,
                    "has_block": bool(block),
                    "missing_count": missing_info["missing_count"],
                    "missing_ids": format_missing_ids(missing_info),
                    "refusal": last_refusal,
                    "tool_error": last_tool_error,
                    "chat_url": report.get("chat_url") if isinstance(report, dict) else None,
                    "reply_excerpt": raw_reply_0[:600],
                    "raw_reply": raw_reply_0,
                    "extracted_tsv": block or "",
                    "translations": build_translation_pairs(batch, batch_patch),
                    "extracted_terms": new_terms_0,
                    **_extract_reply_meta(report),
                },
            )
            batch_pages_dict = batch.get("pages") or {}
            if len(batch_pages_dict) > 1 and missing_info["missing_count"] > 0 and (last_refusal or last_tool_error):
                br_stage = "batch_tool_error_retry" if (last_tool_error and not last_refusal) else "batch_refusal_retry"
                br_glossary = session_glossary.match_for_texts(_batch_source_texts(batch))
                br_task = _build_task_prompt(
                    batch,
                    target_lang=target_lang,
                    prompt_instructions=prompt_instructions,
                    glossary=br_glossary,
                    batch_index=batch_idx,
                    total_batches=len(batches),
                    is_retry=True,
                    include_guidelines=True,
                    line_break_instructions=lb_instructions,
                    multimodal=False,
                    extract_glossary=use_extract_glossary,
                )
                first_batch_page = min(int(k) for k in batch_pages_dict.keys())
                br_ctx_pages: list[Any] = []
                br_ctx_block = ""
                if first_batch_page > 0 and effective_ctx_size > 0:
                    br_ctx_turns = build_prev_context_turns(project, first_batch_page, context_size=effective_ctx_size)
                    br_ctx_pages = [t.get("page") for t in br_ctx_turns if isinstance(t, dict)]
                    br_ctx_block = format_prev_context_block(br_ctx_turns)
                    if br_ctx_block:
                        br_task = f"{br_ctx_block}\n\n{br_task}"
                append_gemlatch_log(
                    log_path,
                    {
                        "event": "batch_request",
                        "stage": br_stage,
                        "batch": batch_idx,
                        "attempt": 1,
                        "pages": sorted(batch_pages_dict.keys()),
                        "region_count": batch.get("region_count", 0),
                        "continue_chat": False,
                        "include_guidelines": True,
                        "prompt_chars": len(br_task),
                        "prompt": br_task,
                        "context_pages": br_ctx_pages,
                        "context_chars": len(br_ctx_block),
                        "previous_context": br_ctx_block,
                        "matched_glossary": br_glossary,
                        "delete_old_chat_url": active_chat_url if delete_old_chat else None,
                    },
                )
                br_refusal = False
                br_t0 = time.monotonic()
                try:
                    br_report = caller(
                        binary,
                        br_task,
                        port=port,
                        cdp_port=cdp_port,
                        timeout_sec=timeout_sec,
                        continue_chat=False,
                        mention=mention,
                        web_model=web_model,
                        ui_mode=ui_mode,
                        delete_old_chat_url=(active_chat_url if delete_old_chat else None),
                    )
                    _warn_cdp_reply_meta(log_path, br_report, context=f"batch {batch_idx} retry")
                    if isinstance(br_report, dict) and br_report.get("chat_url"):
                        active_chat_url = str(br_report["chat_url"])
                except GemlatchError as exc:
                    br_elapsed_ms = round((time.monotonic() - br_t0) * 1000.0, 2)
                    append_gemlatch_log(
                        log_path,
                        {
                            "event": "batch_error",
                            "stage": br_stage,
                            "batch": batch_idx,
                            "attempt": 1,
                            "exit_code": exc.exit_code,
                            "error": exc.error,
                            "message": str(exc)[:500],
                            "elapsed_ms": br_elapsed_ms,
                            "details": exc.details,
                            "delete_old_chat_ok": exc.details.get("delete_old_chat_ok") if isinstance(exc.details, dict) else None,
                            "traceback": traceback.format_exc(),
                        },
                    )
                    if isinstance(exc.details, dict):
                        rep = exc.details.get("report")
                        if isinstance(rep, dict) and rep.get("chat_url"):
                            active_chat_url = str(rep["chat_url"])
                    if not skip_on_refusal or exc.exit_code in _HARD_FATAL_EXIT_CODES:
                        raise
                    br_refusal = _is_moderation_refusal(str(exc)) or _is_moderation_refusal(exc.details)
                    br_report = {"summary": str(exc)}
                br_elapsed_ms = round((time.monotonic() - br_t0) * 1000.0, 2)
                br_terms: list[dict[str, Any]] = []
                if use_extract_glossary:
                    br_terms = parse_new_terms_block(br_report)
                    extracted_terms_count += session_glossary.merge_terms(br_terms)
                br_block = extract_translation_block(br_report)
                br_patch = parse_patch_text(br_block) if br_block else {"dedup": {}, "pages": {}}
                _merge_patch(batch_patch, br_patch)
                _merge_patch(combined_patch, br_patch)
                last_refusal = br_refusal or ((not br_block) and _is_moderation_refusal(br_report))
                missing_info = find_missing_entries(batch, batch_patch)
                br_raw_reply = str(br_report.get("summary") or "") if isinstance(br_report, dict) else ""
                append_gemlatch_log(
                    log_path,
                    {
                        "event": "batch_response",
                        "stage": br_stage,
                        "batch": batch_idx,
                        "attempt": 1,
                        "elapsed_ms": br_elapsed_ms,
                        "has_block": bool(br_block),
                        "missing_count": missing_info["missing_count"],
                        "missing_ids": format_missing_ids(missing_info),
                        "refusal": last_refusal,
                        "chat_url": br_report.get("chat_url") if isinstance(br_report, dict) else None,
                        "reply_excerpt": br_raw_reply[:600],
                        "raw_reply": br_raw_reply,
                        "extracted_tsv": br_block or "",
                        "translations": build_translation_pairs(batch, br_patch),
                        "extracted_terms": br_terms,
                        **_extract_reply_meta(br_report),
                    },
                )
            if len(batch_pages_dict) > 1 and missing_info["missing_count"] > 0:
                missing_pairs = {(int(p[0]), int(p[1])) for p in (missing_info.get("missing_regions") or [])}
                fallback_pages = [pidx for pidx in sorted(batch_pages_dict.keys()) if any((pidx, int(rid)) in missing_pairs for rid, _ in batch_pages_dict[pidx])]
                if fallback_pages:
                    append_gemlatch_log(
                        log_path,
                        {
                            "event": "batch_fallback_to_single_page",
                            "batch": batch_idx,
                            "batch_pages": sorted(batch_pages_dict.keys()),
                            "fallback_pages": fallback_pages,
                            "refusal": last_refusal,
                        },
                    )
                    print(
                        f"[batch {batch_idx}/{len(batches)}] fallback to single-page retry for {fallback_pages}",
                        file=sys.stderr,
                    )
                    for fpidx in fallback_pages:
                        f_rows = batch_pages_dict[fpidx]
                        f_lines = (batch.get("page_line_counts") or {}).get(fpidx) if batch.get("page_line_counts") else None
                        f_batch = _make_batch_obj({}, {fpidx: f_rows}, page_line_counts={fpidx: f_lines} if f_lines else None)
                        f_patch: dict[str, Any] = {"dedup": {}, "pages": {}}
                        existing_fp = (batch_patch.get("pages") or {}).get(fpidx)
                        if existing_fp:
                            f_patch["pages"][fpidx] = dict(existing_fp)
                        f_missing = find_missing_entries(f_batch, f_patch)
                        f_refusal = last_refusal
                        f_attempts = max(1, int(max_retries))
                        for f_attempt in range(1, f_attempts + 1):
                            if f_missing["missing_count"] == 0:
                                break
                            f_sub = _build_subset_batch(f_batch, f_missing) if f_attempt > 1 else f_batch
                            f_glossary = session_glossary.match_for_texts(_batch_source_texts(f_sub))
                            f_task = _build_task_prompt(
                                f_sub,
                                target_lang=target_lang,
                                prompt_instructions=prompt_instructions,
                                glossary=f_glossary,
                                batch_index=batch_idx,
                                total_batches=len(batches),
                                is_retry=True,
                                include_guidelines=True,
                                line_break_instructions=lb_instructions,
                                extract_glossary=use_extract_glossary,
                            )
                            f_ctx_pages: list[Any] = []
                            f_ctx_block = ""
                            if fpidx > 0 and effective_ctx_size > 0:
                                f_ctx_turns = build_prev_context_turns(project, fpidx, context_size=effective_ctx_size)
                                f_ctx_pages = [t.get("page") for t in f_ctx_turns if isinstance(t, dict)]
                                f_ctx_block = format_prev_context_block(f_ctx_turns)
                                if f_ctx_block:
                                    f_task = f"{f_ctx_block}\n\n{f_task}"
                            f_del_url = active_chat_url if delete_old_chat else None
                            append_gemlatch_log(
                                log_path,
                                {
                                    "event": "batch_request",
                                    "stage": "single_page_fallback",
                                    "batch": batch_idx,
                                    "page": fpidx,
                                    "pages": [fpidx],
                                    "attempt": f_attempt,
                                    "region_count": f_sub.get("region_count", 0),
                                    "continue_chat": False,
                                    "include_guidelines": True,
                                    "prompt_chars": len(f_task),
                                    "prompt": f_task,
                                    "context_pages": f_ctx_pages,
                                    "context_chars": len(f_ctx_block),
                                    "previous_context": f_ctx_block,
                                    "matched_glossary": f_glossary,
                                    "delete_old_chat_url": f_del_url,
                                },
                            )
                            f_t0 = time.monotonic()
                            try:
                                f_report = caller(
                                    binary,
                                    f_task,
                                    port=port,
                                    cdp_port=cdp_port,
                                    timeout_sec=timeout_sec,
                                    continue_chat=False,
                                    mention=mention,
                                    web_model=web_model,
                                    ui_mode=ui_mode,
                                    delete_old_chat_url=f_del_url,
                                )
                                _warn_cdp_reply_meta(log_path, f_report, context=f"batch {batch_idx} page {fpidx}")
                                if isinstance(f_report, dict) and f_report.get("chat_url"):
                                    active_chat_url = str(f_report["chat_url"])
                            except GemlatchError as exc:
                                f_elapsed_ms = round((time.monotonic() - f_t0) * 1000.0, 2)
                                append_gemlatch_log(
                                    log_path,
                                    {
                                        "event": "batch_error",
                                        "stage": "single_page_fallback",
                                        "batch": batch_idx,
                                        "page": fpidx,
                                        "attempt": f_attempt,
                                        "exit_code": exc.exit_code,
                                        "error": exc.error,
                                        "message": str(exc)[:500],
                                        "elapsed_ms": f_elapsed_ms,
                                        "details": exc.details,
                                        "delete_old_chat_ok": exc.details.get("delete_old_chat_ok") if isinstance(exc.details, dict) else None,
                                        "traceback": traceback.format_exc(),
                                    },
                                )
                                if isinstance(exc.details, dict):
                                    rep = exc.details.get("report")
                                    if isinstance(rep, dict) and rep.get("chat_url"):
                                        active_chat_url = str(rep["chat_url"])
                                if not skip_on_refusal or exc.exit_code in _HARD_FATAL_EXIT_CODES:
                                    raise
                                f_refusal = f_refusal or _is_moderation_refusal(str(exc)) or _is_moderation_refusal(exc.details)
                                continue
                            f_elapsed_ms = round((time.monotonic() - f_t0) * 1000.0, 2)
                            f_terms: list[dict[str, Any]] = []
                            if use_extract_glossary:
                                f_terms = parse_new_terms_block(f_report)
                                extracted_terms_count += session_glossary.merge_terms(f_terms)
                            f_block = extract_translation_block(f_report)
                            f_raw_reply = str(f_report.get("summary") or "") if isinstance(f_report, dict) else ""
                            if (not f_block) and _is_moderation_refusal(f_report):
                                f_refusal = True
                                append_gemlatch_log(
                                    log_path,
                                    {
                                        "event": "batch_response",
                                        "stage": "single_page_fallback",
                                        "batch": batch_idx,
                                        "page": fpidx,
                                        "attempt": f_attempt,
                                        "elapsed_ms": f_elapsed_ms,
                                        "has_block": False,
                                        "missing_count": f_missing["missing_count"],
                                        "missing_ids": format_missing_ids(f_missing),
                                        "refusal": True,
                                        "chat_url": f_report.get("chat_url") if isinstance(f_report, dict) else None,
                                        "reply_excerpt": f_raw_reply[:600],
                                        "raw_reply": f_raw_reply,
                                        "extracted_tsv": "",
                                        "translations": [],
                                        "extracted_terms": f_terms,
                                        "delete_old_chat_ok": f_report.get("delete_old_chat_ok") if isinstance(f_report, dict) else None,
                                    },
                                )
                                continue
                            f_p = parse_patch_text(f_block) if f_block else {"dedup": {}, "pages": {}}
                            _merge_patch(f_patch, f_p)
                            _merge_patch(batch_patch, f_p)
                            _merge_patch(combined_patch, f_p)
                            f_missing = find_missing_entries(f_batch, f_patch)
                            append_gemlatch_log(
                                log_path,
                                {
                                    "event": "batch_response",
                                    "stage": "single_page_fallback",
                                    "batch": batch_idx,
                                    "page": fpidx,
                                    "attempt": f_attempt,
                                    "elapsed_ms": f_elapsed_ms,
                                    "has_block": bool(f_block),
                                    "missing_count": f_missing["missing_count"],
                                    "missing_ids": format_missing_ids(f_missing),
                                    "refusal": False,
                                    "chat_url": f_report.get("chat_url") if isinstance(f_report, dict) else None,
                                    "reply_excerpt": f_raw_reply[:600],
                                    "raw_reply": f_raw_reply,
                                    "extracted_tsv": f_block or "",
                                    "translations": build_translation_pairs(f_sub, f_p),
                                    "extracted_terms": f_terms,
                                    "delete_old_chat_ok": f_report.get("delete_old_chat_ok") if isinstance(f_report, dict) else None,
                                },
                            )
                        if f_missing["missing_count"] == len(f_rows) and not (f_patch.get("pages") or {}).get(fpidx) and skip_on_refusal:
                            reason = "moderation_refusal" if f_refusal else "no_translation_returned"
                            _record_skipped_batch(batch_idx, f_batch, f"{reason} (after {f_attempts} retries)")
                    missing_info = find_missing_entries(batch, batch_patch)
                    existing_dedup = set(final_missing_dedup)
                    for item in missing_info["missing_dedup"]:
                        key = item if isinstance(item, str) else json.dumps(item, sort_keys=True, ensure_ascii=False)
                        if key not in existing_dedup:
                            existing_dedup.add(key)
                            final_missing_dedup.append(item)
                    existing_regions = {
                        (r.get("page"), r.get("index")) if isinstance(r, dict) else (tuple(r) if isinstance(r, list) else r)
                        for r in final_missing_regions
                    }
                    for r in missing_info["missing_regions"]:
                        rkey = (r.get("page"), r.get("index")) if isinstance(r, dict) else (tuple(r) if isinstance(r, list) else r)
                        if rkey not in existing_regions:
                            existing_regions.add(rkey)
                            final_missing_regions.append(r)
            else:
                while missing_info["missing_count"] > 0 and retry_round < max(0, int(max_retries)):
                    retry_round += 1
                    subset_batch = _build_subset_batch(batch, missing_info)
                    retry_glossary = session_glossary.match_for_texts(_batch_source_texts(subset_batch))
                    retry_task = _build_task_prompt(
                        subset_batch,
                        target_lang=target_lang,
                        prompt_instructions=prompt_instructions,
                        glossary=retry_glossary,
                        batch_index=batch_idx,
                        total_batches=len(batches),
                        is_retry=True,
                        include_guidelines=True,
                        line_break_instructions=lb_instructions,
                        extract_glossary=use_extract_glossary,
                    )
                    subset_page_keys = sorted(int(k) for k in (subset_batch.get("pages") or {}).keys())
                    r_ctx_pages: list[Any] = []
                    r_ctx_block = ""
                    if subset_page_keys and min(subset_page_keys) > 0 and effective_ctx_size > 0:
                        r_ctx_turns = build_prev_context_turns(project, min(subset_page_keys), context_size=effective_ctx_size)
                        r_ctx_pages = [t.get("page") for t in r_ctx_turns if isinstance(t, dict)]
                        r_ctx_block = format_prev_context_block(r_ctx_turns)
                        if r_ctx_block:
                            retry_task = f"{r_ctx_block}\n\n{retry_task}"
                    append_gemlatch_log(
                        log_path,
                        {
                            "event": "batch_request",
                            "batch": batch_idx,
                            "attempt": retry_round,
                            "pages": sorted(subset_batch.get("pages", {}).keys()),
                            "region_count": subset_batch.get("region_count", 0),
                            "continue_chat": False,
                            "include_guidelines": True,
                            "prompt_chars": len(retry_task),
                            "prompt": retry_task,
                            "context_pages": r_ctx_pages,
                            "context_chars": len(r_ctx_block),
                            "previous_context": r_ctx_block,
                            "matched_glossary": retry_glossary,
                            "delete_old_chat_url": active_chat_url if delete_old_chat else None,
                        },
                    )
                    r_t0 = time.monotonic()
                    try:
                        retry_report = caller(
                            binary,
                            retry_task,
                            port=port,
                            cdp_port=cdp_port,
                            timeout_sec=timeout_sec,
                            continue_chat=False,
                            mention=mention,
                            web_model=web_model,
                            ui_mode=ui_mode,
                            delete_old_chat_url=(active_chat_url if delete_old_chat else None),
                        )
                        _warn_cdp_reply_meta(log_path, retry_report, context=f"batch {batch_idx} retry {retry_round}")
                        if isinstance(retry_report, dict) and retry_report.get("chat_url"):
                            active_chat_url = str(retry_report["chat_url"])
                    except GemlatchError as exc:
                        r_elapsed_ms = round((time.monotonic() - r_t0) * 1000.0, 2)
                        append_gemlatch_log(
                            log_path,
                            {
                                "event": "batch_error",
                                "batch": batch_idx,
                                "attempt": retry_round,
                                "exit_code": exc.exit_code,
                                "error": exc.error,
                                "message": str(exc)[:500],
                                "elapsed_ms": r_elapsed_ms,
                                "details": exc.details,
                                "delete_old_chat_ok": exc.details.get("delete_old_chat_ok") if isinstance(exc.details, dict) else None,
                                "traceback": traceback.format_exc(),
                            },
                        )
                        if isinstance(exc.details, dict):
                            rep = exc.details.get("report")
                            if isinstance(rep, dict) and rep.get("chat_url"):
                                active_chat_url = str(rep["chat_url"])
                        if not skip_on_refusal or exc.exit_code in _HARD_FATAL_EXIT_CODES:
                            raise
                        print(
                            f"[batch {batch_idx}/{len(batches)}] retry {retry_round}/{max(0, int(max_retries))} failed: {exc}",
                            file=sys.stderr,
                        )
                        last_refusal = last_refusal or _is_moderation_refusal(str(exc)) or _is_moderation_refusal(exc.details)
                        continue
                    r_elapsed_ms = round((time.monotonic() - r_t0) * 1000.0, 2)
                    r_terms: list[dict[str, Any]] = []
                    if use_extract_glossary:
                        r_terms = parse_new_terms_block(retry_report)
                        extracted_terms_count += session_glossary.merge_terms(r_terms)
                    retry_block = extract_translation_block(retry_report)
                    retry_refusal = (not retry_block) and _is_moderation_refusal(retry_report)
                    r_raw_reply = str(retry_report.get("summary") or "") if isinstance(retry_report, dict) else ""
                    if retry_refusal:
                        last_refusal = True
                        print(
                            f"[batch {batch_idx}/{len(batches)}] retry {retry_round}/{max(0, int(max_retries))} hit moderation refusal",
                            file=sys.stderr,
                        )
                        append_gemlatch_log(
                            log_path,
                            {
                                "event": "batch_response",
                                "batch": batch_idx,
                                "attempt": retry_round,
                                "elapsed_ms": r_elapsed_ms,
                                "has_block": False,
                                "missing_count": missing_info["missing_count"],
                                "missing_ids": format_missing_ids(missing_info),
                                "refusal": True,
                                "chat_url": retry_report.get("chat_url") if isinstance(retry_report, dict) else None,
                                "reply_excerpt": r_raw_reply[:600],
                                "raw_reply": r_raw_reply,
                                "extracted_tsv": "",
                                "translations": [],
                                "extracted_terms": r_terms,
                                "delete_old_chat_ok": retry_report.get("delete_old_chat_ok") if isinstance(retry_report, dict) else None,
                            },
                        )
                        continue
                    retry_patch = parse_patch_text(retry_block) if retry_block else {"dedup": {}, "pages": {}}
                    _merge_patch(combined_patch, retry_patch)
                    _merge_patch(batch_patch, retry_patch)
                    missing_info = find_missing_entries(batch, batch_patch)
                    append_gemlatch_log(
                        log_path,
                        {
                            "event": "batch_response",
                            "batch": batch_idx,
                            "attempt": retry_round,
                            "elapsed_ms": r_elapsed_ms,
                            "has_block": bool(retry_block),
                            "missing_count": missing_info["missing_count"],
                            "missing_ids": format_missing_ids(missing_info),
                            "refusal": False,
                            "chat_url": retry_report.get("chat_url") if isinstance(retry_report, dict) else None,
                            "reply_excerpt": r_raw_reply[:600],
                            "raw_reply": r_raw_reply,
                            "extracted_tsv": retry_block or "",
                            "translations": build_translation_pairs(subset_batch, retry_patch),
                            "extracted_terms": r_terms,
                            "delete_old_chat_ok": retry_report.get("delete_old_chat_ok") if isinstance(retry_report, dict) else None,
                        },
                    )

            if (
                skip_on_refusal
                and missing_info["missing_count"] == batch.get("region_count", 0)
                and batch.get("region_count", 0) > 0
                and not batch_patch.get("dedup")
                and not any(batch_patch.get("pages", {}).values())
            ):
                reason = "moderation_refusal" if last_refusal else "no_translation_returned"
                _record_skipped_batch(batch_idx, batch, f"{reason} (after {retry_round} retries)")
                continue

            existing_dedup = set(final_missing_dedup)
            for item in missing_info["missing_dedup"]:
                key = item if isinstance(item, str) else json.dumps(item, sort_keys=True, ensure_ascii=False)
                if key not in existing_dedup:
                    existing_dedup.add(key)
                    final_missing_dedup.append(item)
            existing_regions = {
                (r.get("page"), r.get("index")) if isinstance(r, dict) else (tuple(r) if isinstance(r, list) else r)
                for r in final_missing_regions
            }
            for r in missing_info["missing_regions"]:
                rkey = (r.get("page"), r.get("index")) if isinstance(r, dict) else (tuple(r) if isinstance(r, list) else r)
                if rkey not in existing_regions:
                    existing_regions.add(rkey)
                    final_missing_regions.append(r)

            if callable(on_batch_done):
                on_batch_done(batch_idx, len(batches), batch_patch, missing_info)

        if delete_old_chat and active_chat_url:
            del_t0 = time.monotonic()
            deleted_final = _delete_cdp_gemini_chat(cdp_port, active_chat_url)
            append_gemlatch_log(
                log_path,
                {
                    "event": "final_chat_cleanup",
                    "chat_url": active_chat_url,
                    "deleted": deleted_final,
                    "elapsed_ms": round((time.monotonic() - del_t0) * 1000.0, 2),
                },
            )
    finally:
        if save_glossary and session_glossary.count() > 0:
            default_name = save_glossary_name or str(project.get("name") or "session_glossary")
            try:
                saved_path = session_glossary.save_to(default_name, repo_root=repo_root)
                saved_glossary_path = str(saved_path)
            except Exception as gl_exc:
                saved_glossary_path = ""
                append_gemlatch_log(
                    log_path,
                    {
                        "event": "save_glossary_error",
                        "name": default_name,
                        "error": str(gl_exc),
                        "traceback": traceback.format_exc(),
                    },
                )
        session_glossary.clear()

    translated_regions = sum(len(v) for v in combined_patch["pages"].values())
    append_gemlatch_log(
        log_path,
        {
            "event": "session_end",
            "batches": len(batches),
            "translated_dedup": len(combined_patch["dedup"]),
            "translated_regions": translated_regions,
            "missing_count": len(final_missing_dedup) + len(final_missing_regions),
            "skipped_batches": len(skipped_batches),
            "extracted_terms_count": extracted_terms_count,
            "saved_glossary_path": saved_glossary_path,
            "total_elapsed_ms": round((time.monotonic() - session_t0) * 1000.0, 2),
        },
    )
    return {
        "ok": True,
        "batches": len(batches),
        "translated_dedup": len(combined_patch["dedup"]),
        "translated_regions": translated_regions,
        "missing": {
            "missing_dedup": final_missing_dedup,
            "missing_regions": final_missing_regions,
            "missing_count": len(final_missing_dedup) + len(final_missing_regions),
        },
        "skipped_batches": skipped_batches,
        "extracted_terms_count": extracted_terms_count,
        "saved_glossary_path": saved_glossary_path,
        "log_file": str(log_path) if log_path else "",
        "readable_log_file": readable_log_file,
        "patch": combined_patch,
        "tsv": _format_combined_tsv(combined_patch),
    }


__all__ = [
    "GemlatchError",
    "GemlatchTranslator",
    "_DEFAULT_PROMPT_FILENAME",
    "_END_MARKER",
    "_EXIT_CODE_LABELS",
    "_FENCE_RE",
    "_HARD_FATAL_EXIT_CODES",
    "_LOG_LOCK",
    "_REFUSAL_PATTERN",
    "_START_MARKER",
    "_TRANSIENT_TOOL_ERROR_PATTERN",
    "_build_subset_batch",
    "_build_task_prompt",
    "_close_stale_cdp_gemini_tabs",
    "_delete_cdp_gemini_chat",
    "_delete_cdp_gemini_chat_async",
    "_extract_gemini_chat_id",
    "_extract_reply_meta",
    "_format_combined_tsv",
    "_invoke_gemlatch",
    "_is_moderation_refusal",
    "_is_transient_tool_error",
    "_iter_strings",
    "_list_cdp_gemini_tab_ids",
    "_list_cdp_pages",
    "_load_semantic_linebreak_config",
    "_local_no_proxy_opener",
    "_make_batch_obj",
    "_merge_patch",
    "_prepare_batch_attachments",
    "_prepare_multimodal_images",
    "_warn_cdp_reply_meta",
    "append_gemlatch_log",
    "build_batches",
    "build_prev_context_turns",
    "check_gemlatch_health",
    "create_gemlatch_log_path",
    "extract_translation_block",
    "find_gemlatch_binary",
    "find_missing_entries",
    "find_repo_root",
    "format_compact_tsv",
    "format_prev_context_block",
    "load_prompt_instructions",
    "resolve_default_prompt_file",
    "slice_manifest_batches",
    "translate_via_gemlatch",
]
