"""Raw Chrome DevTools Protocol (HTTP + WebSocket) interaction engine."""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.infra.paths import find_repo_root
from cli_anything.manga_translator.translators.cdp.profiles import (
    SITE_PROFILES,
    WebCdpError,
    _AUTO_SITE_PRIORITY,
    _CAPTCHA_TEXT_MARKERS,
    _CAPTCHA_URL_MARKERS,
    _RATE_LIMIT_TEXT_MARKERS,
    _THINKING_PLACEHOLDERS,
    _detect_rate_limit_or_captcha,
    detect_site_from_url,
    load_cdp_site_profile,
)

_POLL_INTERVAL_SEC = 0.8
_DEFAULT_THINKING_STALL_TIMEOUT_SEC = 60.0
_DEFAULT_GEMINI_MODEL = "helium"
_DEFAULT_GEMINI_THINKING_LEVEL = "low"
_SEND_PRE_DELAY_RANGE = (0.55, 1.35)
_BATCH_COOLDOWN_RANGE = (3.0, 8.0)
_LAST_CDP_FINISH_TS: float = 0.0
_LOCAL_CDP_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes"})


def _resolve_gemini_model_target() -> tuple[str, str]:
    """Resolve desired Gemini Web model & thinking level from env overrides.

    Defaults to ``("helium", "low")``. Set ``MANGA_TRANSLATOR_CDP_MODEL=none`` (or ``off``)
    or ``MANGA_TRANSLATOR_CDP_THINKING_LEVEL=none`` to disable automatic switching.
    """
    raw_model = os.environ.get("MANGA_TRANSLATOR_CDP_MODEL")
    model = _DEFAULT_GEMINI_MODEL if raw_model is None else raw_model.strip().lower()
    if model in {"none", "off", "keep", "auto_keep"}:
        model = ""
    raw_level = os.environ.get("MANGA_TRANSLATOR_CDP_THINKING_LEVEL")
    level = _DEFAULT_GEMINI_THINKING_LEVEL if raw_level is None else raw_level.strip().lower()
    if level in {"none", "off", "keep"}:
        level = ""
    return model, level


async def _ensure_gemini_model_and_thinking(
    cdp: "_CdpSession",
    *,
    target_model: str,
    target_thinking: str,
    check_thinking: bool = True,
) -> dict[str, Any]:
    """Best-effort switch of Gemini Web model and thinking level via verified DOM selectors."""
    result: dict[str, Any] = {
        "model_switched": False,
        "thinking_switched": False,
        "target_model": target_model,
        "target_thinking": target_thinking,
    }
    if not target_model and not (check_thinking and target_thinking):
        return result

    btn_sel = 'button[data-test-id="bard-mode-menu-button"]'

    async def _close_menu(times: int = 1) -> None:
        for _ in range(times):
            await cdp.send(
                "Input.dispatchKeyEvent",
                {"type": "keyDown", "key": "Escape", "code": "Escape", "windowsVirtualKeyCode": 27},
            )
            await cdp.send(
                "Input.dispatchKeyEvent",
                {"type": "keyUp", "key": "Escape", "code": "Escape", "windowsVirtualKeyCode": 27},
            )
            await asyncio.sleep(0.1)

    try:
        info = await cdp.eval_js(
            f"""(() => {{
                const btn = document.querySelector({json.dumps(btn_sel)});
                if (!btn || btn.offsetParent === null) return null;
                return {{
                    text: (btn.innerText || '').trim(),
                    aria: (btn.getAttribute('aria-label') || '').trim(),
                }};
            }})()"""
        )
        if not isinstance(info, dict):
            return result

        cur_label = f"{info.get('aria', '')} {info.get('text', '')}".lower()
        need_model = bool(target_model and target_model not in cur_label)
        need_thinking = bool(check_thinking and target_thinking)
        if not need_model and not need_thinking:
            return result

        async def _open_menu() -> bool:
            return bool(
                await cdp.eval_js(
                    f"""(() => {{
                        const btn = document.querySelector({json.dumps(btn_sel)});
                        if (!btn || btn.offsetParent === null) return false;
                        btn.click();
                        return true;
                    }})()"""
                )
            )

        if not await _open_menu():
            return result
        await asyncio.sleep(0.45)

        if need_model:
            model_res = await cdp.eval_js(
                f"""(() => {{
                    const want = {json.dumps(target_model)};
                    const items = Array.from(document.querySelectorAll('[role="menuitemradio"]'));
                    const hit = items.find(e => e.offsetParent !== null && (e.innerText || '').toLowerCase().includes(want));
                    if (!hit) return 'missing';
                    if (hit.getAttribute('aria-checked') === 'true') return 'already';
                    hit.click();
                    return 'clicked';
                }})()"""
            )
            if model_res == "clicked":
                result["model_switched"] = True
                await asyncio.sleep(0.45)
                if need_thinking:
                    # Re-open menu if selecting model closed it
                    menu_open = await cdp.eval_js(
                        """(() => Array.from(document.querySelectorAll('[role="menuitem"]')).some(e => e.offsetParent !== null && /thinking level|思考级别|思考程度|思考等级/i.test(e.innerText || '')))()"""
                    )
                    if not menu_open:
                        await _open_menu()
                        await asyncio.sleep(0.45)

        if need_thinking:
            level_words = [target_thinking]
            if target_thinking == "low":
                level_words.append("低")
            elif target_thinking == "medium":
                level_words.append("中")
            elif target_thinking == "high":
                level_words.append("高")

            tl_state = await cdp.eval_js(
                f"""(() => {{
                    const words = {json.dumps(level_words)};
                    const items = Array.from(document.querySelectorAll('[role="menuitem"]'));
                    const tl = items.find(e => e.offsetParent !== null && /thinking level|思考级别|思考程度|思考等级/i.test(e.innerText || ''));
                    if (!tl) return 'missing';
                    const txt = (tl.innerText || '').toLowerCase();
                    if (words.some(w => txt.includes(w))) return 'already';
                    tl.click();
                    return 'opened';
                }})()"""
            )
            if tl_state == "opened":
                await asyncio.sleep(0.4)
                sub_res = await cdp.eval_js(
                    f"""(() => {{
                        const words = {json.dumps(level_words)};
                        const items = Array.from(document.querySelectorAll('[role="menuitemradio"]'));
                        const hit = items.find(e => {{
                            if (e.offsetParent === null) return false;
                            const t = (e.innerText || '').toLowerCase();
                            return /fast|efficient|balanced|thorough|低|中|高|\\blow\\b|\\bmedium\\b|\\bhigh\\b/i.test(t) && words.some(w => t.includes(w));
                        }});
                        if (!hit) return 'missing';
                        if (hit.getAttribute('aria-checked') === 'true') return 'already';
                        hit.click();
                        return 'clicked';
                    }})()"""
                )
                if sub_res == "clicked":
                    result["thinking_switched"] = True
                    await asyncio.sleep(0.25)

        await _close_menu(times=2)
        return result
    except Exception as exc:
        result["error"] = str(exc)
        try:
            await _close_menu(times=2)
        except Exception:
            pass
        return result


def _resolve_thinking_stall_timeout(effective_timeout: float) -> float:
    """Return max seconds to wait in Thinking/empty state before clicking Stop and retrying.

    Controlled by ``MANGA_TRANSLATOR_CDP_THINKING_TIMEOUT`` (set to ``0`` to disable).
    Defaults to 60s, disabled automatically when ``effective_timeout <= 60`` unless
    explicitly overridden via env var.
    """
    raw = os.environ.get("MANGA_TRANSLATOR_CDP_THINKING_TIMEOUT", "").strip()
    if raw:
        try:
            val = float(raw)
        except ValueError:
            val = _DEFAULT_THINKING_STALL_TIMEOUT_SEC
        return max(0.0, min(val, float(effective_timeout))) if val > 0 else 0.0
    if float(effective_timeout) <= _DEFAULT_THINKING_STALL_TIMEOUT_SEC:
        return 0.0
    return _DEFAULT_THINKING_STALL_TIMEOUT_SEC


def _resolve_cooldown_range(cooldown_range: Optional[tuple[float, float]] = None) -> tuple[float, float]:
    """Resolve effective batch cooldown range (seconds) from argument or env override."""
    if cooldown_range is not None:
        lo = max(0.0, float(cooldown_range[0]))
        hi = max(0.0, float(cooldown_range[1]))
        return (min(lo, hi), max(lo, hi))
    raw = os.environ.get("MANGA_TRANSLATOR_CDP_COOLDOWN", "").strip()
    if not raw:
        return _BATCH_COOLDOWN_RANGE
    if raw == "0":
        return (0.0, 0.0)
    try:
        if "-" in raw:
            parts = raw.split("-", 1)
            lo = max(0.0, float(parts[0].strip()))
            hi = max(0.0, float(parts[1].strip()))
            return (min(lo, hi), max(lo, hi))
        val = max(0.0, float(raw))
        return (val, val)
    except ValueError:
        return _BATCH_COOLDOWN_RANGE


def resolve_cdp_endpoint(
    cdp_port: int = 9333,
    cdp_url: Optional[str] = None,
    *,
    allow_remote: bool = False,
) -> str:
    """Return normalized HTTP CDP endpoint base URL (without trailing slash)."""
    raw = str(cdp_url or "").strip()
    if raw:
        parsed = urllib.parse.urlparse(raw)
        host = (parsed.hostname or "").strip().lower()
        env_allow = os.environ.get("MANGA_TRANSLATOR_ALLOW_REMOTE_CDP", "").strip().lower() in _TRUTHY_ENV_VALUES
        if host not in _LOCAL_CDP_HOSTS and not (allow_remote or env_allow):
            raise WebCdpError(
                f"Remote CDP endpoint '{raw}' is forbidden by default. "
                "Set MANGA_TRANSLATOR_ALLOW_REMOTE_CDP=1 or pass allow_remote=True to override.",
                exit_code=12,
                error="cdp_remote_forbidden",
                details={"endpoint": raw, "host": host},
            )
        return raw.rstrip("/")
    return f"http://127.0.0.1:{int(cdp_port)}"


def _fetch_cdp_json(url: str, timeout_sec: float = 5.0, method: str = "GET") -> Any:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(url, method=method)
    with opener.open(request, timeout=timeout_sec) as response:
        body = response.read().decode("utf-8", errors="replace")
    return json.loads(body)


def list_cdp_tabs(
    cdp_port: int = 9333,
    cdp_url: Optional[str] = None,
    timeout_sec: float = 5.0,
) -> list[dict[str, Any]]:
    """Query ``/json/list`` from the local CDP endpoint, bypassing proxies."""
    endpoint = resolve_cdp_endpoint(cdp_port=cdp_port, cdp_url=cdp_url)
    payload = _fetch_cdp_json(f"{endpoint}/json/list", timeout_sec=timeout_sec)
    if not isinstance(payload, list):
        return []
    return [t for t in payload if isinstance(t, dict) and t.get("type") == "page"]


def check_cdp_health(
    cdp_port: int = 9333,
    cdp_url: Optional[str] = None,
    site: str = "auto",
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """Check whether a Chromium CDP endpoint is reachable and return detected sites."""
    norm_site = str(site or "auto").strip().lower()
    ws_installed = importlib.util.find_spec("websockets") is not None
    try:
        endpoint = resolve_cdp_endpoint(cdp_port=cdp_port, cdp_url=cdp_url)
    except WebCdpError as exc:
        return {
            "ok": False,
            "url": str(cdp_url or f"http://127.0.0.1:{int(cdp_port)}"),
            "cdp_port": int(cdp_port),
            "site": norm_site,
            "error": exc.error,
            "exit_code": exc.exit_code,
            "detail": str(exc),
            "total_tabs": 0,
            "detected_sites": [],
            "matched_tabs": [],
            "websockets_installed": ws_installed,
        }
    version_url = f"{endpoint}/json/version"
    try:
        info = _fetch_cdp_json(version_url, timeout_sec=timeout_sec)
    except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError) as exc:
        return {
            "ok": False,
            "url": endpoint,
            "cdp_port": int(cdp_port),
            "site": norm_site,
            "error": "cdp_unreachable",
            "detail": str(exc),
            "total_tabs": 0,
            "detected_sites": [],
            "matched_tabs": [],
            "websockets_installed": ws_installed,
        }

    tabs: list[dict[str, Any]] = []
    detected_sites: list[str] = []
    matched_tabs: list[dict[str, str]] = []
    try:
        tabs = list_cdp_tabs(cdp_port=cdp_port, cdp_url=cdp_url, timeout_sec=timeout_sec)
        for tab in tabs:
            tab_url = str(tab.get("url") or "")
            detected = detect_site_from_url(tab_url)
            if detected and detected not in detected_sites:
                detected_sites.append(detected)
            if detected and (norm_site == "auto" or detected == norm_site):
                matched_tabs.append(
                    {
                        "site": detected,
                        "title": str(tab.get("title") or ""),
                        "url": tab_url,
                    }
                )
    except Exception:
        pass

    return {
        "ok": isinstance(info, dict),
        "url": endpoint,
        "cdp_port": int(cdp_port),
        "site": norm_site,
        "browser": info.get("Browser") if isinstance(info, dict) else None,
        "webSocketDebuggerUrl": info.get("webSocketDebuggerUrl") if isinstance(info, dict) else None,
        "total_tabs": len(tabs),
        "detected_sites": detected_sites,
        "matched_tabs": matched_tabs,
        "websockets_installed": ws_installed,
    }


def _close_cdp_tab(endpoint: str, tab_id: str, timeout_sec: float = 5.0) -> bool:
    """Best-effort close of a CDP tab via ``/json/close/<id>``."""
    tid = str(tab_id or "").strip()
    if not tid:
        return False
    try:
        encoded = urllib.parse.quote(tid, safe="")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        request = urllib.request.Request(f"{endpoint.rstrip('/')}/json/close/{encoded}", method="GET")
        with opener.open(request, timeout=timeout_sec) as response:
            response.read()
        return True
    except Exception:
        return False


class CdpRoute:
    """Pin the first selected site for this job, even if its first send fails."""

    def __init__(self) -> None:
        self.site: Optional[str] = None

    def select(self, endpoint: str, requested: str) -> tuple[str, dict[str, Any], bool]:
        result = _select_or_open_tab(endpoint, cdp_site=self.site or requested)
        self.site = result[0]
        return result


def _login_tab(site: str, tab: dict[str, Any]) -> bool:
    url = str(tab.get("url") or "").lower()
    return any(marker.lower() in url for marker in SITE_PROFILES[site].get("login_markers", ()))


def _select_or_open_tab(
    endpoint: str,
    cdp_site: str = "auto",
    timeout_sec: float = 5.0,
) -> tuple[str, dict[str, Any], bool]:
    req_site = str(cdp_site or "auto").strip().lower()
    if req_site != "auto" and req_site not in SITE_PROFILES:
        raise WebCdpError(
            f"Unsupported cdp_site '{cdp_site}'. Expected auto or one of: {', '.join(sorted(SITE_PROFILES))}.",
            exit_code=13,
            error="invalid_cdp_site",
        )

    tabs = list_cdp_tabs(cdp_url=endpoint, timeout_sec=timeout_sec)
    ready = []
    login_sites = []
    for tab in tabs:
        site = detect_site_from_url(str(tab.get("url") or ""))
        if not site or not tab.get("webSocketDebuggerUrl") or req_site not in ("auto", site):
            continue
        if _login_tab(site, tab):
            login_sites.append(site)
        else:
            ready.append(tab)
    if not ready and login_sites:
        site = login_sites[0]
        raise WebCdpError(
            f"Login required for '{site}'. Sign in inside the debug browser.",
            exit_code=12, error="cdp_login_required", details={"site": site},
        )
    if ready:
        priorities = {key: rank for rank, key in enumerate(_AUTO_SITE_PRIORITY)}
        selected = min(ready, key=lambda tab: priorities.get(detect_site_from_url(tab["url"]), len(priorities)))
        return detect_site_from_url(selected["url"]), selected, False

    target_site = "gemini" if req_site == "auto" else req_site
    default_url = SITE_PROFILES[target_site]["default_url"]
    created = _open_background_tab(endpoint, default_url, timeout_sec)
    return target_site, created, True


def _open_background_tab(endpoint: str, url: str, timeout: float) -> dict[str, Any]:
    """Create an inactive target. Never fall back to the foreground HTTP new-tab endpoint."""
    version = _fetch_cdp_json(f"{endpoint}/json/version", timeout_sec=timeout)
    browser_ws = version.get("webSocketDebuggerUrl") if isinstance(version, dict) else None
    if not browser_ws:
        raise WebCdpError("Browser CDP socket unavailable. Open the site manually.", exit_code=12, error="cdp_tab_open_failed")

    async def create() -> str:
        import websockets

        async with websockets.connect(browser_ws, open_timeout=timeout, close_timeout=timeout) as ws:
            result = await _CdpSession(ws).send(
                "Target.createTarget", {"url": url, "background": True}, timeout=timeout
            )
            return str(result.get("targetId") or "")

    target = asyncio.run(create())
    if target:
        deadline = time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                for tab in list_cdp_tabs(cdp_url=endpoint, timeout_sec=timeout):
                    if tab.get("id") == target and tab.get("webSocketDebuggerUrl"):
                        return tab
                time.sleep(0.1)
        except Exception:
            _close_cdp_tab(endpoint, target)
            raise
        _close_cdp_tab(endpoint, target)
    raise WebCdpError("Background tab unavailable. Open the site manually.", exit_code=12, error="cdp_tab_open_failed")


class _CdpSession:
    """Minimal raw CDP JSON-RPC client over ``websockets``."""

    def __init__(self, ws: Any) -> None:
        self._ws = ws
        self._next_id = 1

    async def send(self, method: str, params: Optional[dict[str, Any]] = None, timeout: float = 30.0) -> dict[str, Any]:
        msg_id = self._next_id
        self._next_id += 1
        payload: dict[str, Any] = {"id": msg_id, "method": method}
        if params:
            payload["params"] = params
        await self._ws.send(json.dumps(payload))
        deadline = time.monotonic() + timeout
        while True:
            remaining = max(0.1, deadline - time.monotonic())
            raw = await asyncio.wait_for(self._ws.recv(), timeout=remaining)
            data = json.loads(raw)
            if data.get("id") == msg_id:
                if "error" in data:
                    raise WebCdpError(
                        f"CDP {method} failed: {data['error']}",
                        exit_code=12,
                        error="cdp_protocol_error",
                        details={"method": method, "cdp_error": data["error"]},
                    )
                return data.get("result") or {}

    async def eval_js(self, expr: str, *, await_promise: bool = False, timeout: float = 15.0) -> Any:
        res = await self.send(
            "Runtime.evaluate",
            {
                "expression": expr,
                "returnByValue": True,
                "awaitPromise": await_promise,
            },
            timeout=timeout,
        )
        if "exceptionDetails" in res:
            return None
        return (res.get("result") or {}).get("value")


async def _run_cdp_interaction(
    ws_url: str,
    task_text: str,
    *,
    site_key: str,
    profile: dict[str, Any],
    timeout_sec: int,
    continue_chat: bool,
    delete_old_chat_url: Optional[str],
    attach_files: Optional[list[str]],
) -> dict[str, Any]:
    try:
        import websockets  # type: ignore
    except ImportError as exc:
        raise WebCdpError(
            "websockets is required for --via cdp. Install with: pip install websockets",
            exit_code=12,
            error="cdp_missing_dependency",
            details={"error": str(exc)},
        ) from exc

    input_sels = list(profile.get("input_selectors") or ())
    send_sels = list(profile.get("send_selectors") or ())
    stop_sels = list(profile.get("stop_selectors") or ())
    resp_sels = list(profile.get("response_selectors") or ())
    file_sels = list(profile.get("file_input_selectors") or ('input[type="file"]',))
    preview_sels = list(profile.get("attachment_preview_selectors") or ())
    login_markers = list(profile.get("login_markers") or ())

    effective_timeout = max(1.0, float(timeout_sec))
    delete_old_chat_ok: Optional[bool] = None
    attachment_verified: Optional[bool] = None
    prompt_truncated = False
    prompt_expected_len: Optional[int] = None
    prompt_inserted_len: Optional[int] = None
    expect_end_marker = "<<<TRANSLATIONS_END>>>" in task_text

    ws_error_types: tuple[type[BaseException], ...] = (OSError, ConnectionError)
    ws_exc_mod = getattr(websockets, "exceptions", None)
    base_ws_exc = getattr(ws_exc_mod, "WebSocketException", None) if ws_exc_mod is not None else None
    if isinstance(base_ws_exc, type) and issubclass(base_ws_exc, BaseException):
        ws_error_types = (*ws_error_types, base_ws_exc)

    try:
        async with websockets.connect(ws_url, max_size=32 * 1024 * 1024, ping_interval=20, ping_timeout=20) as ws:
            cdp = _CdpSession(ws)
            await cdp.send("Page.enable")
            # Input is dispatched to this target, without activating the browser window.
            try:
                await cdp.send("Emulation.setFocusEmulationEnabled", {"enabled": True})
            except WebCdpError as exc:
                if exc.error != "cdp_protocol_error":
                    raise

            if not continue_chat:
                if delete_old_chat_url and site_key == "gemini":
                    delete_old_chat_ok = False
                    try:
                        chat_id = str(delete_old_chat_url).rstrip("/").split("/")[-1].split("?")[0]
                        if chat_id and len(chat_id) >= 8:
                            del_js = f"""
                            (() => {{
                                const links = Array.from(document.querySelectorAll('a[href*={json.dumps(chat_id)}]'));
                                if (!links.length) return false;
                                const row = links[0].closest('div, li, conversation-item') || links[0].parentElement;
                                if (!row) return false;
                                const menuBtn = row.querySelector('button[aria-label*="More"], button[aria-label*="更多"], button[data-test-id*="actions"]');
                                if (menuBtn) {{ menuBtn.click(); return true; }}
                                return false;
                            }})()
                            """
                            opened = await cdp.eval_js(del_js)
                            if opened:
                                await asyncio.sleep(0.35)
                                click_del = """
                                (() => {
                                    const items = Array.from(document.querySelectorAll('[role="menuitem"], button'));
                                    const del = items.find(el => /delete|删除/i.test((el.innerText || el.getAttribute('aria-label') || '').trim()));
                                    if (!del) return false;
                                    del.click();
                                    return true;
                                })()
                                """
                                if await cdp.eval_js(click_del):
                                    await asyncio.sleep(0.35)
                                    confirm_del = """
                                    (() => {
                                        const btns = Array.from(document.querySelectorAll('button'));
                                        const ok = btns.find(el => /^delete$|^删除$/i.test((el.innerText || '').trim()));
                                        if (!ok) return false;
                                        ok.click();
                                        return true;
                                    })()
                                    """
                                    delete_old_chat_ok = bool(await cdp.eval_js(confirm_del))
                                    await asyncio.sleep(0.4)
                    except Exception:
                        delete_old_chat_ok = False

                await cdp.send("Page.navigate", {"url": profile["default_url"]})
                await asyncio.sleep(1.2)

            ready_deadline = time.monotonic() + min(45.0, float(timeout_sec))
            input_ready = False
            while time.monotonic() < ready_deadline:
                cur_url = str(await cdp.eval_js("window.location.href") or "")
                if any(m.lower() in cur_url.lower() for m in login_markers):
                    raise WebCdpError(
                        f"Login required for '{site_key}' ({cur_url}). Please sign in inside the debug browser.",
                        exit_code=12,
                        error="cdp_login_required",
                        details={"site": site_key, "url": cur_url},
                    )
                blocked = _detect_rate_limit_or_captcha("", cur_url)
                if blocked is not None:
                    err_code, code = blocked
                    raise WebCdpError(
                        f"Detected {err_code} on '{site_key}' ({cur_url}).",
                        exit_code=code,
                        error=err_code,
                        details={"site": site_key, "url": cur_url},
                    )
                probe_js = f"""
                (() => {{
                    const sels = {json.dumps(input_sels)};
                    for (const s of sels) {{
                        const el = document.querySelector(s);
                        if (el && el.offsetParent !== null) return s;
                    }}
                    return null;
                }})()
                """
                if await cdp.eval_js(probe_js):
                    input_ready = True
                    break
                await asyncio.sleep(0.5)

            if not input_ready:
                cur_url = str(await cdp.eval_js("window.location.href") or "")
                raise WebCdpError(
                    f"Timed out waiting for prompt input box on '{site_key}' ({cur_url}).",
                    exit_code=12,
                    error="cdp_input_not_ready",
                    details={"site": site_key, "url": cur_url},
                )

            if attach_files:
                valid_files = [str(Path(f).resolve()) for f in attach_files if Path(f).is_file()]
                if valid_files:
                    before_preview_count = 0
                    count_preview_js = ""
                    if preview_sels:
                        count_preview_js = f"""
                        (() => {{
                            const sels = {json.dumps(preview_sels)};
                            let total = 0;
                            for (const s of sels) {{
                                total += document.querySelectorAll(s).length;
                            }}
                            return total;
                        }})()
                        """
                        try:
                            before_preview_count = int(await cdp.eval_js(count_preview_js) or 0)
                        except Exception:
                            before_preview_count = 0
                    uploaded_any = False
                    try:
                        await cdp.send("DOM.enable")
                        doc = await cdp.send("DOM.getDocument", {"depth": -1})
                        root_id = (doc.get("root") or {}).get("nodeId")
                        if root_id:
                            for fsel in file_sels:
                                qres = await cdp.send("DOM.querySelector", {"nodeId": root_id, "selector": fsel})
                                nid = qres.get("nodeId") or 0
                                if nid:
                                    await cdp.send("DOM.setFileInputFiles", {"nodeId": nid, "files": valid_files})
                                    uploaded_any = True
                                    await asyncio.sleep(1.0)
                                    break
                    except Exception:
                        pass
                    if preview_sels:
                        if uploaded_any:
                            attachment_verified = False
                            verify_deadline = time.monotonic() + 10.0
                            while time.monotonic() < verify_deadline:
                                try:
                                    cur_previews = int(await cdp.eval_js(count_preview_js) or 0)
                                except Exception:
                                    cur_previews = 0
                                if cur_previews > before_preview_count:
                                    attachment_verified = True
                                    break
                                await asyncio.sleep(0.5)
                        else:
                            attachment_verified = False

            model_switch_info: dict[str, Any] = {}
            if site_key == "gemini":
                target_model, target_thinking = _resolve_gemini_model_target()
                if target_model or target_thinking:
                    model_switch_info = await _ensure_gemini_model_and_thinking(
                        cdp,
                        target_model=target_model,
                        target_thinking=target_thinking,
                        check_thinking=not continue_chat,
                    )

            snap_js = f"""
            (() => {{
                const sels = {json.dumps(resp_sels)};
                for (const s of sels) {{
                    const nodes = Array.from(document.querySelectorAll(s));
                    if (nodes.length > 0) {{
                        const last = nodes[nodes.length - 1];
                        return {{ count: nodes.length, lastText: (last.innerText || '').trim(), sel: s }};
                    }}
                }}
                return {{ count: 0, lastText: '', sel: null }};
            }})()
            """
            before_snap = await cdp.eval_js(snap_js) or {"count": 0, "lastText": ""}
            before_count = int(before_snap.get("count") or 0)
            before_text = str(before_snap.get("lastText") or "")

            focus_js = f"""
            (() => {{
                const sels = {json.dumps(input_sels)};
                for (const s of sels) {{
                    const el = document.querySelector(s);
                    if (el && el.offsetParent !== null) {{
                        el.focus();
                        if (el.tagName === 'TEXTAREA' || el.tagName === 'INPUT') {{
                            el.value = '';
                            el.dispatchEvent(new Event('input', {{ bubbles: true }}));
                        }} else {{
                            const range = document.createRange();
                            range.selectNodeContents(el);
                            const sel = window.getSelection();
                            sel.removeAllRanges();
                            sel.addRange(range);
                        }}
                        return true;
                    }}
                }}
                return false;
            }})()
            """
            if not await cdp.eval_js(focus_js):
                raise WebCdpError(
                    f"Failed to focus input box on '{site_key}'.",
                    exit_code=12,
                    error="cdp_focus_failed",
                )
            await cdp.send("Input.insertText", {"text": task_text}, timeout=30.0)
            await asyncio.sleep(random.uniform(*_SEND_PRE_DELAY_RANGE))

            if len(task_text) > 20:
                read_len_js = f"""
                (() => {{
                    const sels = {json.dumps(input_sels)};
                    for (const s of sels) {{
                        const el = document.querySelector(s);
                        if (el && el.offsetParent !== null) {{
                            const v = (el.tagName === 'TEXTAREA' || el.tagName === 'INPUT')
                                ? (el.value || '')
                                : (el.innerText || el.textContent || '');
                            return v.length;
                        }}
                    }}
                    return -1;
                }})()
                """
                actual_len = await cdp.eval_js(read_len_js)
                if isinstance(actual_len, (int, float)) and 0 <= actual_len < len(task_text) * 0.9:
                    prompt_truncated = True
                    prompt_expected_len = len(task_text)
                    prompt_inserted_len = int(actual_len)

            send_rect_js = f"""
            (() => {{
                const sels = {json.dumps(send_sels)};
                for (const s of sels) {{
                    const btn = document.querySelector(s);
                    if (btn && !btn.disabled && btn.getAttribute('aria-disabled') !== 'true' && btn.offsetParent !== null) {{
                        const r = btn.getBoundingClientRect();
                        if (r && r.width > 0 && r.height > 0) {{
                            return {{ x: r.left + r.width / 2, y: r.top + r.height / 2, width: r.width, height: r.height }};
                        }}
                    }}
                }}
                return null;
            }})()
            """
            clicked_send = False
            btn_rect = await cdp.eval_js(send_rect_js)
            if isinstance(btn_rect, dict):
                try:
                    width = float(btn_rect.get("width") or 0.0)
                    height = float(btn_rect.get("height") or 0.0)
                    if width > 0.0 and height > 0.0:
                        jitter_x = min(2.0, width * 0.15)
                        jitter_y = min(2.0, height * 0.15)
                        click_x = float(btn_rect["x"]) + random.uniform(-jitter_x, jitter_x)
                        click_y = float(btn_rect["y"]) + random.uniform(-jitter_y, jitter_y)
                        await cdp.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": click_x, "y": click_y})
                        await cdp.send(
                            "Input.dispatchMouseEvent",
                            {"type": "mousePressed", "x": click_x, "y": click_y, "button": "left", "buttons": 1, "clickCount": 1},
                        )
                        await cdp.send(
                            "Input.dispatchMouseEvent",
                            {"type": "mouseReleased", "x": click_x, "y": click_y, "button": "left", "buttons": 0, "clickCount": 1},
                        )
                        clicked_send = True
                except Exception:
                    clicked_send = False
            if clicked_send:
                submit_threshold = max(10, len(task_text) // 2)
                verify_submit_js = f"""
                (() => {{
                    const submitStopSels = {json.dumps(stop_sels)};
                    for (const s of submitStopSels) {{
                        const el = document.querySelector(s);
                        if (el && el.offsetParent !== null) return true;
                    }}
                    const submitRespSels = {json.dumps(resp_sels)};
                    for (const s of submitRespSels) {{
                        const nodes = document.querySelectorAll(s);
                        if (nodes.length > {before_count}) return true;
                    }}
                    const submitInputSels = {json.dumps(input_sels)};
                    for (const s of submitInputSels) {{
                        const el = document.querySelector(s);
                        if (el && el.offsetParent !== null) {{
                            const txt = (el.tagName === 'TEXTAREA' || el.tagName === 'INPUT')
                                ? (el.value || '')
                                : (el.innerText || el.textContent || '');
                            if (txt.trim().length < {submit_threshold}) return true;
                            return false;
                        }}
                    }}
                    return false;
                }})()
                """
                submit_accepted = False
                for _ in range(2):
                    await asyncio.sleep(0.6)
                    if bool(await cdp.eval_js(verify_submit_js)):
                        submit_accepted = True
                        break
                if not submit_accepted:
                    await cdp.send(
                        "Input.dispatchKeyEvent",
                        {"type": "keyDown", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13},
                    )
                    await cdp.send(
                        "Input.dispatchKeyEvent",
                        {"type": "keyUp", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13},
                    )
            else:
                await cdp.send("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13})
                await cdp.send("Input.dispatchKeyEvent", {"type": "keyUp", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13})

            poll_start_ts = time.monotonic()
            gen_deadline = poll_start_ts + effective_timeout
            thinking_stall_timeout = _resolve_thinking_stall_timeout(effective_timeout)
            last_seen_text = ""
            stable_ticks = 0
            saw_new = False
            saw_generating = False
            placeholder_since_ts: Optional[float] = None
            last_placeholder_text = ""
            final_text = ""

            poll_js = f"""
            (() => {{
                const stopSels = {json.dumps(stop_sels)};
                let generating = false;
                for (const s of stopSels) {{
                    const el = document.querySelector(s);
                    if (el && el.offsetParent !== null) {{ generating = true; break; }}
                }}
                const respSels = {json.dumps(resp_sels)};
                let count = 0;
                let text = '';
                for (const s of respSels) {{
                    const nodes = Array.from(document.querySelectorAll(s));
                    if (nodes.length > 0) {{
                        count = nodes.length;
                        text = (nodes[nodes.length - 1].innerText || '').trim();
                        break;
                    }}
                }}
                return {{ generating, count, text, url: window.location.href }};
            }})()
            """

            await asyncio.sleep(1.0)
            current_url = ""
            while time.monotonic() < gen_deadline:
                state = await cdp.eval_js(poll_js) or {}
                generating = bool(state.get("generating"))
                if generating:
                    saw_generating = True
                cur_count = int(state.get("count") or 0)
                cur_text = str(state.get("text") or "").strip()
                current_url = str(state.get("url") or current_url)

                has_new = (cur_count > before_count) or (bool(cur_text) and cur_text != before_text)
                blocked = _detect_rate_limit_or_captcha(cur_text if has_new else "", current_url)
                if blocked is not None:
                    err_code, code = blocked
                    raise WebCdpError(
                        f"Detected {err_code} on '{site_key}' ({current_url}).",
                        exit_code=code,
                        error=err_code,
                        details={"site": site_key, "url": current_url},
                    )
                is_placeholder = cur_text.lower() in _THINKING_PLACEHOLDERS

                if has_new and cur_text and not is_placeholder:
                    saw_new = True
                    has_start = "<<<TRANSLATIONS_START>>>" in cur_text
                    has_end = "<<<TRANSLATIONS_END>>>" in cur_text
                    if generating:
                        last_seen_text = cur_text
                        stable_ticks = 0
                    elif cur_text.count("```") % 2 == 1:
                        last_seen_text = cur_text
                        stable_ticks = 0
                    elif expect_end_marker and not has_end:
                        last_seen_text = cur_text
                        stable_ticks = 0
                    elif cur_text == last_seen_text:
                        stable_ticks += 1
                        if expect_end_marker and has_start and has_end:
                            required_stable = 2
                        else:
                            required_stable = 3 if saw_generating else 5
                        if stable_ticks >= required_stable:
                            final_text = cur_text
                            break
                    else:
                        last_seen_text = cur_text
                        stable_ticks = 0
                else:
                    stable_ticks = 0
                    if not saw_new and cur_text and is_placeholder:
                        if placeholder_since_ts is None or cur_text != last_placeholder_text:
                            placeholder_since_ts = time.monotonic()
                            last_placeholder_text = cur_text
                    else:
                        placeholder_since_ts = None
                        last_placeholder_text = ""

                now_ts = time.monotonic()
                stalled_generating = saw_generating and (now_ts - poll_start_ts) >= thinking_stall_timeout
                stalled_placeholder = (
                    placeholder_since_ts is not None
                    and (now_ts - placeholder_since_ts) >= thinking_stall_timeout
                )
                if (
                    not saw_new
                    and thinking_stall_timeout > 0.0
                    and (stalled_generating or stalled_placeholder)
                ):
                    stalled_sec = (
                        (now_ts - poll_start_ts)
                        if stalled_generating
                        else (now_ts - float(placeholder_since_ts or poll_start_ts))
                    )
                    stop_click_js = f"""
                    (() => {{
                        const stopSels = {json.dumps(stop_sels)};
                        for (const s of stopSels) {{
                            const btn = document.querySelector(s);
                            if (btn && btn.offsetParent !== null) {{
                                btn.click();
                                return true;
                            }}
                        }}
                        return false;
                    }})()
                    """
                    stop_clicked = False
                    try:
                        stop_clicked = bool(await cdp.eval_js(stop_click_js))
                    except Exception:
                        stop_clicked = False
                    raise WebCdpError(
                        f"CDP thinking stalled for {stalled_sec:.1f}s on '{site_key}' "
                        "(no non-placeholder response); clicked Stop to retry in a fresh chat.",
                        exit_code=5,
                        error="cdp_thinking_stall",
                        details={
                            "site": site_key,
                            "url": current_url,
                            "stalled_sec": round(stalled_sec, 1),
                            "stop_clicked": stop_clicked,
                            "saw_generating": saw_generating,
                            "retry_fresh_chat": True,
                        },
                    )

                await asyncio.sleep(_POLL_INTERVAL_SEC)

            if not final_text:
                if not saw_new:
                    raise WebCdpError(
                        f"CDP received no new response after {effective_timeout}s on '{site_key}'.",
                        exit_code=5,
                        error="cdp_no_response",
                        details={"site": site_key, "url": current_url},
                    )
                if last_seen_text and last_seen_text.lower() not in _THINKING_PLACEHOLDERS:
                    if (expect_end_marker and "<<<TRANSLATIONS_END>>>" not in last_seen_text) or (
                        last_seen_text.count("```") % 2 == 1
                    ):
                        raise WebCdpError(
                            f"CDP response incomplete after {effective_timeout:g}s on '{site_key}' (missing end marker or unclosed fence).",
                            exit_code=5,
                            error="cdp_incomplete",
                            details={"site": site_key, "url": current_url, "partial_len": len(last_seen_text)},
                        )
                    final_text = last_seen_text
                else:
                    raise WebCdpError(
                        f"CDP response timed out after {effective_timeout}s on '{site_key}'.",
                        exit_code=5,
                        error="cdp_timeout",
                        details={"site": site_key, "url": current_url},
                    )

            result: dict[str, Any] = {
                "summary": final_text,
                "chat_url": current_url,
                "delete_old_chat_ok": delete_old_chat_ok,
                "ui_mode": "cdp_direct",
                "cdp_site": site_key,
                "attachment_verified": attachment_verified,
            }
            if (
                model_switch_info.get("model_switched")
                or model_switch_info.get("thinking_switched")
                or model_switch_info.get("error")
            ):
                result["model_switch"] = model_switch_info
            if prompt_truncated:
                result["prompt_truncated"] = True
                if prompt_expected_len is not None:
                    result["prompt_expected_len"] = prompt_expected_len
                if prompt_inserted_len is not None:
                    result["prompt_inserted_len"] = prompt_inserted_len
            return result
    except WebCdpError:
        raise
    except (asyncio.TimeoutError, TimeoutError) as exc:
        raise WebCdpError(
            f"CDP interaction timed out after {effective_timeout}s on '{site_key}': {exc}",
            exit_code=5,
            error="cdp_timeout",
            details={"site": site_key, "error": str(exc)},
        ) from exc
    except ws_error_types as exc:
        raise WebCdpError(
            f"CDP connection error on '{site_key}': {exc}",
            exit_code=12,
            error="cdp_connection_error",
            details={"site": site_key, "error": str(exc)},
        ) from exc


def invoke_web_cdp(
    task_text: str,
    *,
    cdp_port: int = 9333,
    cdp_url: Optional[str] = None,
    cdp_site: str = "auto",
    attach_files: Optional[list[str]] = None,
    timeout_sec: int = 240,
    continue_chat: bool = False,
    delete_old_chat_url: Optional[str] = None,
    repo_root: Optional[Path] = None,
    cooldown_range: Optional[tuple[float, float]] = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Submit ``task_text`` directly to a logged-in web AI tab via raw CDP (``websockets``)."""
    global _LAST_CDP_FINISH_TS
    route = kwargs.get("route") or CdpRoute()
    endpoint = resolve_cdp_endpoint(cdp_port=cdp_port, cdp_url=cdp_url)
    if _LAST_CDP_FINISH_TS > 0.0:
        cd_lo, cd_hi = _resolve_cooldown_range(cooldown_range)
        if cd_hi > 0.0:
            target_wait = random.uniform(cd_lo, cd_hi) if cd_hi > cd_lo else cd_lo
            remaining_wait = target_wait - (time.monotonic() - _LAST_CDP_FINISH_TS)
            if remaining_wait > 0.0:
                time.sleep(remaining_wait)
    t0 = time.monotonic()
    site_key = ""
    tab_id = ""
    created_new = False
    try:
        site_key, tab, created_new = route.select(endpoint, cdp_site)
        tab_id = str(tab.get("id") or "")
        profile = load_cdp_site_profile(site_key, repo_root=repo_root)
        ws_url = str(tab.get("webSocketDebuggerUrl") or "")
        if not ws_url:
            raise WebCdpError(
                f"CDP tab for '{site_key}' has no webSocketDebuggerUrl.",
                exit_code=12,
                error="cdp_missing_ws_url",
            )

        loop = asyncio.new_event_loop()
        try:
            res = loop.run_until_complete(
                _run_cdp_interaction(
                    ws_url,
                    task_text,
                    site_key=site_key,
                    profile=profile,
                    timeout_sec=int(timeout_sec),
                    continue_chat=bool(continue_chat),
                    delete_old_chat_url=delete_old_chat_url,
                    attach_files=attach_files,
                )
            )
        except WebCdpError as stall_exc:
            if stall_exc.error != "cdp_thinking_stall":
                raise
            # Auto-recover once in a fresh chat so all callers (MTU, Koharu bridge, direct CLI) benefit.
            res = loop.run_until_complete(
                _run_cdp_interaction(
                    ws_url,
                    task_text,
                    site_key=site_key,
                    profile=profile,
                    timeout_sec=int(timeout_sec),
                    continue_chat=False,
                    delete_old_chat_url=delete_old_chat_url,
                    attach_files=attach_files,
                )
            )
            res["retried_after_thinking_stall"] = True
        finally:
            loop.close()
    except WebCdpError:
        if created_new and tab_id:
            _close_cdp_tab(endpoint, tab_id)
        raise
    except (asyncio.TimeoutError, TimeoutError) as exc:
        if created_new and tab_id:
            _close_cdp_tab(endpoint, tab_id)
        raise WebCdpError(
            f"CDP invocation timed out on '{site_key}': {exc}",
            exit_code=5,
            error="cdp_timeout",
            details={"site": site_key, "error": str(exc)},
        ) from exc
    except Exception as exc:
        ws_exc_mod = sys.modules.get("websockets.exceptions")
        base_ws_exc = getattr(ws_exc_mod, "WebSocketException", None) if ws_exc_mod is not None else None
        is_ws_exc = isinstance(base_ws_exc, type) and issubclass(base_ws_exc, BaseException) and isinstance(exc, base_ws_exc)
        if created_new and tab_id:
            _close_cdp_tab(endpoint, tab_id)
        if isinstance(exc, (OSError, ConnectionError, urllib.error.URLError)) or is_ws_exc:
            raise WebCdpError(
                f"CDP connection error on '{site_key}': {exc}",
                exit_code=12,
                error="cdp_connection_error",
                details={"site": site_key, "error": str(exc)},
            ) from exc
        raise
    finally:
        _LAST_CDP_FINISH_TS = time.monotonic()

    res["elapsed_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
    return res


async def _run_cdp_image_interaction(
    ws_url: str,
    guide_image_path: Path,
    prompt_text: str,
    out_path: Path,
    *,
    site_key: str,
    profile: dict[str, Any],
    timeout_sec: int,
    continue_chat: bool,
) -> dict[str, Any]:
    """Upload a guide image via CDP, submit prompt, wait for generated <img>, and save PNG bytes."""
    try:
        import websockets  # type: ignore
    except ImportError as exc:
        raise WebCdpError(
            "Python package 'websockets' is required for --via cdp. Install it with: pip install websockets",
            exit_code=12,
            error="missing_websockets",
        ) from exc

    effective_timeout = max(20, int(timeout_sec))
    deadline = time.monotonic() + effective_timeout
    ws_error_types: tuple[type[BaseException], ...] = (OSError, ConnectionError)
    ws_exc_mod = sys.modules.get("websockets.exceptions")
    if ws_exc_mod is not None:
        base_ws_exc = getattr(ws_exc_mod, "WebSocketException", None)
        if isinstance(base_ws_exc, type) and issubclass(base_ws_exc, BaseException):
            ws_error_types = (*ws_error_types, base_ws_exc)

    input_sels = list(profile.get("input_selectors") or ["div[contenteditable='true']", "textarea"])
    send_sels = list(profile.get("send_selectors") or ["button[type='submit']", "button.send-button"])
    stop_sels = list(profile.get("stop_selectors") or ["button[aria-label*='Stop']"])
    resp_sels = list(profile.get("response_selectors") or ["model-response", ".model-response-text", "main"])
    file_sels = list(profile.get("file_input_selectors") or ["input[type='file']"])
    if "input[type='file']" not in file_sels:
        file_sels.append("input[type='file']")
    new_chat_url = str(profile.get("new_chat_url") or "")
    if site_key == "gemini":
        new_chat_url = "https://gemini.google.com/image"

    try:
        async with websockets.connect(ws_url, max_size=64 * 1024 * 1024) as ws:
            cdp = _CdpSession(ws)
            await cdp.send("Page.enable")
            await cdp.send("Runtime.enable")
            await cdp.send("DOM.enable")

            cur_url = str(await cdp.eval_js("location.href") or "")
            if (
                not continue_chat
                and new_chat_url
                and cur_url
                and cur_url.split("?", 1)[0].rstrip("/") != new_chat_url.split("?", 1)[0].rstrip("/")
            ):
                try:
                    await cdp.send("Page.navigate", {"url": new_chat_url}, timeout=30.0)
                    await asyncio.sleep(1.5)
                except Exception:
                    pass

            # Wait up to 30s for input box to mount (essential for freshly created tabs)
            input_ready_js = f"""
            (() => {{
                const sels = {json.dumps(input_sels)};
                for (const s of sels) {{
                    const el = document.querySelector(s);
                    if (el) {{
                        const r = el.getBoundingClientRect();
                        if (r.width > 10 && r.height > 10) return true;
                    }}
                }}
                return false;
            }})()
            """
            ready_deadline = time.monotonic() + min(30.0, float(effective_timeout))
            input_mounted = False
            while time.monotonic() < ready_deadline:
                try:
                    if bool(await cdp.eval_js(input_ready_js)):
                        input_mounted = True
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.5)
            if not input_mounted:
                cur_url = str(await cdp.eval_js("location.href") or cur_url)
                if _is_login_url(cur_url):
                    raise WebCdpError(
                        f"Login required on '{site_key}' ({cur_url}). Please sign in first.",
                        exit_code=12,
                        error="cdp_login_required",
                    )
                raise WebCdpError(
                    f"Input box did not become ready on '{site_key}' ({cur_url}).",
                    exit_code=12,
                    error="cdp_input_not_ready",
                )

            # Upload guide image: try DOM.setFileInputFiles first, then ClipboardEvent('paste') fallback
            doc = await cdp.send("DOM.getDocument", {"depth": -1})
            root_id = int((doc.get("root") or {}).get("nodeId") or 0)
            uploaded = False
            if root_id:
                for fsel in file_sels:
                    qres = await cdp.send("DOM.querySelector", {"nodeId": root_id, "selector": fsel})
                    nid = int(qres.get("nodeId") or 0)
                    if nid:
                        await cdp.send(
                            "DOM.setFileInputFiles",
                            {"nodeId": nid, "files": [str(guide_image_path.resolve())]},
                        )
                        uploaded = True
                        await asyncio.sleep(1.5)
                        break

            if not uploaded:
                guide_b64 = base64.b64encode(guide_image_path.read_bytes()).decode("ascii")
                guide_name = guide_image_path.name
                mime = {
                    ".png": "image/png",
                    ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg",
                    ".webp": "image/webp",
                }.get(guide_image_path.suffix.lower(), "image/png")
                paste_js = f"""
                (() => {{
                    const sels = {json.dumps(input_sels)};
                    let target = null;
                    for (const s of sels) {{
                        const el = document.querySelector(s);
                        if (el) {{
                            const r = el.getBoundingClientRect();
                            if (r.width > 10 && r.height > 10) {{
                                target = el;
                                break;
                            }}
                        }}
                    }}
                    if (!target) return {{ ok: false, reason: 'no_input_target' }};
                    target.focus();
                    const b64 = {json.dumps(guide_b64)};
                    const bin = atob(b64);
                    const bytes = new Uint8Array(bin.length);
                    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
                    const file = new File([bytes], {json.dumps(guide_name)}, {{ type: {json.dumps(mime)} }});
                    const dt = new DataTransfer();
                    dt.items.add(file);
                    const pasteEvt = new ClipboardEvent('paste', {{
                        bubbles: true,
                        cancelable: true,
                        clipboardData: dt,
                    }});
                    target.dispatchEvent(pasteEvt);
                    return {{ ok: true, method: 'paste' }};
                }})()
                """
                paste_res = await cdp.eval_js(paste_js, timeout=30.0)
                if isinstance(paste_res, dict) and paste_res.get("ok"):
                    uploaded = True
                    # Wait for Gemini to process and show the attached image thumbnail
                    preview_sels = list(profile.get("attachment_preview_selectors") or [
                        "img[src^='blob:']",
                        "img[src^='data:image']",
                        "[data-test-id*='upload']",
                        ".file-preview",
                        "uploader-file-preview",
                    ])
                    wait_prev_js = f"""
                    (() => {{
                        const sels = {json.dumps(preview_sels)};
                        for (const s of sels) {{
                            const nodes = document.querySelectorAll(s);
                            if (nodes.length > 0) return nodes.length;
                        }}
                        return 0;
                    }})()
                    """
                    prev_deadline = time.monotonic() + 8.0
                    while time.monotonic() < prev_deadline:
                        try:
                            if int(await cdp.eval_js(wait_prev_js) or 0) > 0:
                                break
                        except Exception:
                            pass
                        await asyncio.sleep(0.4)
                    await asyncio.sleep(1.5)

            if not uploaded:
                raise WebCdpError(
                    f"Failed to locate file input or paste guide image on '{site_key}'.",
                    exit_code=12,
                    error="cdp_upload_failed",
                )

            # Snapshot ALL existing <img> srcs AFTER upload so user attachment preview is excluded
            before_imgs_js = """
            (() => {
                return Array.from(document.querySelectorAll('img'))
                    .map(img => img.currentSrc || img.src || '')
                    .filter(Boolean);
            })()
            """
            before_srcs = set(await cdp.eval_js(before_imgs_js) or [])

            # Focus input and insert prompt
            focus_js = f"""
            (() => {{
                const sels = {json.dumps(input_sels)};
                for (const s of sels) {{
                    const el = document.querySelector(s);
                    if (el) {{
                        const r = el.getBoundingClientRect();
                        if (r.width > 10 && r.height > 10) {{
                            el.focus();
                            return true;
                        }}
                    }}
                }}
                return false;
            }})()
            """
            if not await cdp.eval_js(focus_js):
                raise WebCdpError(
                    f"Failed to focus input box on '{site_key}'.",
                    exit_code=12,
                    error="cdp_focus_failed",
                )
            await cdp.send("Input.insertText", {"text": prompt_text}, timeout=30.0)
            await asyncio.sleep(0.8)

            click_send_js = f"""
            (() => {{
                const sels = {json.dumps(send_sels)};
                for (const s of sels) {{
                    const btn = document.querySelector(s);
                    if (btn && !btn.disabled && btn.getAttribute('aria-disabled') !== 'true') {{
                        const aria = (btn.getAttribute('aria-label') || '').toLowerCase();
                        if (aria.includes('deselect')) continue;
                        btn.click();
                        return true;
                    }}
                }}
                for (const btn of document.querySelectorAll('button')) {{
                    const aria = (btn.getAttribute('aria-label') || '');
                    if (/^send|submit|发送/i.test(aria) && !btn.disabled && btn.getAttribute('aria-disabled') !== 'true') {{
                        btn.click();
                        return true;
                    }}
                }}
                return false;
            }})()
            """
            clicked = bool(await cdp.eval_js(click_send_js))
            if not clicked:
                await cdp.send(
                    "Input.dispatchKeyEvent",
                    {"type": "keyDown", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13},
                )
                await cdp.send(
                    "Input.dispatchKeyEvent",
                    {"type": "keyUp", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13},
                )

            # Poll for a new generated image anywhere in document (compatible with React/StyleX Gemini Web)
            poll_img_js = f"""
            (() => {{
                const stopSels = {json.dumps(stop_sels)};
                const beforeSet = new Set({json.dumps(sorted(before_srcs))});
                let busy = false;
                for (const s of stopSels) {{
                    const el = document.querySelector(s);
                    if (el && el.offsetParent !== null) {{ busy = true; break; }}
                }}
                if (!busy) {{
                    for (const btn of document.querySelectorAll('button')) {{
                        const label = (btn.getAttribute('aria-label') || '') + ' ' + (btn.innerText || '');
                        if (/\\bstop\\b|停止/i.test(label) && btn.offsetParent !== null) {{
                            busy = true;
                            break;
                        }}
                    }}
                }}
                const roots = document.querySelectorAll({json.dumps(",".join(resp_sels))});
                const candidates = [];
                for (const root of roots) {{
                    for (const img of root.querySelectorAll('img')) {{
                        const src = img.currentSrc || img.src;
                        if (!src || beforeSet.has(src) || !img.complete ||
                            img.naturalWidth < 200 || img.naturalHeight < 200 ||
                            img.closest('user-query, [data-message-author-role="user"], form')) continue;
                        candidates.push(img);
                    }}
                }}
                const lastText = (document.body.innerText || '').trim().slice(-400);
                if (busy || !candidates.length) return {{ready:false, busy, lastText}};
                const img = candidates.sort((a,b) =>
                    b.naturalWidth*b.naturalHeight-a.naturalWidth*a.naturalHeight)[0];
                const src = img.currentSrc || img.src;
                const box = img.closest('generated-image, .generated-image-container, figure') || img.parentElement;
                const link = box?.querySelector('a[download][href]');
                const sources = [link?.href, img.dataset.originalSrc, img.dataset.fullSrc];
                if (img.srcset && !img.srcset.includes('data:')) {{
                    for (const item of img.srcset.split(',')) sources.push(item.trim().split(/\\s+/)[0]);
                }}
                sources.push(img.src, src);
                const urls = [...new Set(sources.filter(Boolean).map(x => new URL(x, document.baseURI).href))];
                return {{
                    ready: true, busy, src,
                    urls: urls.filter(x => !beforeSet.has(x)).slice(0, 10),
                    width: img.naturalWidth, height: img.naturalHeight,
                    lastText,
                }};
            }})()
            """

            data_url = ""
            img_src = ""
            saw_busy = False
            text_only_ticks = 0
            last_seen_txt = ""
            while time.monotonic() < deadline:
                state = await cdp.eval_js(poll_img_js, timeout=30.0) or {}
                if isinstance(state, dict) and state.get("ready"):
                    data_url = str(state.get("dataUrl") or "")
                    img_src = str(state.get("src") or "")
                    if data_url or img_src:
                        break
                busy_now = bool(state.get("busy")) if isinstance(state, dict) else False
                if busy_now:
                    saw_busy = True
                    text_only_ticks = 0
                last_txt = str(state.get("lastText") or "") if isinstance(state, dict) else ""
                if last_txt:
                    rl_err = _detect_rate_limit_or_captcha(last_txt, cur_url)
                    if rl_err:
                        raise WebCdpError(
                            f"CDP image generation blocked ({rl_err}) on '{site_key}'.",
                            exit_code=12,
                            error=rl_err,
                        )
                    if (
                        saw_busy
                        and not busy_now
                        and last_txt.strip().lower() not in _THINKING_PLACEHOLDERS
                    ):
                        if last_txt == last_seen_txt:
                            text_only_ticks += 1
                            if text_only_ticks >= 6:
                                raise WebCdpError(
                                    f"CDP model returned text without an image on '{site_key}': {last_txt[:200]}",
                                    exit_code=5,
                                    error="cdp_image_not_generated",
                                    details={"site": site_key, "text_excerpt": last_txt[:200]},
                                )
                        else:
                            last_seen_txt = last_txt
                            text_only_ticks = 0
                await asyncio.sleep(min(_POLL_INTERVAL_SEC, 0.5))

            if not (data_url or img_src):
                raise WebCdpError("No generated image before deadline.", exit_code=5, error="cdp_image_timeout")
            from .image_result import best_image
            raw_bytes, quality = await best_image(cdp, state, guide_image_path, deadline)

            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
            tmp_path.write_bytes(raw_bytes)
            tmp_path.replace(out_path)

            final_url = str(await cdp.eval_js("location.href") or cur_url)
            return {
                "ok": True,
                "site": site_key,
                "output_path": str(out_path),
                "bytes": len(raw_bytes),
                "image_quality": quality,
                "chat_url": final_url,
            }
    except WebCdpError:
        raise
    except (asyncio.TimeoutError, TimeoutError) as exc:
        raise WebCdpError(
            f"CDP image interaction timed out after {effective_timeout}s on '{site_key}': {exc}",
            exit_code=5,
            error="cdp_timeout",
            details={"site": site_key, "error": str(exc)},
        ) from exc
    except ws_error_types as exc:
        raise WebCdpError(
            f"CDP image connection error on '{site_key}': {exc}",
            exit_code=12,
            error="cdp_connection_error",
            details={"site": site_key, "error": str(exc)},
        ) from exc


def invoke_web_cdp_image(
    guide_image_path: str | Path,
    prompt_text: str,
    out_path: str | Path,
    *,
    cdp_port: int = 9333,
    cdp_url: Optional[str] = None,
    cdp_site: str = "gemini",
    timeout_sec: int = 300,
    continue_chat: bool = False,
    repo_root: Optional[Path] = None,
    cooldown_range: Optional[tuple[float, float]] = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Upload ``guide_image_path`` to a logged-in web AI tab via CDP and save the returned image."""
    global _LAST_CDP_FINISH_TS
    guide_p = Path(guide_image_path).expanduser().resolve()
    out_p = Path(out_path).expanduser().resolve()
    if not guide_p.is_file():
        raise FileNotFoundError(f"Guide image not found: {guide_p}")

    route = kwargs.get("route") or CdpRoute()
    endpoint = resolve_cdp_endpoint(cdp_port=cdp_port, cdp_url=cdp_url)
    if _LAST_CDP_FINISH_TS > 0.0:
        cd_lo, cd_hi = _resolve_cooldown_range(cooldown_range)
        if cd_hi > 0.0:
            target_wait = random.uniform(cd_lo, cd_hi) if cd_hi > cd_lo else cd_lo
            remaining_wait = target_wait - (time.monotonic() - _LAST_CDP_FINISH_TS)
            if remaining_wait > 0.0:
                time.sleep(remaining_wait)

    t0 = time.monotonic()
    site_key = ""
    tab_id = ""
    created_new = False
    try:
        site_key, tab, created_new = route.select(endpoint, cdp_site or "gemini")
        tab_id = str(tab.get("id") or "")
        profile = load_cdp_site_profile(site_key, repo_root=repo_root)
        ws_url = str(tab.get("webSocketDebuggerUrl") or "")
        if not ws_url:
            raise WebCdpError(
                f"CDP tab for '{site_key}' has no webSocketDebuggerUrl.",
                exit_code=12,
                error="cdp_missing_ws_url",
            )
        loop = asyncio.new_event_loop()
        try:
            res = loop.run_until_complete(
                _run_cdp_image_interaction(
                    ws_url,
                    guide_p,
                    prompt_text,
                    out_p,
                    site_key=site_key,
                    profile=profile,
                    timeout_sec=int(timeout_sec),
                    continue_chat=bool(continue_chat),
                )
            )
        finally:
            loop.close()
    except WebCdpError:
        if created_new and tab_id:
            _close_cdp_tab(endpoint, tab_id)
        raise
    finally:
        _LAST_CDP_FINISH_TS = time.monotonic()

    res["elapsed_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
    return res


__all__ = [
    "SITE_PROFILES",
    "WebCdpError",
    "_AUTO_SITE_PRIORITY",
    "_BATCH_COOLDOWN_RANGE",
    "_CAPTCHA_TEXT_MARKERS",
    "_CAPTCHA_URL_MARKERS",
    "_CdpSession",
    "_LAST_CDP_FINISH_TS",
    "_LOCAL_CDP_HOSTS",
    "_POLL_INTERVAL_SEC",
    "_RATE_LIMIT_TEXT_MARKERS",
    "_SEND_PRE_DELAY_RANGE",
    "_THINKING_PLACEHOLDERS",
    "_TRUTHY_ENV_VALUES",
    "_close_cdp_tab",
    "_detect_rate_limit_or_captcha",
    "_fetch_cdp_json",
    "_resolve_cooldown_range",
    "_run_cdp_interaction",
    "_select_or_open_tab",
    "check_cdp_health",
    "detect_site_from_url",
    "find_repo_root",
    "_run_cdp_image_interaction",
    "invoke_web_cdp",
    "invoke_web_cdp_image",
    "list_cdp_tabs",
    "load_cdp_site_profile",
    "resolve_cdp_endpoint",
]
