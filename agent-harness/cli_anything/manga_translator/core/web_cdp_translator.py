"""Multi-site direct browser CDP translator (`--via cdp`).

Connects directly to an already-running Chromium/Edge remote debugging endpoint
(default ``http://127.0.0.1:9333``) over raw Chrome DevTools Protocol (HTTP +
``websockets``), completely bypassing the GemLatch MCP gateway and public
tunnels. Supports pluggable site selector profiles (Gemini first, extensible to
DeepSeek, ChatGPT, Claude, AI Studio, and Qwen) and optional user overrides via
``config/cdp_selectors.json``.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.utils.manga_backend import find_repo_root


class WebCdpError(RuntimeError):
    """Structured error raised during CDP discovery or web-site automation."""

    def __init__(
        self,
        message: str,
        *,
        exit_code: int = 12,
        error: str = "cdp_error",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.exit_code = int(exit_code)
        self.error = error
        self.details = details or {}


SITE_PROFILES: dict[str, dict[str, Any]] = {
    "gemini": {
        "label": "Google Gemini",
        "url_patterns": ("gemini.google.com",),
        "default_url": "https://gemini.google.com/app",
        "login_markers": ("accounts.google.com", "ServiceLogin", "/signin"),
        "input_selectors": (
            'div.ql-editor[contenteditable="true"]',
            'rich-textarea [contenteditable="true"]',
            'div[role="textbox"][contenteditable="true"]',
            "rich-textarea textarea",
        ),
        "send_selectors": (
            'button[aria-label*="Send"]',
            'button[aria-label*="发送"]',
            'button[aria-label*="提交"]',
            'button[data-test-id="send-button"]',
            "button.send-button",
        ),
        "stop_selectors": (
            'button[aria-label*="Stop"]',
            'button[aria-label*="停止"]',
            'button[data-test-id="stop-button"]',
            "button.stop-button",
            'mat-icon[fonticon="stop"]',
        ),
        "response_selectors": (
            "model-response .markdown",
            "model-response message-content",
            "message-content",
            "model-response",
            '[data-test-id*="model-response"]',
            ".model-response-text",
        ),
        "file_input_selectors": (
            'input[type="file"][name="Filedata"]',
            'images-files-uploader input[type="file"]',
            'input[type="file"].hidden-file-input',
            'input[type="file"]',
        ),
        "attachment_preview_selectors": (
            "uploader-file-preview",
            '[data-test-id*="file-preview"]',
            ".file-preview-chip",
            "file-preview",
            "gem-media-attachment",
        ),
    },
    "chatgpt": {
        "label": "ChatGPT",
        "url_patterns": ("chatgpt.com", "chat.openai.com"),
        "default_url": "https://chatgpt.com/",
        "login_markers": ("auth.openai.com", "/auth/login"),
        "input_selectors": (
            "#prompt-textarea",
            'div[id="prompt-textarea"]',
            '[role="textbox"]',
            "textarea",
        ),
        "send_selectors": (
            'button[data-testid="send-button"]',
            'button[aria-label*="Send"]',
        ),
        "stop_selectors": (
            'button[data-testid="stop-button"]',
            'button[aria-label*="Stop"]',
        ),
        "response_selectors": (
            'div[data-message-author-role="assistant"] .markdown',
            'div[data-message-author-role="assistant"]',
            ".agent-turn",
        ),
        "file_input_selectors": ('input[type="file"]',),
        "attachment_preview_selectors": (),
    },
    "deepseek": {
        "label": "DeepSeek Chat",
        "url_patterns": ("chat.deepseek.com",),
        "default_url": "https://chat.deepseek.com/",
        "login_markers": ("/sign_in", "/login"),
        "input_selectors": (
            "#chat-input",
            "textarea",
            'div[contenteditable="true"]',
        ),
        "send_selectors": (
            'div[role="button"][aria-disabled="false"]',
            'button[type="submit"]',
        ),
        "stop_selectors": (
            'button[aria-label*="Stop"]',
            'button[aria-label*="停止"]',
        ),
        "response_selectors": (
            ".ds-markdown",
            '[class*="markdown"]',
        ),
        "file_input_selectors": ('input[type="file"]',),
        "attachment_preview_selectors": (),
    },
    "claude": {
        "label": "Claude",
        "url_patterns": ("claude.ai",),
        "default_url": "https://claude.ai/new",
        "login_markers": ("/login",),
        "input_selectors": (
            'div[contenteditable="true"].ProseMirror',
            'div[contenteditable="true"]',
        ),
        "send_selectors": (
            'button[aria-label*="Send"]',
            'button[aria-label*="发送"]',
        ),
        "stop_selectors": (
            'button[aria-label*="Stop"]',
            'button[aria-label*="停止"]',
        ),
        "response_selectors": (
            ".font-claude-message",
            'div[data-is-streaming="false"]',
        ),
        "file_input_selectors": ('input[type="file"]',),
        "attachment_preview_selectors": (),
    },
    "aistudio": {
        "label": "Google AI Studio",
        "url_patterns": ("aistudio.google.com",),
        "default_url": "https://aistudio.google.com/prompts/new_chat",
        "login_markers": ("accounts.google.com",),
        "input_selectors": (
            'textarea[aria-label*="prompt"]',
            "textarea",
        ),
        "send_selectors": (
            'button[aria-label*="Run"]',
            "button.run-button",
        ),
        "stop_selectors": (
            'button[aria-label*="Stop"]',
            'button[aria-label*="Cancel"]',
        ),
        "response_selectors": (
            "ms-chat-turn .model-prompt-container",
            ".turn-content",
        ),
        "file_input_selectors": ('input[type="file"]',),
        "attachment_preview_selectors": (),
    },
    "qwen": {
        "label": "Qwen Chat",
        "url_patterns": ("chat.qwen.ai", "qianwen.aliyun.com"),
        "default_url": "https://chat.qwen.ai/",
        "login_markers": ("/login",),
        "input_selectors": (
            "#chat-input",
            "textarea",
            'div[contenteditable="true"]',
        ),
        "send_selectors": (
            'button[type="submit"]',
            'button[aria-label*="Send"]',
        ),
        "stop_selectors": (
            'button[aria-label*="Stop"]',
            'button[aria-label*="停止"]',
        ),
        "response_selectors": (
            ".markdown-prose",
            ".qwen-chat-message-assistant",
        ),
        "file_input_selectors": ('input[type="file"]',),
        "attachment_preview_selectors": (),
    },
}

_THINKING_PLACEHOLDERS = frozenset({"thinking...", "thinking", "思考中...", "思考中", "…", "..."})


def resolve_cdp_endpoint(cdp_port: int = 9333, cdp_url: Optional[str] = None) -> str:
    """Return normalized HTTP CDP endpoint base URL (without trailing slash)."""
    raw = str(cdp_url or "").strip()
    if raw:
        return raw.rstrip("/")
    return f"http://127.0.0.1:{int(cdp_port)}"


def load_cdp_site_profile(site: str = "gemini", repo_root: Optional[Path] = None) -> dict[str, Any]:
    """Load site selector profile, merging optional ``config/cdp_selectors.json`` overrides."""
    key = str(site or "gemini").strip().lower()
    if key not in SITE_PROFILES:
        raise WebCdpError(
            f"Unsupported cdp_site '{site}'. Expected auto or one of: {', '.join(sorted(SITE_PROFILES))}.",
            exit_code=2,
            error="invalid_cdp_site",
        )
    profile = dict(SITE_PROFILES[key])
    try:
        root = Path(repo_root) if repo_root is not None else find_repo_root()
        override_path = root / "config" / "cdp_selectors.json"
        if override_path.is_file():
            raw = json.loads(override_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get(key), dict):
                for field, val in raw[key].items():
                    if isinstance(val, list):
                        profile[field] = tuple(str(x) for x in val if x)
                    else:
                        profile[field] = val
    except Exception:
        pass
    return profile


def _fetch_cdp_json(url: str, timeout_sec: float = 5.0, method: str = "GET") -> Any:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(url, method=method)
    with opener.open(request, timeout=timeout_sec) as response:
        body = response.read().decode("utf-8", errors="replace")
    return json.loads(body)


def detect_site_from_url(url: str) -> Optional[str]:
    """Identify a supported site profile key from a tab URL."""
    low = str(url or "").lower()
    for site_key, profile in SITE_PROFILES.items():
        if any(pat in low for pat in profile.get("url_patterns", ())):
            return site_key
    return None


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
    endpoint = resolve_cdp_endpoint(cdp_port=cdp_port, cdp_url=cdp_url)
    norm_site = str(site or "auto").strip().lower()
    ws_installed = importlib.util.find_spec("websockets") is not None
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


def _select_or_open_tab(
    endpoint: str,
    cdp_site: str = "auto",
    timeout_sec: float = 5.0,
) -> tuple[str, dict[str, Any]]:
    req_site = str(cdp_site or "auto").strip().lower()
    if req_site != "auto" and req_site not in SITE_PROFILES:
        raise WebCdpError(
            f"Unsupported cdp_site '{cdp_site}'. Expected auto or one of: {', '.join(sorted(SITE_PROFILES))}.",
            exit_code=2,
            error="invalid_cdp_site",
        )

    tabs = list_cdp_tabs(cdp_url=endpoint, timeout_sec=timeout_sec)
    for tab in tabs:
        detected = detect_site_from_url(str(tab.get("url") or ""))
        if detected and tab.get("webSocketDebuggerUrl") and (req_site == "auto" or detected == req_site):
            return detected, tab

    target_site = "gemini" if req_site == "auto" else req_site
    default_url = SITE_PROFILES[target_site]["default_url"]
    encoded = urllib.parse.quote(default_url, safe="")
    try:
        created = _fetch_cdp_json(f"{endpoint}/json/new?{encoded}", timeout_sec=timeout_sec, method="PUT")
    except Exception:
        created = _fetch_cdp_json(f"{endpoint}/json/new?{encoded}", timeout_sec=timeout_sec, method="GET")
    if not isinstance(created, dict) or not created.get("webSocketDebuggerUrl"):
        raise WebCdpError(
            f"Failed to open a new CDP tab for '{target_site}' at {endpoint}.",
            exit_code=12,
            error="cdp_tab_open_failed",
        )
    return target_site, created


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
    login_markers = list(profile.get("login_markers") or ())

    delete_old_chat_ok: Optional[bool] = None

    async with websockets.connect(ws_url, max_size=32 * 1024 * 1024, ping_interval=20, ping_timeout=20) as ws:
        cdp = _CdpSession(ws)
        await cdp.send("Page.enable")
        await cdp.send("Runtime.enable")
        await cdp.send("DOM.enable")
        await cdp.send("Page.bringToFront")

        if not continue_chat:
            # Best-effort delete old Gemini chat from sidebar before navigating away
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

        # Wait for input box to become ready (max 45s)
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

        # Optional multimodal image upload via DOM.setFileInputFiles
        if attach_files:
            valid_files = [str(Path(f).resolve()) for f in attach_files if Path(f).is_file()]
            if valid_files:
                try:
                    doc = await cdp.send("DOM.getDocument", {"depth": -1})
                    root_id = (doc.get("root") or {}).get("nodeId")
                    if root_id:
                        for fsel in file_sels:
                            qres = await cdp.send("DOM.querySelector", {"nodeId": root_id, "selector": fsel})
                            nid = qres.get("nodeId") or 0
                            if nid:
                                await cdp.send("DOM.setFileInputFiles", {"nodeId": nid, "files": valid_files})
                                await asyncio.sleep(1.0)
                                break
                except Exception:
                    pass

        # Snapshot existing assistant response count & last text before sending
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

        # Focus input box, clear any leftover draft, and insert prompt via CDP Input.insertText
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
        await asyncio.sleep(0.35)

        # Click send button, fallback to pressing Enter
        send_js = f"""
        (() => {{
            const sels = {json.dumps(send_sels)};
            for (const s of sels) {{
                const btn = document.querySelector(s);
                if (btn && !btn.disabled && btn.getAttribute('aria-disabled') !== 'true' && btn.offsetParent !== null) {{
                    btn.click();
                    return true;
                }}
            }}
            return false;
        }})()
        """
        clicked_send = bool(await cdp.eval_js(send_js))
        if not clicked_send:
            await cdp.send("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13})
            await cdp.send("Input.dispatchKeyEvent", {"type": "keyUp", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13})

        # Poll until generation finishes (stop button gone + text stable for 2 consecutive checks)
        gen_deadline = time.monotonic() + max(15.0, float(timeout_sec))
        last_seen_text = ""
        stable_ticks = 0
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
            cur_count = int(state.get("count") or 0)
            cur_text = str(state.get("text") or "").strip()
            current_url = str(state.get("url") or current_url)

            has_new = (cur_count > before_count) or (bool(cur_text) and cur_text != before_text)
            is_placeholder = cur_text.lower() in _THINKING_PLACEHOLDERS

            if has_new and cur_text and not is_placeholder and not generating:
                if cur_text == last_seen_text:
                    stable_ticks += 1
                    if stable_ticks >= 2:
                        final_text = cur_text
                        break
                else:
                    last_seen_text = cur_text
                    stable_ticks = 0
            else:
                if cur_text and not is_placeholder:
                    last_seen_text = cur_text
                stable_ticks = 0

            await asyncio.sleep(0.8)

        if not final_text:
            if last_seen_text and last_seen_text.lower() not in _THINKING_PLACEHOLDERS:
                final_text = last_seen_text
            else:
                raise WebCdpError(
                    f"CDP response timed out after {timeout_sec}s on '{site_key}'.",
                    exit_code=5,
                    error="cdp_timeout",
                    details={"site": site_key, "url": current_url},
                )

        return {
            "summary": final_text,
            "chat_url": current_url,
            "delete_old_chat_ok": delete_old_chat_ok,
            "ui_mode": "cdp_direct",
            "cdp_site": site_key,
        }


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
    **kwargs: Any,
) -> dict[str, Any]:
    """Submit ``task_text`` directly to a logged-in web AI tab via raw CDP (``websockets``)."""
    _ = kwargs
    endpoint = resolve_cdp_endpoint(cdp_port=cdp_port, cdp_url=cdp_url)
    t0 = time.monotonic()
    site_key, tab = _select_or_open_tab(endpoint, cdp_site=cdp_site)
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
    finally:
        loop.close()

    res["elapsed_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
    return res
