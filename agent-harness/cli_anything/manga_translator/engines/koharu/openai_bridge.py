"""Local 127.0.0.1 OpenAI-compatible HTTP bridge for Koharu translate callbacks."""

from __future__ import annotations

import base64
import binascii
import hmac
import json
import re
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional

from cli_anything.manga_translator.infra.run_logger import append_run_log

DEFAULT_KOHARU_BRIDGE_PORT: int = 18787
DEFAULT_BRIDGE_MODEL_ID: str = "manga-translator-bridge"

_DATA_URI_RE = re.compile(
    r"^data:image/(?P<subtype>[a-zA-Z0-9.+-]+);base64,(?P<b64>.+)$",
    re.DOTALL,
)
_CODE_FENCE_RE = re.compile(
    r"```(?:json|JSON)?\s*(?P<body>.*?)\s*```",
    re.DOTALL,
)
_SUBTYPE_EXT: dict[str, str] = {
    "jpeg": "jpg",
    "jpg": "jpg",
    "png": "png",
    "webp": "webp",
    "gif": "gif",
    "bmp": "bmp",
    "avif": "avif",
}


def extract_json_object_text(raw_text: str) -> str:
    """Strip markdown fences / prose and extract the first valid JSON object string."""
    text = str(raw_text or "").strip()
    if not text:
        return ""

    candidates: list[str] = []
    for match in _CODE_FENCE_RE.finditer(text):
        body = match.group("body").strip()
        if body:
            candidates.append(body)
    candidates.append(text)

    decoder = json.JSONDecoder()
    for candidate in candidates:
        idx = 0
        length = len(candidate)
        while idx < length:
            brace_pos = candidate.find("{", idx)
            if brace_pos < 0:
                break
            try:
                obj, _end = decoder.raw_decode(candidate, brace_pos)
            except json.JSONDecodeError:
                idx = brace_pos + 1
                continue
            if isinstance(obj, dict):
                return json.dumps(obj, ensure_ascii=False)
            idx = brace_pos + 1

    return text


def _extract_content_parts(
    content: Any,
    *,
    extract_images_dir: Optional[Path],
    image_counter: list[int],
    attachments: list[str],
) -> str:
    """Parse OpenAI message content (str or multimodal list) into text + saved images."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)

    text_parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            if part:
                text_parts.append(part)
            continue
        if not isinstance(part, dict):
            continue
        ptype = str(part.get("type") or "").strip().lower()
        if ptype in {"text", "input_text"}:
            tval = part.get("text")
            if tval is not None:
                text_parts.append(str(tval))
        elif ptype in {"image_url", "input_image"}:
            if extract_images_dir is None:
                continue
            img_obj = part.get("image_url")
            url_str = (
                str(img_obj.get("url") or "")
                if isinstance(img_obj, dict)
                else str(img_obj or "")
            ).strip()
            match = _DATA_URI_RE.match(url_str)
            if not match:
                continue
            subtype = match.group("subtype").strip().lower()
            ext = _SUBTYPE_EXT.get(subtype, "png")
            b64_payload = re.sub(r"\s+", "", match.group("b64"))
            try:
                raw_bytes = base64.b64decode(b64_payload, validate=True)
            except (binascii.Error, ValueError):
                continue
            if not raw_bytes:
                continue
            extract_images_dir.mkdir(parents=True, exist_ok=True)
            image_counter[0] += 1
            out_file = extract_images_dir / f"bridge_img_{image_counter[0]:03d}.{ext}"
            out_file.write_bytes(raw_bytes)
            attachments.append(str(out_file))

    return "\n".join(p for p in text_parts if p)


def format_openai_messages_to_prompt(
    messages: list[dict[str, Any]],
    *,
    only_latest_user: bool = False,
    extract_images_dir: Optional[Path] = None,
) -> tuple[str, list[str]]:
    """Convert OpenAI chat ``messages`` into a prompt string and optional image attachments."""
    msg_list = [m for m in (messages or []) if isinstance(m, dict)]
    attachments: list[str] = []
    image_counter = [0]

    if only_latest_user:
        for msg in reversed(msg_list):
            if str(msg.get("role") or "").strip().lower() == "user":
                text = _extract_content_parts(
                    msg.get("content"),
                    extract_images_dir=extract_images_dir,
                    image_counter=image_counter,
                    attachments=attachments,
                )
                return text.strip(), attachments
        return "", attachments

    last_user_idx = -1
    for idx, msg in enumerate(msg_list):
        if str(msg.get("role") or "").strip().lower() == "user":
            last_user_idx = idx

    sections: list[str] = []
    for idx, msg in enumerate(msg_list):
        role = str(msg.get("role") or "user").strip().lower()
        text = _extract_content_parts(
            msg.get("content"),
            extract_images_dir=extract_images_dir,
            image_counter=image_counter,
            attachments=attachments,
        ).strip()
        if not text:
            continue
        if role == "system":
            sections.append(f"[SYSTEM]\n{text}")
        elif role == "assistant":
            sections.append(f"[HISTORY]\nassistant: {text}")
        elif role == "user":
            if last_user_idx >= 0 and idx < last_user_idx:
                sections.append(f"[HISTORY]\nuser: {text}")
            else:
                sections.append(f"[USER]\n{text}")
        else:
            sections.append(f"[HISTORY]\n{role}: {text}")

    return "\n\n".join(sections), attachments


def _normalize_reply_text(reply: Any) -> str:
    """Extract raw reply string from ``TranslateReply``, ``dict``, or ``str``."""
    if reply is None:
        return ""
    if isinstance(reply, str):
        return reply
    if hasattr(reply, "text"):
        return str(getattr(reply, "text") or "")
    if isinstance(reply, dict):
        for key in ("text", "content", "summary"):
            if key in reply and reply[key] is not None:
                return str(reply[key])
        return json.dumps(reply, ensure_ascii=False)
    return str(reply)


class KoharuOpenAiBridge:
    """Loopback-only OpenAI-compatible HTTP server forwarding completions to ``translate_fn``."""

    def __init__(
        self,
        translate_fn: Callable[[str, Optional[list[str]], bool], Any],
        *,
        port: int = DEFAULT_KOHARU_BRIDGE_PORT,
        model_id: str = DEFAULT_BRIDGE_MODEL_ID,
        supports_continue_chat: bool = False,
        multimodal: bool = False,
        log_path: Optional[Path] = None,
        agent_controller: Optional[Any] = None,
    ) -> None:
        self._translate_fn = translate_fn
        self.host: str = "127.0.0.1"
        self.port: int = int(port)
        self.model_id: str = str(model_id or DEFAULT_BRIDGE_MODEL_ID)
        self.supports_continue_chat: bool = bool(supports_continue_chat)
        self.multimodal: bool = bool(multimodal)
        self.log_path: Optional[Path] = Path(log_path) if log_path is not None else None
        self.agent_controller: Optional[Any] = agent_controller

        self._created_at: int = int(time.time())
        self._translate_lock = threading.Lock()
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

        self._has_started_chat: bool = False
        self._last_message_count: int = 0
        self._request_count: int = 0
        self._error_count: int = 0
        self._total_elapsed_ms: int = 0

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "requests": self._request_count,
            "errors": self._error_count,
            "total_elapsed_ms": self._total_elapsed_ms,
        }

    def start(self) -> "KoharuOpenAiBridge":
        if self._server is not None:
            return self

        bridge = self

        class _BridgeHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def _check_agent_token(self) -> bool:
                ctrl = bridge.agent_controller
                if ctrl is None:
                    return False
                expected = str(getattr(ctrl, "token", "") or "")
                provided = str(self.headers.get("X-Agent-Token") or "")
                if not expected or not hmac.compare_digest(provided, expected):
                    self._send_json(
                        403,
                        {"ok": False, "error": "forbidden", "message": "Invalid X-Agent-Token."},
                    )
                    return False
                return True

            def _read_json_body(self) -> Optional[dict[str, Any]]:
                try:
                    content_length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    content_length = 0
                raw_body = self.rfile.read(max(0, content_length)).decode("utf-8", errors="replace")
                try:
                    parsed = json.loads(raw_body) if raw_body.strip() else {}
                except json.JSONDecodeError as exc:
                    self._send_json(
                        400,
                        {"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request"}},
                    )
                    return None
                if not isinstance(parsed, dict):
                    self._send_json(
                        400,
                        {"error": {"message": "JSON body must be an object.", "type": "invalid_request"}},
                    )
                    return None
                return parsed

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/health":
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "bridge": "koharu-openai-bridge",
                            "port": bridge.port,
                            "requests": bridge._request_count,
                        },
                    )
                    return
                if path == "/v1/models":
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": bridge.model_id,
                                    "object": "model",
                                    "created": bridge._created_at,
                                    "owned_by": "manga-translator-cli",
                                    "context_length": 128000,
                                }
                            ],
                        },
                    )
                    return
                if bridge.agent_controller is not None and path == "/agent/status":
                    if not self._check_agent_token():
                        return
                    self._send_json(200, bridge.agent_controller.get_status())
                    return
                if bridge.agent_controller is not None and path == "/agent/pending":
                    if not self._check_agent_token():
                        return
                    self._send_json(200, bridge.agent_controller.get_pending())
                    return
                self._send_json(
                    404,
                    {"error": {"message": f"Not found: {path}", "type": "not_found"}},
                )

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if bridge.agent_controller is not None and path == "/agent/submit":
                    if not self._check_agent_token():
                        return
                    req_payload = self._read_json_body()
                    if req_payload is None:
                        return
                    res = bridge.agent_controller.submit(
                        task_id=req_payload.get("task_id"),
                        raw_text=str(req_payload.get("raw_text") or ""),
                        skip_missing=bool(req_payload.get("skip_missing", False)),
                    )
                    status_code = 200 if bool(res.get("ok")) else 400
                    self._send_json(status_code, res)
                    return
                if bridge.agent_controller is not None and path == "/agent/abort":
                    if not self._check_agent_token():
                        return
                    res = bridge.agent_controller.abort()
                    self._send_json(200, res)
                    return
                if path != "/v1/chat/completions":
                    self._send_json(
                        404,
                        {"error": {"message": f"Not found: {path}", "type": "not_found"}},
                    )
                    return

                req_payload = self._read_json_body()
                if req_payload is None:
                    return

                messages = req_payload.get("messages")
                if not isinstance(messages, list):
                    self._send_json(
                        400,
                        {"error": {"message": "'messages' must be a list.", "type": "invalid_request"}},
                    )
                    return

                req_model = str(req_payload.get("model") or bridge.model_id)
                stream_mode = bool(req_payload.get("stream", False))
                t0 = time.monotonic()

                try:
                    cleaned_text, continue_chat, attach_count = bridge._handle_completion(
                        messages=messages,
                        req_model=req_model,
                        stream_mode=stream_mode,
                    )
                except Exception as exc:
                    elapsed_ms = int((time.monotonic() - t0) * 1000)
                    bridge._error_count += 1
                    bridge._total_elapsed_ms += elapsed_ms
                    if bridge.log_path is not None:
                        append_run_log(
                            bridge.log_path,
                            {
                                "event": "koharu_bridge_response",
                                "ok": False,
                                "model": req_model,
                                "stream": stream_mode,
                                "elapsed_ms": elapsed_ms,
                                "error": str(exc),
                            },
                        )
                    # Signing in requires human intervention. A gateway retry cannot fix it.
                    login_required = getattr(exc, "error", None) == "cdp_login_required"
                    self._send_json(
                        400 if login_required else 502,
                        {"error": {"message": str(exc), "type": "cdp_login_required" if login_required else "bridge_error"}},
                    )
                    return

                elapsed_ms = int((time.monotonic() - t0) * 1000)
                bridge._total_elapsed_ms += elapsed_ms
                if bridge.log_path is not None:
                    append_run_log(
                        bridge.log_path,
                        {
                            "event": "koharu_bridge_response",
                            "ok": True,
                            "model": req_model,
                            "stream": stream_mode,
                            "continue_chat": continue_chat,
                            "attachments": attach_count,
                            "elapsed_ms": elapsed_ms,
                            "response_chars": len(cleaned_text),
                        },
                    )

                comp_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
                created_ts = int(time.time())

                if stream_mode:
                    chunks = [
                        {
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": req_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": "assistant", "content": ""},
                                    "finish_reason": None,
                                }
                            ],
                        },
                        {
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": req_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": cleaned_text},
                                    "finish_reason": None,
                                }
                            ],
                        },
                        {
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": req_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": "stop",
                                }
                            ],
                        },
                    ]
                    sse_lines = [
                        f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        for chunk in chunks
                    ]
                    sse_lines.append("data: [DONE]\n\n")
                    sse_bytes = "".join(sse_lines).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(len(sse_bytes)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(sse_bytes)
                    return

                prompt_tokens = max(1, sum(len(str(m.get("content") or "")) for m in messages) // 4)
                completion_tokens = max(1, len(cleaned_text) // 4)
                self._send_json(
                    200,
                    {
                        "id": comp_id,
                        "object": "chat.completion",
                        "created": created_ts,
                        "model": req_model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": cleaned_text,
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        },
                    },
                )

        self._server = ThreadingHTTPServer((self.host, self.port), _BridgeHandler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name=f"koharu-openai-bridge-{self.port}",
            daemon=True,
        )
        self._thread.start()
        return self

    def _handle_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        req_model: str,
        stream_mode: bool,
    ) -> tuple[str, bool, int]:
        with self._translate_lock:
            self._request_count += 1
            msg_count = len(messages)
            # Reuse chat only when supported, already started, and history strictly grew
            # (rewind/reset from Koharu remedies() shrinks or repeats message count).
            if (
                self.supports_continue_chat
                and self._has_started_chat
                and msg_count > self._last_message_count
            ):
                continue_chat = True
                only_latest_user = True
            else:
                continue_chat = False
                only_latest_user = False

            with tempfile.TemporaryDirectory(prefix="koharu_bridge_") as tmp_dir:
                extract_dir = Path(tmp_dir) if self.multimodal else None
                prompt_text, attachments = format_openai_messages_to_prompt(
                    messages,
                    only_latest_user=only_latest_user,
                    extract_images_dir=extract_dir,
                )
                if self.log_path is not None:
                    append_run_log(
                        self.log_path,
                        {
                            "event": "koharu_bridge_request",
                            "model": req_model,
                            "stream": stream_mode,
                            "message_count": msg_count,
                            "continue_chat": continue_chat,
                            "attachments": len(attachments),
                            "prompt_chars": len(prompt_text),
                        },
                    )
                if self.agent_controller is not None and hasattr(self.agent_controller, "set_active_messages"):
                    self.agent_controller.set_active_messages(messages)
                try:
                    reply = self._translate_fn(
                        prompt_text,
                        attachments if attachments else None,
                        continue_chat,
                    )
                finally:
                    if self.agent_controller is not None and hasattr(self.agent_controller, "set_active_messages"):
                        self.agent_controller.set_active_messages(None)

            raw_text = _normalize_reply_text(reply)
            cleaned_text = extract_json_object_text(raw_text)
            self._has_started_chat = True
            self._last_message_count = msg_count
            return cleaned_text, continue_chat, len(attachments)

    def stop(self) -> None:
        server = self._server
        thread = self._thread
        self._server = None
        self._thread = None
        if server is not None:
            try:
                server.shutdown()
            finally:
                server.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)

    def __enter__(self) -> "KoharuOpenAiBridge":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.stop()
        return False


__all__ = [
    "DEFAULT_BRIDGE_MODEL_ID",
    "DEFAULT_KOHARU_BRIDGE_PORT",
    "KoharuOpenAiBridge",
    "extract_json_object_text",
    "format_openai_messages_to_prompt",
]
