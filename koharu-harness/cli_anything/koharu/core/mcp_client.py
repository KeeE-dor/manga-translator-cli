"""Pure-stdlib Streamable HTTP MCP client for Koharu 0.127.x."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

from cli_anything.koharu import __version__

DEFAULT_MCP_URL = "http://127.0.0.1:7878/mcp"
MCP_PROTOCOL_VERSION = "2025-03-26"
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class KoharuMcpError(RuntimeError):
    """Structured error raised for Koharu MCP transport, protocol, or tool failures."""

    def __init__(
        self,
        message: str,
        *,
        error: str = "koharu_mcp_error",
        exit_code: int = 1,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.error = error
        self.exit_code = int(exit_code)
        self.details: dict[str, Any] = dict(details) if details else {}


def validate_mcp_url(mcp_url: str, *, allow_remote: bool = False) -> str:
    """Validate MCP endpoint URL and enforce loopback-only access by default."""
    if not isinstance(mcp_url, str) or not mcp_url.strip():
        raise KoharuMcpError(
            "MCP URL must be a non-empty string.",
            error="invalid_mcp_url",
            exit_code=2,
        )
    url = mcp_url.strip()
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise KoharuMcpError(
            f"Invalid MCP URL '{url}': expected http:// or https:// with a host.",
            error="invalid_mcp_url",
            exit_code=2,
            details={"mcp_url": url},
        )
    hostname = parsed.hostname.lower()
    env_allow = os.environ.get("KOHARU_ALLOW_REMOTE_MCP", "").strip() == "1"
    if hostname not in _LOOPBACK_HOSTS and not (allow_remote or env_allow):
        raise KoharuMcpError(
            f"Refusing non-loopback MCP endpoint '{url}'. "
            "Set KOHARU_ALLOW_REMOTE_MCP=1 or pass allow_remote=True to override.",
            error="remote_mcp_forbidden",
            exit_code=2,
            details={"mcp_url": url, "hostname": hostname},
        )
    return url


def _parse_sse_jsonrpc(body: str, expected_id: Optional[int] = None) -> dict[str, Any]:
    """Parse a Server-Sent Events stream and extract the JSON-RPC response message."""
    messages: list[dict[str, Any]] = []
    data_lines: list[str] = []

    def _flush() -> None:
        if not data_lines:
            return
        raw = "\n".join(data_lines).strip()
        data_lines.clear()
        if not raw or raw == "[DONE]":
            return
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise KoharuMcpError(
                f"Invalid JSON in SSE data event: {exc}",
                error="invalid_sse_json",
                details={"raw": raw[:512]},
            ) from exc
        if isinstance(parsed, dict):
            messages.append(parsed)

    for line in body.splitlines():
        if line == "":
            _flush()
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
    _flush()

    if not messages:
        raise KoharuMcpError(
            "Empty SSE response from Koharu MCP server.",
            error="empty_sse_response",
        )

    if expected_id is not None:
        for msg in reversed(messages):
            if msg.get("id") == expected_id:
                return msg
    for msg in reversed(messages):
        if "result" in msg or "error" in msg:
            return msg
    return messages[-1]


def _unpack_tool_result(tool_name: str, result: Any) -> Any:
    """Unpack MCP tools/call result into JSON payload, image payload, or plain text."""
    if not isinstance(result, dict):
        return result

    content = result.get("content")
    if result.get("isError"):
        err_texts: list[str] = []
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    err_texts.append(str(block.get("text", "")))
        err_msg = "\n".join(t for t in err_texts if t).strip() or f"MCP tool '{tool_name}' failed."
        raise KoharuMcpError(
            err_msg,
            error="tool_error",
            exit_code=1,
            details={"tool": tool_name, "content": content},
        )

    if isinstance(content, list):
        image_blocks = [
            blk for blk in content if isinstance(blk, dict) and blk.get("type") == "image"
        ]
        text_blocks = [
            str(blk.get("text", ""))
            for blk in content
            if isinstance(blk, dict) and blk.get("type") == "text"
        ]

        if image_blocks:
            first_img = image_blocks[0]
            payload: dict[str, Any] = {
                "type": "image",
                "data": first_img.get("data", ""),
                "mimeType": first_img.get("mimeType", "image/jpeg"),
            }
            if text_blocks:
                payload["text"] = "\n".join(text_blocks)
            return payload

        if text_blocks:
            combined = "\n".join(text_blocks).strip()
            if combined:
                try:
                    return json.loads(combined)
                except json.JSONDecodeError:
                    return combined
            return {}

        if "structuredContent" in result and result["structuredContent"] is not None:
            return result["structuredContent"]
        return {}

    if "structuredContent" in result and result["structuredContent"] is not None:
        return result["structuredContent"]
    return result


class KoharuMcpClient:
    """Minimal Streamable HTTP MCP client for Koharu 0.127.x."""

    def __init__(
        self,
        mcp_url: str = DEFAULT_MCP_URL,
        timeout_sec: float = 60.0,
        *,
        allow_remote: bool = False,
    ) -> None:
        self.mcp_url: str = validate_mcp_url(mcp_url, allow_remote=allow_remote)
        self.timeout_sec: float = float(timeout_sec)
        self.session_id: Optional[str] = None
        self.server_info: dict[str, Any] = {}
        self._initialized: bool = False
        self._req_id: int = 0
        # Explicitly disable all system/environment proxies for local loopback reliability.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _post_jsonrpc(
        self,
        payload: dict[str, Any],
        *,
        timeout_sec: Optional[float] = None,
        expect_response: bool = True,
    ) -> Optional[dict[str, Any]]:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id

        req = urllib.request.Request(
            self.mcp_url,
            data=body_bytes,
            headers=headers,
            method="POST",
        )
        effective_timeout = self.timeout_sec if timeout_sec is None else float(timeout_sec)
        try:
            with self._opener.open(req, timeout=effective_timeout) as resp:
                session_header = resp.headers.get("Mcp-Session-Id")
                if session_header:
                    self.session_id = session_header.strip()
                content_type = (resp.headers.get("Content-Type") or "").lower()
                raw_bytes = resp.read()
                status_code = getattr(resp, "status", 200)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:1024]
            except OSError:
                pass
            raise KoharuMcpError(
                f"Koharu MCP HTTP {exc.code} from {self.mcp_url}: {err_body or exc.reason}",
                error="http_error",
                exit_code=1,
                details={"status": exc.code, "mcp_url": self.mcp_url, "body": err_body},
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise KoharuMcpError(
                f"Failed to connect to Koharu MCP server at {self.mcp_url}: {exc}",
                error="connection_error",
                exit_code=1,
                details={"mcp_url": self.mcp_url, "reason": str(exc)},
            ) from exc

        text = raw_bytes.decode("utf-8", errors="replace").strip()
        if not expect_response and (status_code == 202 or not text):
            return None
        if not text:
            if not expect_response:
                return None
            raise KoharuMcpError(
                f"Empty response body from Koharu MCP server ({self.mcp_url}).",
                error="empty_response",
                details={"mcp_url": self.mcp_url, "status": status_code},
            )

        expected_id = payload.get("id") if isinstance(payload.get("id"), int) else None
        if "text/event-stream" in content_type or text.startswith("event:") or text.startswith("data:"):
            msg = _parse_sse_jsonrpc(text, expected_id=expected_id)
        else:
            try:
                msg = json.loads(text)
            except json.JSONDecodeError as exc:
                raise KoharuMcpError(
                    f"Invalid JSON response from Koharu MCP server: {exc}",
                    error="invalid_json",
                    details={"raw": text[:512]},
                ) from exc

        if not isinstance(msg, dict):
            raise KoharuMcpError(
                "Unexpected non-object JSON-RPC response from Koharu MCP server.",
                error="invalid_jsonrpc",
                details={"response": msg},
            )

        if "error" in msg and msg["error"] is not None:
            rpc_err = msg["error"]
            if isinstance(rpc_err, dict):
                err_msg = str(rpc_err.get("message") or "JSON-RPC error")
                err_code = rpc_err.get("code")
                err_data = rpc_err.get("data")
            else:
                err_msg = str(rpc_err)
                err_code = None
                err_data = None
            raise KoharuMcpError(
                f"Koharu MCP JSON-RPC error ({err_code}): {err_msg}",
                error="jsonrpc_error",
                exit_code=1,
                details={"code": err_code, "message": err_msg, "data": err_data},
            )

        return msg

    def initialize(self, *, force: bool = False) -> dict[str, Any]:
        """Perform Streamable HTTP MCP handshake: initialize -> notifications/initialized."""
        if self._initialized and not force:
            return self.server_info

        req_id = self._next_id()
        init_resp = self._post_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {
                        "name": "cli-anything-koharu",
                        "version": __version__,
                    },
                },
            },
            expect_response=True,
        )
        result = (init_resp or {}).get("result")
        self.server_info = result if isinstance(result, dict) else {}

        self._post_jsonrpc(
            {
                "jsonrpc": "2.0",
                "method": "notifications/initialized",
                "params": {},
            },
            expect_response=False,
        )
        self._initialized = True
        return self.server_info

    def list_tools(self) -> list[dict[str, Any]]:
        """List available MCP tools exposed by Koharu."""
        self.initialize()
        resp = self._post_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": self._next_id(),
                "method": "tools/list",
                "params": {},
            },
            expect_response=True,
        )
        result = (resp or {}).get("result")
        if isinstance(result, dict) and isinstance(result.get("tools"), list):
            return result["tools"]
        return []

    def call_tool(
        self,
        name: str,
        arguments: Optional[dict[str, Any]] = None,
        *,
        timeout_sec: Optional[float] = None,
    ) -> Any:
        """Invoke a Koharu MCP tool and unpack its text JSON or image content."""
        self.initialize()
        args_payload = {} if arguments is None else dict(arguments)
        resp = self._post_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": self._next_id(),
                "method": "tools/call",
                "params": {
                    "name": name,
                    "arguments": args_payload,
                },
            },
            timeout_sec=timeout_sec,
            expect_response=True,
        )
        result = (resp or {}).get("result")
        return _unpack_tool_result(name, result)

    def health_check(self) -> dict[str, Any]:
        """Verify handshake and tool discovery against the Koharu MCP endpoint."""
        server_info = self.initialize()
        tools = self.list_tools()
        tool_names = [
            str(tool.get("name"))
            for tool in tools
            if isinstance(tool, dict) and tool.get("name")
        ]
        return {
            "ok": True,
            "mcp_url": self.mcp_url,
            "session_id": self.session_id,
            "server_info": server_info,
            "tool_count": len(tool_names),
            "tools": tool_names,
        }
