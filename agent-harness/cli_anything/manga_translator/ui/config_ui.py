"""Zero-dependency local web UI for editing ``config/config.json``."""

from __future__ import annotations

import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import yaml
from cli_anything.manga_translator.contracts.presets import EXPORT_PRESETS as EXPORT_PRESETS
from cli_anything.manga_translator.infra.config_store import (
    DEFAULT_CLI_CONFIG,
    get_cli_config_paths,
    load_cli_config,
    load_engine_config,
    reset_engine_config,
    save_cli_config,
    save_engine_config,
)
from cli_anything.manga_translator.infra.paths import find_repo_root

from .config_files import _AUX_FILE_SPECS as _AUX_FILE_SPECS
from .config_files import _FONT_SCAN_CACHE as _FONT_SCAN_CACHE
from .config_files import _empty_rules_doc as _empty_rules_doc
from .config_files import _normalize_rules_doc as _normalize_rules_doc
from .config_files import _read_font_family_name as _read_font_family_name
from .config_files import _safe_glossary_filename as _safe_glossary_filename
from .config_files import delete_ui_glossary as delete_ui_glossary
from .config_files import load_aux_files as load_aux_files
from .config_files import load_ui_glossaries as load_ui_glossaries
from .config_files import load_ui_rules as load_ui_rules
from .config_files import save_aux_file as save_aux_file
from .config_files import save_ui_glossary as save_ui_glossary
from .config_files import save_ui_rules as save_ui_rules
from .config_files import scan_local_fonts as scan_local_fonts
from .config_schema import CLI_CHOICES as CLI_CHOICES
from .config_schema import FIELD_META_ZH as FIELD_META_ZH
from .config_schema import QUICK_KEYS as QUICK_KEYS
from .config_schema import SECTION_LABELS as SECTION_LABELS
from .config_schema import _cli_param_rows as _cli_param_rows
from .config_schema import _get_cli_choices as _get_cli_choices
from .config_schema import _infer_cli_type as _infer_cli_type
from .config_schema import build_config_ui_schema as build_config_ui_schema
from .config_template import _HTML_TEMPLATE as _HTML_TEMPLATE


def apply_config_ui_payload(
    payload: dict[str, Any],
    repo_root: Optional[Path] = None,
) -> Path:
    """Validate and save a full ``config/config.json`` dict from the web UI."""
    if not isinstance(payload, dict):
        raise ValueError("配置必须是 JSON 对象")
    root = repo_root if repo_root is not None else find_repo_root()
    agent_cli_data = payload.get("agent_cli")
    engine_data = {k: v for k, v in payload.items() if k != "agent_cli"}
    saved_path = save_engine_config(engine_data, root)
    if isinstance(agent_cli_data, dict):
        merged_cli = dict(DEFAULT_CLI_CONFIG)
        merged_cli.update(agent_cli_data)
        saved_path = save_cli_config(merged_cli, root)
    return saved_path


def render_config_ui_html(embedded_schema: Optional[dict[str, Any]] = None) -> str:
    """Render a self-contained single-file HTML config editor (zero external CDN deps)."""
    embedded_json = json.dumps(embedded_schema, ensure_ascii=False).replace("</", "<\\/")
    return _HTML_TEMPLATE.replace("__EMBEDDED_SCHEMA__", embedded_json)


def export_config_ui_html(
    output_path: Path,
    repo_root: Optional[Path] = None,
) -> Path:
    """Export an offline standalone HTML editor preloaded with current config."""
    schema = build_config_ui_schema(repo_root)
    html = render_config_ui_html(embedded_schema=schema)
    out = output_path.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def _make_handler(repo_root: Path):
    class ConfigUiHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html: str, status: int = HTTPStatus.OK) -> None:
            raw = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _is_allowed_local_host(self) -> bool:
            host = str(self.headers.get("Host") or "").strip().lower()
            if not host:
                return True
            hostname = host.split(":", 1)[0]
            return hostname in {"127.0.0.1", "localhost"}

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if not self._is_allowed_local_host():
                self._send_json({"ok": False, "error": "禁止非本地 Host 访问 (DNS rebinding 防护)"}, status=HTTPStatus.FORBIDDEN)
                return
            if path in {"/", "/index.html"}:
                self._send_html(render_config_ui_html(embedded_schema=None))
                return
            if path == "/api/schema":
                self._send_json(build_config_ui_schema(repo_root))
                return
            if path == "/api/config":
                origin = self.headers.get("Origin")
                if origin and not self._is_allowed_local_origin(origin):
                    self._send_json({"ok": False, "error": "禁止跨站读取配置"}, status=HTTPStatus.FORBIDDEN)
                    return
                full = load_engine_config(repo_root)
                full["agent_cli"] = load_cli_config(repo_root)
                self._send_json({"ok": True, "config": full})
                return
            self._send_json({"ok": False, "error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def _is_allowed_local_origin(self, raw_url: Optional[str]) -> bool:
            if not raw_url:
                return True
            try:
                parsed = urlparse(raw_url)
            except Exception:
                return False
            return parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if not self._is_allowed_local_host():
                self._send_json({"ok": False, "error": "禁止非本地 Host 访问 (DNS rebinding 防护)"}, status=HTTPStatus.FORBIDDEN)
                return
            origin = self.headers.get("Origin")
            referer = self.headers.get("Referer")
            if (origin and not self._is_allowed_local_origin(origin)) or (
                not origin and referer and not self._is_allowed_local_origin(referer)
            ):
                self._send_json({"ok": False, "error": "禁止跨站请求 (Origin/Referer 不合法)"}, status=HTTPStatus.FORBIDDEN)
                return
            max_body_bytes = 4 * 1024 * 1024
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except Exception as exc:
                self._send_json({"ok": False, "error": f"无效 Content-Length: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return
            if length < 0:
                self._send_json({"ok": False, "error": "Content-Length 不能为负数"}, status=HTTPStatus.BAD_REQUEST)
                return
            if length > max_body_bytes:
                self._send_json(
                    {"ok": False, "error": f"请求体过大 (最大 {max_body_bytes} 字节)"},
                    status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                )
                return
            try:
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json({"ok": False, "error": f"无效 JSON: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/config":
                try:
                    saved = apply_config_ui_payload(body, repo_root)
                    self._send_json(
                        {
                            "ok": True,
                            "config_path": str(saved),
                            "schema": build_config_ui_schema(repo_root),
                        }
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/rules":
                try:
                    kind = str(body.get("kind") or "")
                    rules_data = body.get("data")
                    saved = save_ui_rules(kind, rules_data, repo_root)
                    self._send_json(
                        {
                            "ok": True,
                            "path": str(saved),
                            "schema": build_config_ui_schema(repo_root),
                        }
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/rules/import-yaml":
                try:
                    kind = str(body.get("kind") or "")
                    raw_yaml = str(body.get("yaml_text") or "")
                    parsed_yaml = yaml.safe_load(raw_yaml)
                    if not isinstance(parsed_yaml, dict):
                        raise ValueError("YAML 根节点必须是包含 common/horizontal/vertical 的映射对象")
                    saved = save_ui_rules(kind, parsed_yaml, repo_root)
                    self._send_json(
                        {
                            "ok": True,
                            "path": str(saved),
                            "schema": build_config_ui_schema(repo_root),
                        }
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/aux":
                try:
                    name = str(body.get("name") or "")
                    content = str(body.get("content") or "")
                    saved = save_aux_file(name, content, repo_root)
                    self._send_json(
                        {
                            "ok": True,
                            "path": str(saved),
                            "schema": build_config_ui_schema(repo_root),
                        }
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/glossary":
                try:
                    action = str(body.get("action") or "save")
                    name = str(body.get("name") or "")
                    if action == "delete":
                        delete_ui_glossary(name, repo_root)
                    else:
                        save_ui_glossary(name, str(body.get("content") or ""), repo_root)
                    self._send_json(
                        {
                            "ok": True,
                            "schema": build_config_ui_schema(repo_root),
                        }
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/reset":
                try:
                    reset_engine_config(repo_root)
                    _, example_path = get_cli_config_paths(repo_root)
                    example_raw: dict[str, Any] = {}
                    if example_path.is_file():
                        loaded = json.loads(example_path.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            example_raw = loaded
                    reset_cli = dict(DEFAULT_CLI_CONFIG)
                    if isinstance(example_raw.get("agent_cli"), dict):
                        reset_cli.update(example_raw["agent_cli"])
                    saved = save_cli_config(reset_cli, repo_root)
                    self._send_json(
                        {
                            "ok": True,
                            "config_path": str(saved),
                            "schema": build_config_ui_schema(repo_root),
                        }
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            self._send_json({"ok": False, "error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return ConfigUiHandler


def serve_config_ui(
    port: int = 8765,
    open_browser: bool = True,
    repo_root: Optional[Path] = None,
) -> None:
    """Start a local HTTP server hosting the visual config editor until Ctrl+C."""
    root = repo_root if repo_root is not None else find_repo_root()
    handler_cls = _make_handler(root)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", int(port)), handler_cls)
    except OSError as exc:
        print(f"端口 {port} 不可用（{exc}），自动切换到空闲端口...")
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}/"
    print(f"manga-translator-cli 可视化调参面板已启动：{url}")
    print(f"目标配置文件：{get_cli_config_paths(root)[0]}")
    print("按 Ctrl+C 停止服务。")
    if open_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止服务。")
    finally:
        server.server_close()
