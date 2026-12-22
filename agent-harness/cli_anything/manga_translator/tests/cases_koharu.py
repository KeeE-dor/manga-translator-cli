from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

import pytest


def test_koharu_openai_bridge_sync_and_stream(tmp_path: Path) -> None:
    """Verify KoharuOpenAiBridge /health, /v1/models, sync JSON cleaning, multimodal base64, SSE stream, and continue_chat reset."""
    import base64
    import urllib.request

    from cli_anything.manga_translator.contracts.models import TranslateReply
    from cli_anything.manga_translator.engines.koharu.openai_bridge import (
        DEFAULT_BRIDGE_MODEL_ID,
        KoharuOpenAiBridge,
        extract_json_object_text,
    )

    # Unit check for extract_json_object_text
    assert extract_json_object_text('Here is your result:\n```json\n{"0": "你好"}\n```\nThanks!') == '{"0": "你好"}'
    assert extract_json_object_text("plain non-json text") == "plain non-json text"

    calls: list[dict[str, Any]] = []
    captured_image_bytes: list[bytes] = []

    def _fake_translate(prompt: str, attachments: Optional[list[str]], continue_chat: bool) -> TranslateReply:
        if attachments:
            for att_path in attachments:
                p = Path(att_path)
                assert p.is_file(), f"Attachment not found on disk: {att_path}"
                captured_image_bytes.append(p.read_bytes())
        calls.append(
            {
                "prompt": prompt,
                "attachments": list(attachments) if attachments else [],
                "continue_chat": continue_chat,
            }
        )
        idx = len(calls)
        return TranslateReply(
            text=f'Sure! Here is JSON:\n```json\n{{"turn": {idx}, "translation": "译文{idx}"}}\n```',
            provider="fake",
        )

    log_path = tmp_path / "koharu_bridge.jsonl"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    sample_png = b"\x89PNG\r\n\x1a\nfake-png-bytes"
    sample_b64 = base64.b64encode(sample_png).decode("ascii")

    with KoharuOpenAiBridge(
        translate_fn=_fake_translate,
        port=0,
        supports_continue_chat=True,
        multimodal=True,
        log_path=log_path,
    ) as bridge:
        assert bridge.port > 0
        assert bridge.base_url == f"http://127.0.0.1:{bridge.port}/v1"

        # 1. GET /health
        with opener.open(f"http://127.0.0.1:{bridge.port}/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["ok"] is True
            assert health["bridge"] == "koharu-openai-bridge"
            assert health["port"] == bridge.port

        # 2. GET /v1/models
        with opener.open(f"{bridge.base_url}/models", timeout=5) as resp:
            assert resp.status == 200
            models = json.loads(resp.read().decode("utf-8"))
            assert models["object"] == "list"
            assert models["data"][0]["id"] == DEFAULT_BRIDGE_MODEL_ID
            assert models["data"][0]["context_length"] == 128000

        # 3. POST /v1/chat/completions (stream=False, multimodal base64 + fenced JSON reply)
        req1_body = {
            "model": DEFAULT_BRIDGE_MODEL_ID,
            "stream": False,
            "messages": [
                {"role": "system", "content": "Translate manga to Chinese JSON."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Page 1: おはよう"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{sample_b64}"},
                        },
                    ],
                },
            ],
        }
        req1 = urllib.request.Request(
            f"{bridge.base_url}/chat/completions",
            data=json.dumps(req1_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req1, timeout=5) as resp:
            assert resp.status == 200
            data1 = json.loads(resp.read().decode("utf-8"))
            assert data1["object"] == "chat.completion"
            content1 = data1["choices"][0]["message"]["content"]
            assert json.loads(content1) == {"turn": 1, "translation": "译文1"}

        assert calls[0]["continue_chat"] is False
        assert "[SYSTEM]" in calls[0]["prompt"]
        assert "[USER]" in calls[0]["prompt"]
        assert len(captured_image_bytes) == 1
        assert captured_image_bytes[0] == sample_png

        # 4. POST /v1/chat/completions (stream=True, history grew -> continue_chat=True & only_latest_user)
        req2_body = {
            "model": DEFAULT_BRIDGE_MODEL_ID,
            "stream": True,
            "messages": [
                {"role": "system", "content": "Translate manga to Chinese JSON."},
                {"role": "user", "content": "Page 1: おはよう"},
                {"role": "assistant", "content": '{"turn": 1, "translation": "译文1"}'},
                {"role": "user", "content": "Page 2: ありがとう"},
            ],
        }
        req2 = urllib.request.Request(
            f"{bridge.base_url}/chat/completions",
            data=json.dumps(req2_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req2, timeout=5) as resp:
            assert resp.status == 200
            assert "text/event-stream" in (resp.headers.get("Content-Type") or "").lower()
            sse_raw = resp.read().decode("utf-8")

        assert "data: [DONE]" in sse_raw
        delta_parts: list[str] = []
        for line in sse_raw.splitlines():
            if line.startswith("data:") and line.strip() != "data: [DONE]":
                chunk = json.loads(line[5:].strip())
                delta = chunk["choices"][0].get("delta") or {}
                if delta.get("content"):
                    delta_parts.append(delta["content"])
        assert json.loads("".join(delta_parts)) == {"turn": 2, "translation": "译文2"}
        assert calls[1]["continue_chat"] is True
        assert calls[1]["prompt"] == "Page 2: ありがとう"

        # 5. History rewind / remedies() reset (message count shrinks -> continue_chat=False)
        req3_body = {
            "model": DEFAULT_BRIDGE_MODEL_ID,
            "stream": False,
            "messages": [
                {"role": "system", "content": "Translate manga to Chinese JSON."},
                {"role": "user", "content": "Retry Page 2: ありがとう"},
            ],
        }
        req3 = urllib.request.Request(
            f"{bridge.base_url}/chat/completions",
            data=json.dumps(req3_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req3, timeout=5) as resp:
            assert resp.status == 200
            data3 = json.loads(resp.read().decode("utf-8"))
            assert json.loads(data3["choices"][0]["message"]["content"]) == {
                "turn": 3,
                "translation": "译文3",
            }
        assert calls[2]["continue_chat"] is False
        assert "[SYSTEM]" in calls[2]["prompt"]
        assert "Retry Page 2" in calls[2]["prompt"]

        assert bridge.stats["requests"] == 3
        assert bridge.stats["errors"] == 0

    assert log_path.is_file()
    log_text = log_path.read_text(encoding="utf-8")
    assert "koharu_bridge_request" in log_text
    assert "koharu_bridge_response" in log_text


def test_koharu_engine_bridge_and_external_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end verification of --engine koharu in both bridge (real HTTP callback) and external modes."""
    import socket
    import threading
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from click.testing import CliRunner

    repo_root = Path(__file__).resolve().parents[4]
    koharu_harness_dir = repo_root / "koharu-harness"
    if koharu_harness_dir.is_dir() and str(koharu_harness_dir) not in sys.path:
        sys.path.insert(0, str(koharu_harness_dir))

    from cli_anything.manga_translator.contracts.models import TranslateReply, TranslatorCapabilities
    from cli_anything.manga_translator.diagnostics import doctor as diag_doctor
    from cli_anything.manga_translator.engines.registry import (
        get_engine_capabilities,
        list_engines,
    )
    from cli_anything.manga_translator.manga_translator_cli import cli
    from cli_anything.manga_translator.pipeline import orchestrator as orch_mod
    from cli_anything.manga_translator.ui import config_ui as ui_config

    assert "koharu" in list_engines()
    assert get_engine_capabilities("koharu").supports_openai_bridge is True

    # Doctor returns warn (not crash/error) when Koharu MCP is unreachable
    warn_check = diag_doctor._check_engine(
        tmp_path,
        {"engine": "koharu", "koharu_mcp_url": "http://127.0.0.1:1/mcp"},
    )
    assert warn_check["status"] == "warn"
    assert warn_check["details"]["engine"] == "koharu"

    # Config UI schema exposes koharu_mode choices and koharu engine
    schema = ui_config.build_config_ui_schema()
    koharu_mode_field = next(p for p in schema["params"] if p["name"] == "agent_cli.koharu_mode")
    assert koharu_mode_field["choices"] == ["bridge", "external"]
    engine_field = next(p for p in schema["params"] if p["name"] == "agent_cli.engine")
    assert "koharu" in engine_field["choices"]

    # Pick an ephemeral port for the bridge so fake Koharu MCP server knows where to POST
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        bridge_port = int(sock.getsockname()[1])

    # In-process fake Koharu MCP server that performs real HTTP POST to the bridge on 'translate' stage
    class _FakeKoharuMcp:
        def __init__(self, target_bridge_port: int) -> None:
            self.target_bridge_port = target_bridge_port
            self.pages: list[dict[str, Any]] = []
            self.tool_calls: list[tuple[str, dict[str, Any]]] = []
            self.bridge_responses: list[dict[str, Any]] = []
            self.edit_ops: list[dict[str, Any]] = []
            self.exports: list[dict[str, Any]] = []
            self._next_run = 100
            self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            outer = self

            class _Handler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                    return

                def _send_rpc(self, payload: dict[str, Any]) -> None:
                    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Mcp-Session-Id", "sess-test-koharu")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

                def _tool_ok(self, req_id: Any, data: Any) -> None:
                    self._send_rpc(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [
                                    {
                                        "type": "text",
                                        "text": json.dumps(data, ensure_ascii=False),
                                    }
                                ]
                            },
                        }
                    )

                def do_POST(self) -> None:  # noqa: N802
                    length = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(length).decode("utf-8"))
                    method = req.get("method")
                    req_id = req.get("id")

                    if method == "notifications/initialized":
                        self.send_response(202)
                        self.end_headers()
                        return
                    if method == "initialize":
                        self._send_rpc(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {
                                    "protocolVersion": "2025-03-26",
                                    "serverInfo": {"name": "koharu", "version": "0.127.2"},
                                    "capabilities": {"tools": {}},
                                },
                            }
                        )
                        return
                    if method == "tools/list":
                        names = ["get_project", "import", "run", "wait", "get_page", "edit", "export"]
                        self._send_rpc(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {"tools": [{"name": n} for n in names]},
                            }
                        )
                        return
                    if method == "tools/call":
                        params = req.get("params") or {}
                        name = str(params.get("name") or "")
                        args = params.get("arguments") or {}
                        outer.tool_calls.append((name, args))

                        if name == "get_project":
                            self._tool_ok(req_id, {"pages": list(outer.pages)})
                            return
                        if name == "import":
                            imported_ids: list[str] = []
                            for p in args.get("paths") or []:
                                pid = f"page_{len(outer.pages) + 1}"
                                outer.pages.append({"id": pid, "path": p})
                                imported_ids.append(pid)
                            self._tool_ok(req_id, {"imported": imported_ids})
                            return
                        if name == "run":
                            outer._next_run += 1
                            run_id = outer._next_run
                            stages = list(args.get("stages") or [])
                            if "translate" in stages and outer.target_bridge_port:
                                bridge_url = (
                                    f"http://127.0.0.1:{outer.target_bridge_port}/v1/chat/completions"
                                )
                                cb_req = urllib.request.Request(
                                    bridge_url,
                                    data=json.dumps(
                                        {
                                            "model": "manga-translator-bridge",
                                            "stream": False,
                                            "messages": [
                                                {"role": "system", "content": "Koharu system prompt"},
                                                {"role": "user", "content": '{"0": "こんにちは"}'},
                                            ],
                                        }
                                    ).encode("utf-8"),
                                    headers={"Content-Type": "application/json"},
                                    method="POST",
                                )
                                with outer._opener.open(cb_req, timeout=10) as cb_resp:
                                    cb_data = json.loads(cb_resp.read().decode("utf-8"))
                                    outer.bridge_responses.append(cb_data)
                            self._tool_ok(req_id, {"run": run_id})
                            return
                        if name == "wait":
                            self._tool_ok(
                                req_id,
                                {
                                    "events": [
                                        {
                                            "kind": "ended",
                                            "run": args.get("run"),
                                            "outcome": {"kind": "done"},
                                        }
                                    ]
                                },
                            )
                            return
                        if name == "get_page":
                            pid = args.get("page")
                            self._tool_ok(
                                req_id,
                                {
                                    "id": pid,
                                    "layers": [
                                        {
                                            "id": f"layer_{pid}_0",
                                            "kind": "block",
                                            "text": "こんにちは",
                                            "translation": getattr(outer, "native_translation", ""),
                                            "bounds": [10, 20, 110, 60],
                                        }
                                    ],
                                },
                            )
                            return
                        if name == "edit":
                            outer.edit_ops.extend(args.get("ops") or [])
                            self._tool_ok(req_id, {"ok": True, "applied": len(args.get("ops") or [])})
                            return
                        if name == "export":
                            outer.exports.append(dict(args))
                            self._tool_ok(req_id, {"ok": True, "destination": args.get("destination")})
                            return

            self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            self.port = int(self._server.server_address[1])
            self.url = f"http://127.0.0.1:{self.port}/mcp"
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

        def __enter__(self) -> "_FakeKoharuMcp":
            self._thread.start()
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            self._server.shutdown()
            self._server.server_close()
            self._thread.join(timeout=5.0)
            return False

    img_dir = tmp_path / "ch01"
    img_dir.mkdir(parents=True, exist_ok=True)
    img1 = img_dir / "001.png"
    img1.write_bytes(b"\x89PNG\r\n\x1a\n")
    project = {
        "name": "ch01",
        "pages": [{"index": 0, "image_path": str(img1)}],
        "config_overrides": {},
    }

    class _FakeCdpTranslator:
        name = "cdp"

        def capabilities(self) -> TranslatorCapabilities:
            return TranslatorCapabilities(name="cdp", supports_continue_chat=True)

        def translate_batch(
            self,
            prompt: str,
            *,
            attachments: Optional[list[str]] = None,
            continue_chat: bool = False,
            timeout_sec: int = 240,
            **kwargs: Any,
        ) -> TranslateReply:
            return TranslateReply(
                text='```json\n{"0": "你好"}\n```',
                provider="fake-cdp",
            )

    orig_get_translator = orch_mod.get_translator

    def _patched_get_translator(name: str, **kwargs: Any) -> Any:
        if name == "cdp":
            return _FakeCdpTranslator()
        return orig_get_translator(name, **kwargs)

    monkeypatch.setattr(orch_mod, "get_translator", _patched_get_translator)

    # 1. Bridge mode end-to-end (real HTTP POST from fake Koharu MCP -> KoharuOpenAiBridge -> FakeCdpTranslator)
    bridge_out = tmp_path / "out_bridge"
    with _FakeKoharuMcp(bridge_port) as fake_mcp:
        from cli_anything.manga_translator.engines.mtu.storage import read_page_blocks
        fake_mcp.native_translation = "Bridge output"
        res_bridge = orch_mod.run_pipeline(
            project,
            engine="koharu",
            via="cdp",
            koharu_mode="bridge",
            export_mtu=True,
            koharu_mcp_url=fake_mcp.url,
            koharu_bridge_port=bridge_port,
            inpaint=True,
            output_dir=str(bridge_out),
        )
        assert res_bridge["ok"] is True
        assert read_page_blocks(img1, ordered=False)[0].translation == "Bridge output"
        Path(res_bridge["stages"]["export_mtu"]["written"][0]).unlink()
        assert res_bridge["engine"] == "koharu"
        assert res_bridge["koharu_mode"] == "bridge"
        assert res_bridge["bridge_url"] == f"http://127.0.0.1:{bridge_port}/v1"
        assert res_bridge["bridge_stats"]["requests"] == 1
        assert res_bridge["bridge_stats"]["errors"] == 0
        assert len(fake_mcp.bridge_responses) == 1
        cb_content = fake_mcp.bridge_responses[0]["choices"][0]["message"]["content"]
        assert json.loads(cb_content) == {"0": "你好"}

        called_names = [name for name, _ in fake_mcp.tool_calls]
        assert "import" in called_names
        assert "run" in called_names
        assert "export" in called_names
        run_args = next(args for name, args in fake_mcp.tool_calls if name == "run")
        assert run_args["stages"] == ["detect", "recognize", "inpaint", "translate"]

    with _FakeKoharuMcp(0) as native:
        native.native_translation = "Builtin output"
        result = orch_mod.run_pipeline(
            project, engine="koharu", via="builtin", koharu_mcp_url=native.url,
            export_mtu=True, no_render=True, koharu_auto_launch=False,
        )
        assert read_page_blocks(img1, ordered=False)[0].translation == "Builtin output"
        Path(result["stages"]["export_mtu"]["written"][0]).unlink()

    # 2. External mode end-to-end (--via cmd -> extract -> cmd translate -> edit -> inpaint -> export)
    ext_out = tmp_path / "out_external"
    cmd_script = (
        f'"{sys.executable}" -c '
        '"import sys; _ = sys.stdin.read(); print(\'#P0\\n0\\t你好世界\')"'
    )
    with _FakeKoharuMcp(bridge_port) as fake_mcp_ext:
        res_ext = orch_mod.run_pipeline(
            project,
            engine="koharu",
            export_mtu=True,
            via="cmd",
            translate_cmd=cmd_script,
            koharu_mode="external",
            koharu_mcp_url=fake_mcp_ext.url,
            inpaint=True,
            output_dir=str(ext_out),
        )
        assert res_ext["ok"] is True
        assert res_ext["engine"] == "koharu"
        assert res_ext["stages"]["extract"]["ok"] is True
        assert res_ext["stages"]["apply"]["applied_regions"] == 1
        assert res_ext["stages"]["inpaint"]["ok"] is True
        assert res_ext["stages"]["render"]["ok"] is True
        assert fake_mcp_ext.edit_ops == [
            {"op": "set_text", "layer": "layer_page_1_0", "text": "你好世界"}
        ]
        assert len(fake_mcp_ext.exports) == 2
        # Clean inpainted export happens BEFORE edit; rendered export happens AFTER edit
        tool_seq = [name for name, _ in fake_mcp_ext.tool_calls]
        first_export_idx = tool_seq.index("export")
        edit_idx = tool_seq.index("edit")
        last_export_idx = len(tool_seq) - 1 - tool_seq[::-1].index("export")
        assert first_export_idx < edit_idx < last_export_idx
        from cli_anything.manga_translator.engines.koharu.mtu_export import export_pages

        [block] = read_page_blocks(img1, ordered=False)
        assert block.translation == fake_mcp_ext.edit_ops[0]["text"]
        assert block.xyxy == (10, 20, 110, 60)
        [dest] = res_ext["stages"]["export_mtu"]["written"]
        assert export_pages([(img1, [])])["preserved"] == [dest]
        assert read_page_blocks(img1, ordered=False)[0].translation == block.translation

    # 3. CLI pipeline run --help exposes Koharu flags
    runner = CliRunner()
    help_res = runner.invoke(cli, ["pipeline", "run", "--help"])
    assert help_res.exit_code == 0, help_res.output
    assert "--koharu-mcp-url" in help_res.output
    assert "--koharu-mode" in help_res.output
    assert "--koharu-bridge-port" in help_res.output
    assert "--koharu-bin" in help_res.output
    assert "--koharu-auto-launch" in help_res.output


def test_koharu_launcher_config_overlay_and_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Koharu launcher helpers, TOML config overlay/restore, and MCP project auto-launch."""
    import subprocess
    import threading
    import tomllib
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    repo_root = Path(__file__).resolve().parents[4]
    koharu_harness_dir = repo_root / "koharu-harness"
    if koharu_harness_dir.is_dir() and str(koharu_harness_dir) not in sys.path:
        sys.path.insert(0, str(koharu_harness_dir))

    from cli_anything.koharu.core.mcp_client import KoharuMcpClient
    from cli_anything.manga_translator.engines.koharu.launcher import (
        KoharuConfigOverlay,
        ensure_koharu_ready,
        find_koharu_binary,
        map_target_lang_to_bcp47,
        patch_koharu_config_toml,
    )

    # 1. patch_koharu_config_toml preserves comments & unrelated sections and validates with tomllib
    sample_toml = (
        "# User Koharu config comment\n"
        "[pipeline.detection]\n"
        'detector = "comic-text-detector"\n'
        "threshold = 0.5\n\n"
        "[pipeline.translation]\n"
        'instructions = "Keep honorifics"\n\n'
        "[pipeline.translator]\n"
        "# Keep translator extras\n"
        'model = "openai/gpt-4o-mini"\n'
        'target = "en"\n'
        'instructions = "Natural manga style"\n'
        "vision = true\n"
        "reasoning = false\n\n"
        "[typesetting]\n"
        'font = "Noto Sans CJK SC"\n'
        "font_size = 24\n"
    )
    patched = patch_koharu_config_toml(
        sample_toml,
        bridge_port=19876,
        model_id="manga-translator-bridge",
        target_lang="CHS",
    )
    assert "# User Koharu config comment" in patched
    assert "# Keep translator extras" in patched
    parsed = tomllib.loads(patched)
    assert parsed["pipeline"]["detection"]["detector"] == "comic-text-detector"
    assert parsed["pipeline"]["translation"]["instructions"] == "Keep honorifics"
    assert parsed["typesetting"]["font"] == "Noto Sans CJK SC"
    assert parsed["pipeline"]["translator"]["model"] == "openai-compatible/manga-translator-bridge"
    assert parsed["pipeline"]["translator"]["target"] == "zh-CN"
    assert parsed["pipeline"]["translator"]["instructions"] == "Natural manga style"
    assert parsed["pipeline"]["translator"]["vision"] is True
    assert parsed["pipeline"]["translator"]["reasoning"] is False
    assert parsed["providers"]["openai-compatible"]["base_url"] == "http://127.0.0.1:19876/v1"

    modern = (
        '[pipeline.translation]\ntarget_language = "en"\n'
        '[pipeline.translation.model]\nprovider = "local"\nmodel = "original"\nvision = true\n'
    )
    new_cfg = tomllib.loads(patch_koharu_config_toml(modern, bridge_port=19876))
    assert "translator" not in new_cfg["pipeline"]
    translation = new_cfg["pipeline"]["translation"]
    assert translation["target_language"] == "zh-CN"
    assert translation["model"] == {
        "provider": "openai-compatible", "model": "manga-translator-bridge", "vision": True,
    }

    # 2. KoharuConfigOverlay restores exact bytes on normal exit and on exception, and deletes if absent
    cfg_file = tmp_path / ".koharu" / "config.toml"
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    original_bytes = sample_toml.replace("\n", "\r\n").encode("utf-8")
    cfg_file.write_bytes(original_bytes)

    with KoharuConfigOverlay(
        config_path=cfg_file,
        bridge_port=19876,
        target_lang="CHT",
        enabled=True,
    ) as overlay:
        assert overlay.existed is True
        assert overlay.changed is True
        active_parsed = tomllib.loads(cfg_file.read_text(encoding="utf-8"))
        assert active_parsed["pipeline"]["translator"]["target"] == "zh-TW"
        assert active_parsed["providers"]["openai-compatible"]["base_url"] == "http://127.0.0.1:19876/v1"

    assert overlay.restored is True
    assert cfg_file.read_bytes() == original_bytes

    with pytest.raises(RuntimeError, match="boom"):
        with KoharuConfigOverlay(
            config_path=cfg_file,
            bridge_port=19877,
            target_lang="ENG",
            enabled=True,
        ) as exc_overlay:
            assert tomllib.loads(cfg_file.read_text(encoding="utf-8"))["pipeline"]["translator"]["target"] == "en"
            raise RuntimeError("boom")

    assert exc_overlay.restored is True
    assert cfg_file.read_bytes() == original_bytes

    new_cfg_file = tmp_path / "fresh_home" / ".koharu" / "config.toml"
    assert not new_cfg_file.exists()
    with KoharuConfigOverlay(
        config_path=new_cfg_file,
        bridge_port=19878,
        target_lang="CHS",
        enabled=True,
    ) as fresh_overlay:
        assert fresh_overlay.existed is False
        assert new_cfg_file.is_file()
        fresh_parsed = tomllib.loads(new_cfg_file.read_text(encoding="utf-8"))
        assert fresh_parsed["providers"]["openai-compatible"]["base_url"] == "http://127.0.0.1:19878/v1"
    assert fresh_overlay.restored is True
    assert not new_cfg_file.exists()

    # 3. map_target_lang_to_bcp47 & find_koharu_binary
    assert map_target_lang_to_bcp47("CHS") == "zh-CN"
    assert map_target_lang_to_bcp47("zh_cn") == "zh-CN"
    assert map_target_lang_to_bcp47("CHT") == "zh-TW"
    assert map_target_lang_to_bcp47("zh-tw") == "zh-TW"
    assert map_target_lang_to_bcp47("ENG") == "en"
    assert map_target_lang_to_bcp47("JPN") == "ja"
    assert map_target_lang_to_bcp47("KOR") == "ko"
    assert map_target_lang_to_bcp47("fr-CA") == "fr-CA"
    assert map_target_lang_to_bcp47("") == "zh-CN"

    fake_bin_explicit = tmp_path / "explicit" / "koharu.exe"
    fake_bin_explicit.parent.mkdir(parents=True, exist_ok=True)
    fake_bin_explicit.write_bytes(b"MZ")
    fake_bin_env = tmp_path / "envbin" / "koharu.exe"
    fake_bin_env.parent.mkdir(parents=True, exist_ok=True)
    fake_bin_env.write_bytes(b"MZ")

    monkeypatch.setenv("KOHARU_BIN", str(fake_bin_env))
    assert find_koharu_binary(str(fake_bin_explicit)) == fake_bin_explicit.resolve()
    assert find_koharu_binary() == fake_bin_env.resolve()

    # 4. ensure_koharu_ready transitions from 'no project is open' to ready via mocked Popen
    img1 = tmp_path / "001.png"
    img1.write_bytes(b"\x89PNG\r\n\x1a\n")
    state = {"project_open": False, "pages": []}
    launched_cmds: list[list[str]] = []

    class _TransitionHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_rpc(self, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Mcp-Session-Id", "sess-launcher-test")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            method = req.get("method")
            req_id = req.get("id")
            if method == "notifications/initialized":
                self.send_response(202)
                self.end_headers()
                return
            if method == "initialize":
                self._send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2025-03-26",
                            "serverInfo": {"name": "koharu", "version": "0.127.2"},
                            "capabilities": {"tools": {}},
                        },
                    }
                )
                return
            if method == "tools/list":
                self._send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"tools": [{"name": "get_project"}]},
                    }
                )
                return
            if method == "tools/call":
                params = req.get("params") or {}
                if params.get("name") == "get_project":
                    if not state["project_open"]:
                        self._send_rpc(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {
                                    "isError": True,
                                    "content": [{"type": "text", "text": "no project is open"}],
                                },
                            }
                        )
                        return
                    self._send_rpc(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [
                                    {
                                        "type": "text",
                                        "text": json.dumps({"pages": state["pages"]}, ensure_ascii=False),
                                    }
                                ]
                            },
                        }
                    )
                    return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _TransitionHandler)
    mcp_port = int(server.server_address[1])
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    def _fake_popen(cmd: list[str], **kwargs: Any) -> Any:
        launched_cmds.append(list(cmd))
        state["project_open"] = True
        state["pages"] = [{"id": "page_1", "path": str(img1.resolve())}]

        class _DummyProc:
            pid = 43210

        return _DummyProc()

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    try:
        client = KoharuMcpClient(f"http://127.0.0.1:{mcp_port}/mcp", timeout_sec=5.0)
        res = ensure_koharu_ready(
            client,
            [str(img1)],
            koharu_bin=fake_bin_explicit,
            restart_for_config=False,
            startup_timeout_sec=5.0,
            poll_interval_sec=0.05,
        )
        assert res["launched"] is True
        assert res["restarted"] is False
        assert res["opened_via_cli"] is True
        assert res["page_count"] == 1
        assert len(launched_cmds) == 1
        assert launched_cmds[0] == [str(fake_bin_explicit.resolve()), str(img1.resolve())]
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=5.0)


def test_koharu_via_agent_bridge_full_lifecycle(tmp_path: Path, monkeypatch: Any) -> None:
    """Phase D: full --engine koharu --via agent lifecycle (TSV/JSON, missing-key rejection, export, config restore, abort)."""
    import threading
    import time
    import tomllib
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from cli_anything.manga_translator.engines.koharu.agent_daemon import (
        agent_reply_to_koharu_json,
        koharu_json_to_compact_tsv,
        parse_koharu_source_json,
    )
    from cli_anything.manga_translator.pipeline import agent_router
    from cli_anything.manga_translator.pipeline import orchestrator as orch_mod

    # 1. Unit tests for bidirectional conversion helpers
    sample_msgs = [
        {"role": "system", "content": "Translate manga to zh-CN."},
        {"role": "user", "content": json.dumps({"01": "おはよう\n世界", "02": "ありがとう"}, ensure_ascii=False)},
    ]
    src_obj, key_order, sys_prompt = parse_koharu_source_json(sample_msgs)
    assert src_obj == {"01": "おはよう\n世界", "02": "ありがとう"}
    assert key_order == ["01", "02"]
    assert "zh-CN" in sys_prompt

    tsv_text = koharu_json_to_compact_tsv(0, src_obj, key_order)
    assert tsv_text.startswith("#P0\n")
    assert "0\tおはよう[BR]世界" in tsv_text
    assert "1\tありがとう" in tsv_text

    # TSV parsing + [BR] restoration
    parsed_tsv, miss_tsv = agent_reply_to_koharu_json("#P0\n0\t早安[BR]世界\n1\t谢谢\n", src_obj, key_order)
    assert miss_tsv == []
    assert parsed_tsv == {"01": "早安\n世界", "02": "谢谢"}

    # JSON parsing with code fences
    parsed_json, miss_json = agent_reply_to_koharu_json(
        '```json\n{"01": "早上好", "02": "多谢"}\n```',
        src_obj,
        key_order,
    )
    assert miss_json == []
    assert parsed_json == {"01": "早上好", "02": "多谢"}

    # Missing key rejected when skip_missing=False, filled when skip_missing=True
    rejected_obj, miss_keys = agent_reply_to_koharu_json("#P0\n0\t早安\n", src_obj, key_order, skip_missing=False)
    assert rejected_obj is None
    assert miss_keys == ["02"]

    filled_obj, miss_keys_filled = agent_reply_to_koharu_json("#P0\n0\t早安\n", src_obj, key_order, skip_missing=True)
    assert miss_keys_filled == ["02"]
    assert filled_obj == {"01": "早安", "02": "ありがとう"}

    # 2. Fake Koharu MCP server that actually calls POST /v1/chat/completions for 2 pages
    ch_dir = tmp_path / "ch_koharu_agent"
    ch_dir.mkdir(parents=True, exist_ok=True)
    img1 = ch_dir / "001.png"
    img2 = ch_dir / "002.png"
    img1.write_bytes(b"png1")
    img2.write_bytes(b"png2")
    out_dir = tmp_path / "koharu_agent_out"

    cfg_path = tmp_path / "koharu_config.toml"
    orig_cfg_bytes = b'[pipeline.translator]\nmodel = "deepseek/deepseek-chat"\ntarget = "en"\n'
    cfg_path.write_bytes(orig_cfg_bytes)
    monkeypatch.setenv("KOHARU_CONFIG_PATH", str(cfg_path))

    page_payloads = [
        ("pg_1", {"01": "おはよう\n世界", "02": "ありがとう"}),
        ("pg_2", {"01": "さようなら", "02": "またね"}),
    ]
    mcp_state: dict[str, Any] = {
        "pages": [
            {"id": "pg_1", "name": "001", "path": str(img1.resolve())},
            {"id": "pg_2", "name": "002", "path": str(img2.resolve())},
        ],
        "received_translations": {},
        "stopped": False,
        "exported": [],
        "run_counter": 0,
    }

    def _call_bridge_completion(base_url: str, source_dict: dict[str, str]) -> dict[str, str]:
        req_body = json.dumps(
            {
                "model": "manga-translator-bridge",
                "messages": [
                    {"role": "system", "content": "Translate manga to zh-CN."},
                    {"role": "user", "content": json.dumps(source_dict, ensure_ascii=False)},
                ],
                "stream": False,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=30.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        return json.loads(content)

    class _AgentTestMcpHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Mcp-Session-Id", "sess-phase-d")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _tool_ok(self, req_id: Any, data: Any) -> None:
            self._send_json(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
                        "isError": False,
                    },
                }
            )

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            method = body.get("method")
            req_id = body.get("id")
            if method == "initialize":
                self._send_json(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "koharu-fake-agent", "version": "0.127.2"},
                        },
                    }
                )
                return
            if method == "notifications/initialized":
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if method == "tools/list":
                self._send_json(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "tools": [
                                {"name": n}
                                for n in ("get_project", "get_page", "import", "run", "wait", "stop", "export")
                            ]
                        },
                    }
                )
                return
            if method == "tools/call":
                params = body.get("params") or {}
                name = params.get("name")
                args = params.get("arguments") or {}
                if name == "get_project":
                    self._tool_ok(req_id, {"pages": list(mcp_state["pages"])})
                    return
                if name == "get_page":
                    pid = args.get("page")
                    for pg in mcp_state["pages"]:
                        if pg["id"] == pid:
                            self._tool_ok(req_id, pg)
                            return
                    self._tool_ok(req_id, {"id": pid, "layers": []})
                    return
                if name == "run":
                    mcp_state["run_counter"] += 1
                    self._tool_ok(req_id, {"run": mcp_state["run_counter"]})
                    return
                if name == "stop":
                    mcp_state["stopped"] = True
                    self._tool_ok(req_id, {"ok": True})
                    return
                if name == "wait":
                    parsed_cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
                    base_url = parsed_cfg["providers"]["openai-compatible"]["base_url"]
                    for pid, src_dict in page_payloads:
                        if mcp_state["stopped"]:
                            break
                        try:
                            translated = _call_bridge_completion(base_url, src_dict)
                            mcp_state["received_translations"][pid] = translated
                        except Exception:
                            break
                    self._tool_ok(
                        req_id,
                        {"events": [{"kind": "ended", "run": args.get("run"), "outcome": {"kind": "done"}}]},
                    )
                    return
                if name == "export":
                    dest = Path(args["destination"])
                    dest.mkdir(parents=True, exist_ok=True)
                    created_files: list[str] = []
                    for pid in args.get("pages") or []:
                        f = dest / f"{pid}.png"
                        f.write_bytes(b"rendered")
                        created_files.append(str(f))
                    mcp_state["exported"] = created_files
                    self._tool_ok(req_id, {"ok": True, "destination": str(dest), "files": created_files})
                    return
                self._tool_ok(req_id, {"ok": True})

    server = ThreadingHTTPServer(("127.0.0.1", 0), _AgentTestMcpHandler)
    mcp_port = int(server.server_address[1])
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        proj = {
            "pages": [{"image_path": str(img1)}, {"image_path": str(img2)}],
            "config_overrides": {},
        }
        work_dir = ch_dir / "manga_translator_work"

        # 3. Full lifecycle: start -> status -> next -> missing-key reject -> TSV page 1 -> JSON page 2 -> completed
        start_res = orch_mod.run_pipeline(
            proj,
            engine="koharu",
            via="agent",
            output_dir=str(out_dir),
            inpaint=True,
            no_render=False,
            koharu_mcp_url=f"http://127.0.0.1:{mcp_port}/mcp",
            koharu_bridge_port=0,
            koharu_auto_launch=False,
            daemon_idle_timeout=60,
        )
        assert start_res["ok"] is True
        assert start_res["engine"] == "koharu"
        assert start_res["status"] == "awaiting_agent_translation"
        assert start_res["batch_index"] == 1
        assert start_res["total_batches"] == 2
        assert start_res["expected_keys"] == ["01", "02"]
        assert "[BR]" in start_res["source_tsv"]
        assert Path(start_res["source_tsv_file"]).is_file()
        assert Path(start_res["source_json_file"]).is_file()
        assert (work_dir / "koharu_agent_session.json").is_file()
        assert (work_dir / "koharu_agent_batches").is_dir()

        status_res = agent_router.get_agent_status(proj)
        assert status_res["ok"] is True
        assert status_res["engine"] == "koharu"
        assert status_res["active_session"] is True
        assert status_res["daemon_running"] is True

        next_res = agent_router.get_current_agent_batch(proj)
        assert next_res["task_id"] == start_res["task_id"]

        # Reject missing key submission
        bad_res = agent_router.submit_agent_batch(proj, "#P0\n0\t早安[BR]世界\n", skip_missing=False)
        assert bad_res["ok"] is False
        assert bad_res["status"] == "missing_keys"
        assert bad_res["missing_keys"] == ["02"]

        # Submit Page 1 via Compact TSV -> advances to Page 2
        p2_res = agent_router.submit_agent_batch(proj, "#P0\n0\t早安[BR]世界\n1\t谢谢\n")
        assert p2_res["ok"] is True
        assert p2_res["status"] == "awaiting_agent_translation"
        assert p2_res["batch_index"] == 2
        assert p2_res["total_batches"] == 2
        assert p2_res["task_id"] != start_res["task_id"]

        # Submit Page 2 via fenced JSON -> completes & exports
        done_res = agent_router.submit_agent_batch(proj, '```json\n{"01": "再见", "02": "回头见"}\n```')
        assert done_res["ok"] is True
        assert done_res["status"] == "completed"
        assert len(done_res["exported_files"]) == 2
        assert not (work_dir / "koharu_agent_session.json").exists()

        assert mcp_state["received_translations"]["pg_1"] == {"01": "早安\n世界", "02": "谢谢"}
        assert mcp_state["received_translations"]["pg_2"] == {"01": "再见", "02": "回头见"}

        # Wait briefly for daemon to exit and restore config.toml byte-for-byte
        restore_deadline = time.monotonic() + 5.0
        while time.monotonic() < restore_deadline and cfg_path.read_bytes() != orig_cfg_bytes:
            time.sleep(0.1)
        assert cfg_path.read_bytes() == orig_cfg_bytes

        # 4. Abort lifecycle: start session -> abort -> session cleaned + stop called + config restored
        mcp_state["stopped"] = False
        mcp_state["received_translations"] = {}
        abort_start = orch_mod.run_pipeline(
            proj,
            engine="koharu",
            via="agent",
            output_dir=str(out_dir),
            inpaint=True,
            no_render=False,
            koharu_mcp_url=f"http://127.0.0.1:{mcp_port}/mcp",
            koharu_bridge_port=0,
            koharu_auto_launch=False,
            daemon_idle_timeout=60,
        )
        assert abort_start["status"] == "awaiting_agent_translation"
        assert (work_dir / "koharu_agent_session.json").is_file()

        abort_res = agent_router.abort_agent_session(proj)
        assert abort_res["ok"] is True
        assert abort_res["status"] == "aborted"
        assert not (work_dir / "koharu_agent_session.json").exists()

        restore_deadline = time.monotonic() + 5.0
        while time.monotonic() < restore_deadline and cfg_path.read_bytes() != orig_cfg_bytes:
            time.sleep(0.1)
        assert cfg_path.read_bytes() == orig_cfg_bytes
        assert mcp_state["stopped"] is True
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=5.0)


def test_koharu_agent_restart_conflict_and_port_fallback(tmp_path: Path, monkeypatch: Any) -> None:
    """Phase D2: occupied port + stale active session auto-aborts old daemon and falls back to an available port."""
    import socket
    import subprocess
    import sys
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from cli_anything.manga_translator.engines.koharu import agent_daemon as ad_mod
    from cli_anything.manga_translator.engines.koharu import engine as ke_mod

    ch_dir = tmp_path / "ch_restart"
    ch_dir.mkdir(parents=True, exist_ok=True)
    img1 = ch_dir / "001.png"
    img1.write_bytes(b"png1")
    proj = {"pages": [{"image_path": str(img1)}], "config_overrides": {}}
    work_dir = ch_dir / "manga_translator_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Occupy a loopback port so preferred port is busy
    busy_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    busy_sock.bind(("127.0.0.1", 0))
    busy_sock.listen(1)
    busy_port = int(busy_sock.getsockname()[1])

    # Fake old bridge HTTP server recording /agent/abort
    old_abort_hits = {"count": 0}

    class _OldAbortHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/agent/abort":
                old_abort_hits["count"] += 1
            raw = b'{"ok": true, "status": "aborted"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    old_srv = ThreadingHTTPServer(("127.0.0.1", 0), _OldAbortHandler)
    old_port = int(old_srv.server_address[1])
    old_thread = threading.Thread(target=old_srv.serve_forever, daemon=True)
    old_thread.start()

    # Spawn a real sleeper subprocess as the stale daemon PID (does not exit on HTTP abort -> must be terminated)
    old_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert ad_mod.is_pid_alive(old_proc.pid) is True
        fallback_port = ad_mod.pick_available_loopback_port(busy_port)
        assert fallback_port != busy_port
        assert fallback_port > 0

        (work_dir / "koharu_agent_session.json").write_text(
            json.dumps(
                {
                    "engine": "koharu",
                    "via": "agent",
                    "pid": old_proc.pid,
                    "bridge_url": f"http://127.0.0.1:{old_port}",
                    "token": "old-tok",
                }
            ),
            encoding="utf-8",
        )

        spawned_cfg: dict[str, Any] = {}

        def _fake_spawn(cfg: dict[str, Any], wd: Path) -> int:
            spawned_cfg.update(cfg)
            picked = int(cfg["bridge_port"])
            Path(cfg["ready_file"]).write_text(
                json.dumps({"ok": True, "pid": 999999, "port": picked, "bridge_url": f"http://127.0.0.1:{picked}"}),
                encoding="utf-8",
            )
            return 999999

        def _fake_http(bridge_url: str, path: str, token: str, method: str = "GET", payload: Any = None, timeout: float = 15.0) -> dict[str, Any]:
            if bridge_url == f"http://127.0.0.1:{old_port}":
                return ad_mod.http_agent_request(bridge_url, path, token, method=method, payload=payload, timeout=timeout)
            return {
                "status": "awaiting_agent_translation",
                "total_batches": 1,
                "batch_index": 1,
                "pending": {
                    "task_id": "t-new-1",
                    "batch_index": 1,
                    "total_batches": 1,
                    "source_tsv_file": str(work_dir / "koharu_agent_batches" / "p1.tsv"),
                    "source_json_file": str(work_dir / "koharu_agent_batches" / "p1.json"),
                    "source_tsv": "#P0\n0\thi\n",
                    "source_json": {"01": "hi"},
                    "expected_keys": ["01"],
                },
            }

        monkeypatch.setattr(ke_mod, "spawn_koharu_agent_daemon", _fake_spawn)
        monkeypatch.setattr(ke_mod, "http_agent_request", _fake_http)
        monkeypatch.setattr(ke_mod, "wait_pid_exit", lambda pid, timeout=5.0: ad_mod.wait_pid_exit(pid, timeout=0.2))

        t0 = time.monotonic()
        eng = ke_mod.KoharuEngine(bridge_port=busy_port, auto_launch=False)
        res = eng.start_agent_bridge_session(
            proj,
            image_paths=[str(img1)],
            bridge_port=busy_port,
            timeout_sec=1200,
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 5.0
        assert old_abort_hits["count"] == 1
        assert ad_mod.wait_pid_exit(old_proc.pid, timeout=2.0) is True
        assert spawned_cfg["bridge_port"] != busy_port
        assert res["status"] == "awaiting_agent_translation"
        saved = json.loads((work_dir / "koharu_agent_session.json").read_text(encoding="utf-8"))
        assert saved["timeout_sec"] == 1200
        assert saved["bridge_port"] == spawned_cfg["bridge_port"]
    finally:
        ad_mod.terminate_pid(old_proc.pid)
        try:
            old_proc.wait(timeout=2.0)
        except Exception:
            pass
        busy_sock.close()
        old_srv.shutdown()
        old_srv.server_close()
        old_thread.join(timeout=2.0)


def test_koharu_agent_daemon_early_crash_fails_fast_and_cleans_config(tmp_path: Path, monkeypatch: Any) -> None:
    """Phase D2: daemon crashing on startup fails in <2s with log tail and cleans koharu_agent_daemon_config.json."""
    import subprocess
    import sys
    import time

    from cli_anything.manga_translator.engines.koharu import engine as ke_mod

    ch_dir = tmp_path / "ch_crash"
    ch_dir.mkdir(parents=True, exist_ok=True)
    img1 = ch_dir / "001.png"
    img1.write_bytes(b"png1")
    proj = {"pages": [{"image_path": str(img1)}], "config_overrides": {}}
    work_dir = ch_dir / "manga_translator_work"

    def _crashing_spawn(cfg: dict[str, Any], wd: Path) -> int:
        wd.mkdir(parents=True, exist_ok=True)
        (wd / "koharu_agent_daemon_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (wd / "koharu_agent_daemon.log").write_text(
            "Traceback...\nSimulatedFatalCrash: cannot bind bridge port\n",
            encoding="utf-8",
        )
        proc = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(1)"])
        proc.wait(timeout=5.0)
        return int(proc.pid)

    monkeypatch.setattr(ke_mod, "spawn_koharu_agent_daemon", _crashing_spawn)

    t0 = time.monotonic()
    eng = ke_mod.KoharuEngine(bridge_port=0, auto_launch=False)
    with pytest.raises(RuntimeError) as exc_info:
        eng.start_agent_bridge_session(proj, image_paths=[str(img1)], bridge_port=0, timeout_sec=30)
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0
    assert "SimulatedFatalCrash: cannot bind bridge port" in str(exc_info.value)
    assert not (work_dir / "koharu_agent_daemon_config.json").exists()


def test_agent_router_koharu_and_mtu_session_isolation(tmp_path: Path) -> None:
    """Phase D2: koharu_agent_session.json and MTU agent_session.json stay isolated and route cleanly."""
    import os

    from cli_anything.manga_translator.engines.koharu.engine import KoharuEngine
    from cli_anything.manga_translator.pipeline import agent_router

    ch_dir = tmp_path / "ch_iso"
    ch_dir.mkdir(parents=True, exist_ok=True)
    img1 = ch_dir / "001.png"
    img1.write_bytes(b"png1")
    proj = {"pages": [{"image_path": str(img1)}], "config_overrides": {}}
    work_dir = ch_dir / "manga_translator_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. MTU session only -> routes to mtu
    mtu_session = work_dir / "agent_session.json"
    mtu_batches = work_dir / "agent_batches"
    mtu_batches.mkdir(parents=True, exist_ok=True)
    (mtu_batches / "batch_1.txt").write_text("mtu", encoding="utf-8")
    mtu_session.write_text(json.dumps({"engine": "mtu", "batch": 1}), encoding="utf-8")
    assert agent_router._resolve_session_engine(proj) == "mtu"

    # 2. Live Koharu session coexists -> routes to koharu without touching MTU session
    koharu_session = work_dir / "koharu_agent_session.json"
    koharu_batches = work_dir / "koharu_agent_batches"
    koharu_batches.mkdir(parents=True, exist_ok=True)
    (koharu_batches / "page_1.tsv").write_text("#P0\n0\thi\n", encoding="utf-8")
    koharu_session.write_text(json.dumps({"engine": "koharu", "pid": os.getpid()}), encoding="utf-8")
    assert agent_router._resolve_session_engine(proj) == "koharu"

    # 2b. Stale Koharu session (dead PID) does NOT shadow an active MTU session
    koharu_session.write_text(json.dumps({"engine": "koharu", "pid": 99999999}), encoding="utf-8")
    assert agent_router._resolve_session_engine(proj) == "mtu"

    # 3. Koharu cleanup removes only koharu files and preserves MTU session + batches
    KoharuEngine._cleanup_agent_session_files(proj, keep_batches=False)
    assert not koharu_session.exists()
    assert not koharu_batches.exists()
    assert mtu_session.is_file()
    assert (mtu_batches / "batch_1.txt").is_file()
    assert agent_router._resolve_session_engine(proj) == "mtu"

    # 4. Legacy agent_session.json with engine=koharu still supported for read & cleanup
    mtu_session.write_text(json.dumps({"engine": "koharu", "bridge_url": "http://127.0.0.1:19999", "token": "t"}), encoding="utf-8")
    assert agent_router._resolve_session_engine(proj) == "koharu"
    loaded_path, loaded_data = KoharuEngine._load_agent_session(proj)
    assert loaded_path == mtu_session
    assert loaded_data["engine"] == "koharu"
    KoharuEngine._cleanup_agent_session_files(proj, keep_batches=False)
    assert not mtu_session.exists()


def test_koharu_cdp_selector_batch_accounting_mtu_export_and_toml_inline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression tests for Gemini React/StyleX selector, CDP batch accounting, MTU styles/mask/isolation, and inline TOML."""
    import base64
    import io
    import tomllib
    from types import SimpleNamespace
    import numpy as np
    from PIL import Image

    from cli_anything.manga_translator.contracts.models import TextBlock, TranslateReply
    from cli_anything.manga_translator.engines.koharu.launcher import patch_koharu_config_toml
    from cli_anything.manga_translator.engines.koharu.mtu_export import export_pages
    from cli_anything.manga_translator.pipeline import external_cdp as ext
    from cli_anything.manga_translator.translators.cdp.profiles import SITE_PROFILES

    # 1. Gemini React/StyleX response selector present alongside Angular fallbacks
    gemini_selectors = SITE_PROFILES["gemini"]["response_selectors"]
    assert '[data-test-id="message-content"]' in gemini_selectors
    assert "model-response .markdown" in gemini_selectors
    assert "message-content" in gemini_selectors

    # 2. External CDP batch accounting (8 pages, batch_pages=5 -> [5, 3], separate retries)
    monkeypatch.setattr(ext, "load_prompt_instructions", lambda _: "")
    monkeypatch.setattr(ext, "_build_task_prompt", lambda batch, **kw: batch["pages"])

    def _fake_send(group: dict[int, list[tuple[int, str]]], **kwargs: Any) -> TranslateReply:
        lines = []
        for p in group:
            if len(group) > 1 and p == 3:
                continue
            lines.append(f"#P{p}\n0\t译文{p}")
        return TranslateReply(text="\n".join(lines), provider="cdp")

    rows = {i: [(0, f"原文{i}")] for i in range(8)}
    patch_res, stats = ext.translate_pages(
        SimpleNamespace(send_batch=_fake_send),
        rows,
        batch_pages=5,
        max_retries=1,
        target_lang="CHS",
        prompt_file=None,
        timeout=30,
    )
    assert stats["initial_batches"] == [[0, 1, 2, 3, 4], [5, 6, 7]]
    assert stats["initial_batch_sizes"] == [5, 3]
    assert stats["batches"] == 2
    assert stats["retries"] == 1
    assert stats["requests"] == 3
    assert set(patch_res["pages"].keys()) == set(range(8))

    # 3. MTU export: styles, clean inpainted background + mask_raw, rendered-output guardrail, single-page failure isolation
    ch_dir = tmp_path / "book_ch1"
    ch_dir.mkdir(parents=True, exist_ok=True)
    p1 = ch_dir / "001.jpg"
    p2 = ch_dir / "002.png"
    p3 = ch_dir / "003.png"

    orig_im = Image.new("RGB", (200, 300), color=(255, 255, 255))
    # Draw dark "source text" pixels in [20..80, 40..100]
    for x in range(20, 80):
        for y in range(40, 100):
            orig_im.putpixel((x, y), (10, 10, 10))
    orig_im.save(p1, format="JPEG")
    orig_im.save(p2, format="PNG")
    orig_im.save(p3, format="PNG")

    clean_tmp = tmp_path / "clean_inpaint_tmp"
    clean_tmp.mkdir(parents=True, exist_ok=True)
    clean_p1 = clean_tmp / "001_clean.png"
    Image.new("RGB", (200, 300), color=(255, 255, 255)).save(clean_p1, format="PNG")

    rendered_dir = tmp_path / "rendered_out"
    rendered_dir.mkdir(parents=True, exist_ok=True)
    rendered_p3 = rendered_dir / "003.png"
    Image.new("RGB", (200, 300), color=(255, 255, 255)).save(rendered_p3, format="PNG")

    good_block = TextBlock(
        text="おはよう",
        translation="早安",
        xyxy=(20.0, 40.0, 80.0, 100.0),
        metadata={
            "direction": "vertical",
            "font_size": 26.4,
            "fg_color": [16, 32, 48],
            "bg_color": [250, 240, 230],
            "stroke_width": 1.2,
            "alignment": "center",
            "angle": -5.5,
        },
    )
    oob_block = TextBlock(
        text="秘密",
        translation="越界译文",
        xyxy=(500.0, 500.0, 600.0, 600.0),
        metadata={},
    )

    exp = export_pages(
        [
            (p1, [good_block]),
            (p2, [oob_block]),
            (p3, [good_block]),
        ],
        clean_inpainted_map={str(p1): clean_p1, str(p3): rendered_p3},
        rendered_output_dir=rendered_dir,
        target_lang="CHS",
    )
    assert exp["ok"] is False
    assert len(exp["written"]) == 1
    assert len(exp["inpainted_written"]) == 1
    assert len(exp["failed_pages"]) == 2
    failed_map = {item["image_path"]: item["error"] for item in exp["failed_pages"]}
    assert str(p2.resolve()) in failed_map
    assert "out_of_bounds" in failed_map[str(p2.resolve())]
    assert "秘密" not in failed_map[str(p2.resolve())]
    assert str(p3.resolve()) in failed_map
    assert "Rejected" in failed_map[str(p3.resolve())]
    # Guardrail: p3 must NOT have written an inpainted file
    assert not (ch_dir / "manga_translator_work" / "inpainted" / "003_inpainted.png").exists()

    # Verify p1 JSON & clean inpainted path (.jpg preserved!) & refined mask_raw
    p1_inpainted = ch_dir / "manga_translator_work" / "inpainted" / "001_inpainted.jpg"
    assert p1_inpainted.is_file()
    p1_json_path = Path(exp["written"][0])
    p1_data = json.loads(p1_json_path.read_text(encoding="utf-8"))
    entry = p1_data[str(p1.resolve())]
    assert entry["original_width"] == 200
    assert entry["original_height"] == 300
    assert entry["mask_is_refined"] is True
    mask_bytes = base64.b64decode(entry["mask_raw"])
    with Image.open(io.BytesIO(mask_bytes)) as mask_im:
        assert mask_im.mode == "L"
        assert mask_im.size == (200, 300)
        assert np.any(np.asarray(mask_im) > 0)
    reg = entry["regions"][0]
    assert reg["translation"] == "早安"
    assert reg["translation_raw"] == "早安"
    assert reg["target_lang"] == "CHS"
    assert reg["direction"] == "vertical"
    assert reg["font_size"] == 26
    assert reg["fg_colors"] == [16, 32, 48]
    assert reg["font_color"] == "#102030"
    assert reg["bg_colors"] == [250, 240, 230]
    assert reg["bg_color"] == [250, 240, 230]
    assert reg["stroke_width"] == 0.023
    assert reg["alignment"] == "center"
    assert reg["angle"] == -5.5

    # 3b. Pixel stroke_width normalization (Koharu px -> MTU font-size ratio) & lossless .webp clean inpaint
    webp_page = ch_dir / "004.webp"
    webp_orig = Image.new("RGB", (200, 300), color=(240, 245, 250))
    for x in range(30, 90):
        for y in range(50, 110):
            webp_orig.putpixel((x, y), (12, 24, 36))
    webp_orig.save(webp_page, format="WEBP", lossless=True)

    clean_webp = clean_tmp / "004_clean.png"
    clean_webp_im = Image.new("RGB", (200, 300), color=(240, 245, 250))
    clean_webp_im.putpixel((10, 10), (17, 131, 211))
    clean_webp_im.save(clean_webp, format="PNG")

    pixel_sw_block = TextBlock(
        text="テスト",
        translation="测试",
        xyxy=(30.0, 50.0, 90.0, 110.0),
        metadata={"font_size": 35, "stroke_width": 10.0},
    )
    ratio_clamped_block = TextBlock(
        text="比率",
        translation="比例",
        xyxy=(30.0, 120.0, 90.0, 180.0),
        metadata={"font_size": 35, "stroke_width": 0.8},
    )
    ratio_normal_block = TextBlock(
        text="通常",
        translation="正常",
        xyxy=(30.0, 190.0, 90.0, 250.0),
        metadata={"font_size": 35, "stroke_width": 0.25},
    )
    exp_webp = export_pages(
        [(webp_page, [pixel_sw_block, ratio_clamped_block, ratio_normal_block])],
        clean_inpainted_map={str(webp_page): clean_webp},
        rendered_output_dir=rendered_dir,
        target_lang="CHS",
    )
    assert exp_webp["ok"] is True
    webp_json = json.loads(Path(exp_webp["written"][0]).read_text(encoding="utf-8"))
    webp_regions = webp_json[str(webp_page.resolve())]["regions"]
    assert webp_regions[0]["stroke_width"] == round(10.0 / 70.0, 3) == 0.143
    assert webp_regions[0]["stroke_width"] <= 0.5
    assert webp_regions[1]["stroke_width"] == 0.5
    assert webp_regions[2]["stroke_width"] == 0.25

    webp_inpainted = ch_dir / "manga_translator_work" / "inpainted" / "004_inpainted.webp"
    assert webp_inpainted.is_file()
    with Image.open(webp_inpainted) as saved_webp:
        assert saved_webp.format == "WEBP"
        assert saved_webp.convert("RGB").getpixel((10, 10)) == (17, 131, 211)
        assert saved_webp.convert("RGB").getpixel((50, 70)) == (240, 245, 250)

    # 4. Koharu config.toml overlay edge cases: inline table & missing [pipeline.translation.model]
    inline_toml = (
        '[pipeline.translation]\n'
        'target_language = "en"\n'
        'model = { provider = "local", model = "qwen", vision = true }\n'
    )
    patched_inline = tomllib.loads(patch_koharu_config_toml(inline_toml, bridge_port=19991, target_lang="CHS"))
    assert patched_inline["pipeline"]["translation"]["target_language"] == "zh-CN"
    assert patched_inline["pipeline"]["translation"]["model"] == {
        "provider": "openai-compatible",
        "model": "manga-translator-bridge",
        "vision": True,
    }

    missing_model_toml = '[pipeline.translation]\ntarget_language = "en"\n'
    patched_missing = tomllib.loads(patch_koharu_config_toml(missing_model_toml, bridge_port=19992, target_lang="CHT"))
    assert patched_missing["pipeline"]["translation"]["target_language"] == "zh-TW"
    assert patched_missing["pipeline"]["translation"]["model"] == {
        "provider": "openai-compatible",
        "model": "manga-translator-bridge",
    }


