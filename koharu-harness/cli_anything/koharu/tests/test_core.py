"""Core protocol, module, and Click CLI tests for cli-anything-koharu."""

from __future__ import annotations

import base64
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

import pytest
from click.testing import CliRunner

_HARNESS_ROOT = str(Path(__file__).resolve().parents[3])
if _HARNESS_ROOT not in sys.path:
    sys.path.insert(0, _HARNESS_ROOT)

from cli_anything.koharu.core.edit import apply_ops, extract_page_blocks, get_layer, get_page
from cli_anything.koharu.core.export import build_export_format, export_pages
from cli_anything.koharu.core.mcp_client import KoharuMcpClient, KoharuMcpError, validate_mcp_url
from cli_anything.koharu.core.pipeline import run_stages, stop_runs, unload_models, wait_run
from cli_anything.koharu.core.project import extract_page_ids, get_project, import_paths
from cli_anything.koharu.core.view import save_page_preview
from cli_anything.koharu.koharu_cli import cli

# Minimal valid 1x1 JPEG bytes (starts with \xff\xd8\xff and contains SOF0 1x1).
_SAMPLE_JPEG_BYTES = bytes.fromhex(
    "ffd8ffe000104a46494600010101004800480000"
    "ffdb004300080606070605080707070909080a0c140d0c0b0b0c1912130f141d1a1f1e1d1a1c1c"
    "20242e2720222c231c1c2837292c30313434341f27393d38323c2e333432"
    "ffc0000b080001000101011100"
    "ffc40014000100000000000000000000000000000009"
    "ffc40014100100000000000000000000000000000000"
    "ffda0008010100003f00d2cf20ffd9"
)
_SAMPLE_JPEG_B64 = base64.b64encode(_SAMPLE_JPEG_BYTES).decode("ascii")

_EXACT_TOOL_KEYS: dict[str, set[str]] = {
    "get_project": set(),
    "get_page": {"page"},
    "get_layer": {"layer"},
    "edit": {"label", "ops"},
    "run": {"target", "stages"},
    "wait": {"run"},
    "stop": set(),
    "unload": set(),
    "view": {"page", "original", "region"},
    "import": {"paths"},
    "export": {"destination", "pages", "format"},
}


class FakeKoharuMcpServer:
    """In-process loopback Streamable HTTP MCP server supporting JSON and SSE responses."""

    def __init__(self, *, response_mode: str = "json") -> None:
        self.response_mode = response_mode
        self.session_id = "sess-koharu-0127"
        self.requests: list[dict[str, Any]] = []
        self.headers_seen: list[dict[str, str]] = []
        self.wait_sequences: dict[int, list[list[dict[str, Any]]]] = {
            42: [
                [{"kind": "queued", "run": 42}, {"kind": "started", "run": 42, "stage": "detect"}],
                [{"kind": "finished", "run": 42, "stage": "translate"}],
                [{"kind": "ended", "run": 42, "outcome": {"kind": "done"}}],
            ],
            99: [
                [{"kind": "started", "run": 99, "stage": "inpaint"}],
                [
                    {"kind": "failed", "run": 99, "reason": "CUDA OOM"},
                    {"kind": "ended", "run": 99, "outcome": {"kind": "failed", "error": "CUDA OOM"}},
                ],
            ],
        }
        self.next_run_id = 42
        self._wait_calls: dict[int, int] = {}

        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/mcp":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                req = json.loads(raw)
                outer.requests.append(req)
                outer.headers_seen.append({k.lower(): v for k, v in self.headers.items()})

                method = req.get("method")
                req_id = req.get("id")

                if method == "notifications/initialized":
                    self.send_response(202)
                    self.send_header("Mcp-Session-Id", outer.session_id)
                    self.end_headers()
                    return

                if method == "initialize":
                    resp = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2025-03-26",
                            "serverInfo": {"name": "koharu", "version": "0.127.2"},
                            "capabilities": {"tools": {}},
                        },
                    }
                    self._send_rpc(resp)
                    return

                if method == "tools/list":
                    tools = [{"name": name, "description": f"Koharu {name}"} for name in sorted(_EXACT_TOOL_KEYS)]
                    self._send_rpc({"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}})
                    return

                if method == "tools/call":
                    params = req.get("params") or {}
                    tool_name = params.get("name")
                    arguments = params.get("arguments") or {}
                    expected_keys = _EXACT_TOOL_KEYS.get(tool_name)
                    if expected_keys is None:
                        self._send_rpc(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
                            }
                        )
                        return
                    if set(arguments.keys()) != expected_keys:
                        self._send_rpc(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {
                                    "isError": True,
                                    "content": [
                                        {
                                            "type": "text",
                                            "text": (
                                                f"deny_unknown_fields mismatch for {tool_name}: "
                                                f"got {sorted(arguments.keys())}, expected {sorted(expected_keys)}"
                                            ),
                                        }
                                    ],
                                },
                            }
                        )
                        return
                    result_obj = outer._handle_tool(tool_name, arguments)
                    self._send_rpc({"jsonrpc": "2.0", "id": req_id, "result": result_obj})
                    return

                self._send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unknown method: {method}"},
                    }
                )

            def _send_rpc(self, resp: dict[str, Any]) -> None:
                self.send_response(200)
                self.send_header("Mcp-Session-Id", outer.session_id)
                if outer.response_mode == "sse":
                    body = f"event: message\ndata: {json.dumps(resp, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.send_header("Content-Type", "text/event-stream")
                else:
                    body = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def _handle_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "get_project":
            payload = {
                "name": "chapter_01",
                "pages": [
                    {"id": "p1", "name": "001.png"},
                    {"id": "p2", "name": "002.png"},
                ],
            }
            return {"content": [{"type": "text", "text": json.dumps(payload)}]}

        if name == "import":
            return {"content": [{"type": "text", "text": json.dumps({"imported": args["paths"]})}]}

        if name == "get_page":
            payload = {
                "id": args["page"],
                "panels": [
                    {
                        "id": "panel_1",
                        "kind": "panel",
                        "children": [
                            {
                                "id": "balloon_1",
                                "kind": "balloon",
                                "children": [
                                    {
                                        "id": "b1",
                                        "kind": "block",
                                        "text": "おはよう",
                                        "translation": "早安",
                                        "bounds": {"x": 10, "y": 20, "width": 100, "height": 40},
                                    },
                                    {
                                        "id": "b2",
                                        "kind": "block",
                                        "data": {
                                            "text": "行くぞ",
                                            "translation": "出发吧",
                                            "bounds": {"x": 120, "y": 30, "width": 90, "height": 35},
                                        },
                                    },
                                ],
                            }
                        ],
                    },
                    {
                        "id": "panel_2",
                        "kind": "panel",
                        "blocks": [
                            {
                                "id": "b3",
                                "kind": "text_block",
                                "text": "待って",
                                "translation": "",
                                "bounds": {"x": 50, "y": 300, "width": 80, "height": 30},
                            }
                        ],
                    },
                ],
            }
            return {"content": [{"type": "text", "text": json.dumps(payload)}]}

        if name == "get_layer":
            payload = {"id": args["layer"], "kind": "block", "text": "おはよう", "translation": "早安"}
            return {"content": [{"type": "text", "text": json.dumps(payload)}]}

        if name == "edit":
            payload = {"applied": len(args["ops"]), "label": args["label"]}
            return {"content": [{"type": "text", "text": json.dumps(payload)}]}

        if name == "run":
            payload = {"run": self.next_run_id, "target": args["target"], "stages": args["stages"]}
            return {"content": [{"type": "text", "text": json.dumps(payload)}]}

        if name == "wait":
            run_id = int(args["run"])
            idx = self._wait_calls.get(run_id, 0)
            self._wait_calls[run_id] = idx + 1
            seq = self.wait_sequences.get(run_id, [[{"kind": "ended", "run": run_id, "outcome": {"kind": "done"}}]])
            events = seq[idx] if idx < len(seq) else seq[-1]
            return {"content": [{"type": "text", "text": json.dumps(events)}]}

        if name == "stop":
            return {"content": [{"type": "text", "text": json.dumps({"stopped": True})}]}

        if name == "unload":
            return {"content": [{"type": "text", "text": json.dumps({"unloaded": True})}]}

        if name == "view":
            return {
                "content": [
                    {
                        "type": "image",
                        "data": _SAMPLE_JPEG_B64,
                        "mimeType": "image/jpeg",
                    }
                ]
            }

        if name == "export":
            return {"content": [{"type": "text", "text": json.dumps({"exported": args})}]}

        return {"content": [{"type": "text", "text": "{}"}]}

    def __enter__(self) -> "FakeKoharuMcpServer":
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


# ── 1. MCP Handshake, Session Propagation, SSE/JSON, Remote Guard ─────

@pytest.mark.parametrize("mode", ["json", "sse"])
def test_mcp_handshake_session_and_list_tools(mode: str) -> None:
    with FakeKoharuMcpServer(response_mode=mode) as srv:
        client = KoharuMcpClient(mcp_url=srv.url)
        health = client.health_check()

        assert health["ok"] is True
        assert health["session_id"] == srv.session_id
        assert health["tool_count"] == len(_EXACT_TOOL_KEYS)
        assert "get_project" in health["tools"]

        methods = [r["method"] for r in srv.requests]
        assert methods[:3] == ["initialize", "notifications/initialized", "tools/list"]
        # Subsequent requests after initialize must carry Mcp-Session-Id and NEVER Origin.
        assert srv.headers_seen[1].get("mcp-session-id") == srv.session_id
        assert srv.headers_seen[2].get("mcp-session-id") == srv.session_id
        for hdrs in srv.headers_seen:
            assert "origin" not in hdrs
            assert "text/event-stream" in hdrs.get("accept", "")


def test_remote_mcp_url_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KOHARU_ALLOW_REMOTE_MCP", raising=False)
    with pytest.raises(KoharuMcpError) as exc_info:
        validate_mcp_url("http://192.168.1.50:7878/mcp")
    assert exc_info.value.error == "remote_mcp_forbidden"

    assert validate_mcp_url("http://127.0.0.1:7878/mcp") == "http://127.0.0.1:7878/mcp"
    assert validate_mcp_url("http://localhost:7878/mcp") == "http://localhost:7878/mcp"
    assert validate_mcp_url("http://[::1]:7878/mcp") == "http://[::1]:7878/mcp"
    assert validate_mcp_url("http://192.168.1.50:7878/mcp", allow_remote=True) == "http://192.168.1.50:7878/mcp"

    monkeypatch.setenv("KOHARU_ALLOW_REMOTE_MCP", "1")
    assert validate_mcp_url("http://192.168.1.50:7878/mcp") == "http://192.168.1.50:7878/mcp"


# ── 2. Project Status & Import ────────────────────────────────────────

def test_project_status_and_import_absolute_paths(tmp_path: Path) -> None:
    with FakeKoharuMcpServer() as srv:
        client = KoharuMcpClient(mcp_url=srv.url)
        proj = get_project(client)
        assert extract_page_ids(proj) == ["p1", "p2"]

        rel_target = tmp_path / "page_01.png"
        rel_target.write_bytes(b"fake")
        res = import_paths(client, [rel_target])
        assert res["imported"] == [str(rel_target.resolve())]
        assert Path(res["imported"][0]).is_absolute()

        with pytest.raises(KoharuMcpError):
            import_paths(client, [])


# ── 3. Pipeline Run & Multi-Round Wait Polling ────────────────────────

def test_pipeline_run_and_wait_done_and_failed() -> None:
    with FakeKoharuMcpServer() as srv:
        client = KoharuMcpClient(mcp_url=srv.url)
        seen_events: list[dict[str, Any]] = []

        started = run_stages(client, ["detect", "recognize", "inpaint", "translate"], target="project")
        assert started["run"] == 42

        waited = wait_run(client, 42, on_event=seen_events.append)
        assert waited["status"] == "done"
        assert [ev["kind"] for ev in seen_events] == ["queued", "started", "finished", "ended"]

        # Failed run should raise KoharuMcpError with reason.
        srv.next_run_id = 99
        started_fail = run_stages(client, "inpaint", target={"pages": ["p1"]})
        assert started_fail["run"] == 99
        with pytest.raises(KoharuMcpError) as exc_info:
            wait_run(client, 99)
        assert exc_info.value.error == "pipeline_failed"
        assert "CUDA OOM" in str(exc_info.value)

        assert stop_runs(client)["stopped"] is True
        assert unload_models(client)["unloaded"] is True


# ── 4. Page Get, Nested Tree Block Extraction, Layer & Edit ───────────

def test_nested_koharu_text_and_page_coordinates() -> None:
    source = {
        "frame": {"box": {"bounds": {"x": 1, "y": 2, "width": 10, "height": 20}}},
        "transform": [[0, -1, 100], [1, 0, 50]],
        "content": [{"insert": "A"}, {"insert": "B"}],
    }
    layer = {"kind": "block", "id": "b", "source": source, "translation": {"content": "C"}}
    [block] = extract_page_blocks({"layers": [layer]})
    assert block == {"layer_id": "b", "text": "AB", "translation": "C",
                     "bounds": [78, 51, 98, 61], "angle": 90.0}
    source["transform"].append([1, 0, -5])
    assert extract_page_blocks(layer)[0]["bounds"] is None


def test_page_get_and_recursive_extract_page_blocks() -> None:
    with FakeKoharuMcpServer() as srv:
        client = KoharuMcpClient(mcp_url=srv.url)
        page = get_page(client, "p1")
        blocks = extract_page_blocks(page)

        assert [b["layer_id"] for b in blocks] == ["b1", "b2", "b3"]
        assert blocks[0] == {
            "layer_id": "b1",
            "text": "おはよう",
            "translation": "早安",
            "bounds": {"x": 10, "y": 20, "width": 100, "height": 40},
        }
        assert blocks[1]["text"] == "行くぞ"
        assert blocks[1]["translation"] == "出发吧"
        assert blocks[2]["text"] == "待って"
        assert blocks[2]["translation"] == ""

        layer = get_layer(client, "b1")
        assert layer["id"] == "b1"

        edit_res = apply_ops(client, "Fix typo", [{"op": "set_text", "layer": "b1", "text": "早上好"}])
        assert edit_res == {"applied": 1, "label": "Fix typo"}


# ── 5. Export Format Payload Construction & Validation ────────────────

def test_export_format_builders_and_export_pages(tmp_path: Path) -> None:
    assert build_export_format("png") == {"images": "png"}
    assert build_export_format("jpeg", quality=88) == {"images": {"jpeg": {"quality": 88}}}
    assert build_export_format("webp", quality=90) == {"images": {"webp": {"quality": 90}}}
    assert build_export_format("avif", quality=80) == {"images": {"avif": {"quality": 80}}}
    assert build_export_format("jxl", quality=92) == {"images": {"jxl": {"quality": 92}}}
    psd_fmt = build_export_format("psd")
    assert psd_fmt == {
        "psd": {"background": "Background", "cleanup": "Cleanup", "outline": "Outline"}
    }
    assert "translation" not in psd_fmt["psd"]
    assert build_export_format("cbz") == {"cbz": "png"}
    assert build_export_format("pdf") == "pdf"

    with pytest.raises(KoharuMcpError):
        build_export_format("bmp")
    with pytest.raises(KoharuMcpError):
        build_export_format("jpeg", quality=101)

    with FakeKoharuMcpServer() as srv:
        client = KoharuMcpClient(mcp_url=srv.url)
        out_dir = tmp_path / "exported_out"
        res = export_pages(client, out_dir, fmt="jpeg", pages=["p1"], quality=91)
        exported = res["exported"]
        assert exported["destination"] == str(out_dir.resolve())
        assert exported["pages"] == ["p1"]
        assert exported["format"] == {"images": {"jpeg": {"quality": 91}}}


# ── 6. View Base64 JPEG Decode & Magic Bytes Verification ─────────────

def test_view_decodes_base64_jpeg_and_writes_file(tmp_path: Path) -> None:
    with FakeKoharuMcpServer() as srv:
        client = KoharuMcpClient(mcp_url=srv.url)
        out_jpg = tmp_path / "previews" / "p1.jpg"
        info = save_page_preview(client, "p1", out_jpg, original=True, region=None)

        assert out_jpg.is_file()
        raw = out_jpg.read_bytes()
        assert raw.startswith(b"\xff\xd8\xff")
        assert info["bytes"] == len(_SAMPLE_JPEG_BYTES)
        assert info["width"] == 1
        assert info["height"] == 1
        assert info["original"] is True


# ── 7. Click CLI --json Subcommands ───────────────────────────────────

def test_click_cli_json_all_subcommands(tmp_path: Path) -> None:
    runner = CliRunner()
    with FakeKoharuMcpServer() as srv:
        base = ["--json", "--mcp-url", srv.url]

        res = runner.invoke(cli, [*base, "doctor"])
        assert res.exit_code == 0, res.output
        assert json.loads(res.output)["ok"] is True

        res = runner.invoke(cli, [*base, "project", "status"])
        assert res.exit_code == 0, res.output
        assert json.loads(res.output)["page_ids"] == ["p1", "p2"]

        img_file = tmp_path / "in.png"
        img_file.write_bytes(b"png")
        res = runner.invoke(cli, [*base, "project", "import", str(img_file)])
        assert res.exit_code == 0, res.output
        assert json.loads(res.output)["ok"] is True

        res = runner.invoke(cli, [*base, "page", "get", "p1"])
        assert res.exit_code == 0, res.output
        assert json.loads(res.output)["page"]["id"] == "p1"

        res = runner.invoke(cli, [*base, "page", "blocks", "p1"])
        assert res.exit_code == 0, res.output
        assert json.loads(res.output)["count"] == 3

        preview_path = tmp_path / "cli_preview.jpg"
        res = runner.invoke(cli, [*base, "page", "view", "p1", "--out", str(preview_path), "--original"])
        assert res.exit_code == 0, res.output
        assert json.loads(res.output)["bytes"] == len(_SAMPLE_JPEG_BYTES)
        assert preview_path.read_bytes().startswith(b"\xff\xd8\xff")

        res = runner.invoke(cli, [*base, "layer", "get", "b1"])
        assert res.exit_code == 0, res.output
        assert json.loads(res.output)["layer"]["id"] == "b1"

        res = runner.invoke(cli, [*base, "pipeline", "run", "--stages", "detect,recognize,inpaint,translate"])
        assert res.exit_code == 0, res.output
        run_out = json.loads(res.output)
        assert run_out["ok"] is True
        assert run_out["result"]["status"] == "done"

        res = runner.invoke(cli, [*base, "pipeline", "run", "--stages", "detect", "--target-pages", "p1", "--no-wait"])
        assert res.exit_code == 0, res.output
        assert json.loads(res.output)["waited"] is False

        res = runner.invoke(cli, [*base, "pipeline", "stop"])
        assert res.exit_code == 0, res.output
        assert json.loads(res.output)["result"]["stopped"] is True

        res = runner.invoke(cli, [*base, "pipeline", "unload"])
        assert res.exit_code == 0, res.output
        assert json.loads(res.output)["result"]["unloaded"] is True

        ops_json = json.dumps([{"op": "set_text", "layer": "b1", "text": "你好"}])
        res = runner.invoke(cli, [*base, "edit", "apply", "--label", "CLI edit", "--ops-json", ops_json])
        assert res.exit_code == 0, res.output
        assert json.loads(res.output)["ops_count"] == 1

        export_dest = tmp_path / "cli_export"
        res = runner.invoke(cli, [*base, "export", str(export_dest), "--format", "psd", "--pages", "p1,p2"])
        assert res.exit_code == 0, res.output
        exp_out = json.loads(res.output)
        assert exp_out["ok"] is True
        assert "psd" in exp_out["format"]

        # Dry-run should not require remote call.
        res = runner.invoke(cli, ["--json", "--dry-run", "export", str(export_dest), "--format", "pdf"])
        assert res.exit_code == 0, res.output
        dry_out = json.loads(res.output)
        assert dry_out["dry_run"] is True
        assert dry_out["arguments"]["format"] == "pdf"


def test_koharu_path_boxes_diagnostics_and_style_extraction(caplog: pytest.LogCaptureFixture) -> None:
    import logging

    page = {
        "id": "page_7",
        "size": {"width": 1000, "height": 1400},
        "layers": [
            {
                "id": "layer_svg",
                "kind": "block",
                "source": {
                    "content": [{"insert": "秘密の原文"}],
                    "frame": {"path": "M 10 20 L 110 20 L 110 80 L 10 80 Z"},
                    "transform": [[1, 0, 5], [0, 1, 10]],
                    "direction": "horizontal",
                    "style": {
                        "align": "start",
                        "chars": {"size": 18, "fill": [0, 0, 0]},
                    },
                },
                "translation": {
                    "content": "译文样式优先",
                    "direction": "vertical",
                    "style": {
                        "align": "center",
                        "chars": {
                            "size": 28.5,
                            "fill": [1.0, 0.0, 0.5],
                            "stroke": [255, 255, 255],
                            "stroke_width": 1.5,
                        },
                    },
                },
            },
            {
                "id": "layer_poly",
                "kind": "block",
                "source": {
                    "content": "ポリゴン",
                    "frame": {"polygon": [{"x": 20, "y": 30}, {"x": 120, "y": 30}, {"x": 120, "y": 90}]},
                },
                "translation": {"content": "多边形"},
            },
            {
                "id": "layer_nan",
                "kind": "block",
                "source": {
                    "content": "機密テキストNaN",
                    "frame": {"box": {"bounds": {"x": float("nan"), "y": 10, "width": 50, "height": 20}}},
                },
                "translation": {"content": "不可泄露译文NaN"},
            },
            {
                "id": "layer_oob",
                "kind": "block",
                "source": {
                    "content": "機密テキストOOB",
                    "frame": {"box": {"bounds": {"x": 1200, "y": 10, "width": 80, "height": 40}}},
                },
                "translation": {"content": "不可泄露译文OOB"},
            },
        ],
    }

    with caplog.at_level(logging.WARNING, logger="cli_anything.koharu.core.edit"):
        blocks = extract_page_blocks(page)

    assert len(blocks) == 4
    b0, b1, b2, b3 = blocks

    # SVG path + transform + translation style preferred over source
    assert b0["bounds"] == [15.0, 30.0, 115.0, 90.0]
    assert b0["page_size"] == [1000.0, 1400.0]
    assert b0["direction"] == "vertical"
    assert b0["font_size"] == 28.5
    assert b0["fg_color"] == [255, 0, 128]
    assert b0["bg_color"] == [255, 255, 255]
    assert b0["stroke_width"] == 1.5
    assert b0["alignment"] == "center"
    assert b0["angle"] == 0.0
    assert "bounds_issue" not in b0

    # Polygon box
    assert b1["bounds"] == [20.0, 30.0, 120.0, 90.0]
    assert "bounds_issue" not in b1

    # Non-finite box rejected without fabricating full-page bounds and without dropping translation
    assert b2["bounds"] is None
    assert b2["translation"] == "不可泄露译文NaN"
    assert b2["bounds_issue"] == "missing_or_invalid"

    # Out-of-bounds box flagged without dropping translation
    assert b3["translation"] == "不可泄露译文OOB"
    assert b3["bounds_issue"] == "out_of_bounds"

    # Sanitized warnings: must include page/layer/field_type and NEVER manga text/translation
    log_text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "page_7" in log_text
    assert "layer_nan" in log_text
    assert "layer_oob" in log_text
    assert "機密テキスト" not in log_text
    assert "不可泄露译文" not in log_text

