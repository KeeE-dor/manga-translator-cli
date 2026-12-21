from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from cli_anything.manga_translator.core.project import (
    create_project,
)


def _write_dummy_image(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    return path


def _write_page_json(
    img_path: Path,
    regions: list[dict[str, Any]],
    *,
    mask_raw: str = "BASE64_MASK_DATA",
    paint_overlay: str = "PAINT_LAYER",
    paste_overlays: list[dict[str, Any]] | None = None,
    skip_font_scaling: bool = True,
) -> Path:
    json_path = img_path.parent / "manga_translator_work" / "json" / f"{img_path.stem}_translations.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        str(img_path.resolve()): {
            "regions": regions,
            "mask_raw": mask_raw,
            "mask_is_refined": True,
            "paint_overlay": paint_overlay,
            "stamp_overlay": "STAMP_LAYER",
            "paste_overlays": paste_overlays if paste_overlays is not None else [{"id": "ov1"}],
            "skip_font_scaling": skip_font_scaling,
            "skip_text_replacements": True,
        }
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return json_path


def _make_two_page_workspace(tmp_path: Path) -> tuple[dict[str, Any], Path, Path, Path, Path]:
    ch_dir = tmp_path / "ch01"
    p0 = _write_dummy_image(ch_dir / "1.png")
    p1 = _write_dummy_image(ch_dir / "2.png")
    j0 = _write_page_json(
        p0,
        [
            {"text": "おはよう", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]},
            {"text": "…！？", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]},
            {"text": "一行目\n二行目", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]},
        ],
    )
    j1 = _write_page_json(
        p1,
        [
            {"text": "おはよう", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]},
            {"text": "行くぞ", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]},
        ],
    )
    proj = create_project([str(ch_dir)], profile="default")
    return proj, p0, p1, j0, j1
class _FakeWorker:
    def __init__(self, events: list[tuple[str, int, float]], p0_entered_gl: threading.Event, p1_extracted: threading.Event, pages: list[dict[str, Any]]) -> None:
        self._events = events
        self._p0_entered_gl = p0_entered_gl
        self._p1_extracted = p1_extracted
        self._pages = pages

    def __enter__(self) -> "_FakeWorker":
        return self

    def __exit__(self, *args: Any) -> None:
        pass

    def run_stage(self, stage: str, image_paths: list[str], **kwargs: Any) -> dict[str, Any]:
        img = Path(image_paths[0])
        pidx = 0 if img.stem == "1" else 1
        t = threading.Event()
        import time as _t
        self._events.append((f"{stage}_start", pidx, _t.monotonic()))
        if stage == "extract":
            if pidx == 0:
                # Wait briefly or proceed; p0 goes to GL.
                pass
            else:
                # Ensure p0 is already in GL before p1 finishes extracting.
                self._p0_entered_gl.wait(timeout=2.0)
            jp = _write_page_json(
                img,
                [{"text": f"台詞_{pidx}", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}],
            )
            self._pages[pidx]["json_path"] = str(jp)
            if pidx == 1:
                self._p1_extracted.set()
            self._events.append((f"{stage}_end", pidx, _t.monotonic()))
            return {"ok": True, "items": [{"json_path": str(jp)}]}
        if stage == "inpaint":
            self._events.append((f"{stage}_end", pidx, _t.monotonic()))
            return {"ok": True, "items": [{"inpainted_path": str(img)}]}
        if stage == "render":
            out_dir = img.parent / "Chinese"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{img.stem}.png"
            out_file.write_bytes(b"PNG")
            self._events.append((f"{stage}_end", pidx, _t.monotonic()))
            return {"ok": True, "items": [{"output_path": str(out_file)}]}
        return {"ok": True, "items": []}
def _start_fake_koharu_mcp_server(state: dict[str, Any]) -> tuple[Any, Any, int]:
    """Spin up a lightweight local Streamable HTTP fake Koharu MCP server driven by ``state``."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    run_counter = {"n": 0}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Mcp-Session-Id", "sess-phase-c-test")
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

        def _tool_err(self, req_id: Any, message: str) -> None:
            self._send_json(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": message}],
                        "isError": True,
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
                            "serverInfo": {"name": "koharu-fake", "version": "0.127.2"},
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
                                for n in ("get_project", "get_page", "import", "run", "wait", "export", "edit")
                            ]
                        },
                    }
                )
                return
            if method == "tools/call":
                params = body.get("params") or {}
                name = params.get("name")
                args = params.get("arguments") or {}
                if not state.get("project_open", True):
                    self._tool_err(req_id, "no project is open")
                    return
                if name == "get_project":
                    self._tool_ok(req_id, {"pages": list(state.get("pages") or [])})
                    return
                if name == "get_page":
                    pid = args.get("page")
                    for pg in state.get("pages") or []:
                        if isinstance(pg, dict) and pg.get("id") == pid:
                            self._tool_ok(req_id, pg)
                            return
                    self._tool_ok(req_id, {"id": pid, "layers": []})
                    return
                if name == "import":
                    created = []
                    for p in args.get("paths") or []:
                        pid = f"page_{len(state.setdefault('pages', [])) + 1}"
                        state["pages"].append({"id": pid, "name": Path(p).stem, "path": p})
                        created.append({"kind": "page", "id": pid})
                    self._tool_ok(req_id, {"created": created})
                    return
                if name == "run":
                    run_counter["n"] += 1
                    self._tool_ok(req_id, {"run": run_counter["n"]})
                    return
                if name == "wait":
                    self._tool_ok(
                        req_id,
                        {"events": [{"kind": "ended", "run": args.get("run"), "outcome": {"kind": "done"}}]},
                    )
                    return
                if name == "export":
                    self._tool_ok(req_id, {"ok": True, "destination": args.get("destination")})
                    return
                self._tool_ok(req_id, {"ok": True})
                return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, port
