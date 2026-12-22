"""Unit tests for the white-guide Gemini image roundtrip engine (Folirina MIT algorithm)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image

from cli_anything.manga_translator.cli import cli
from cli_anything.manga_translator.engines.registry import get_engine, list_engines
from cli_anything.manga_translator.engines.roundtrip.composite import (
    align_returned_image,
    composite_direct_patches,
    match_returned_files,
)
from cli_anything.manga_translator.engines.roundtrip.guide import (
    DEFAULT_ROUNDTRIP_PROMPT,
    build_guide_image,
)


def _make_textured_manga_page(width: int = 480, height: int = 640) -> tuple[np.ndarray, dict[str, Any]]:
    """Build a synthetic HD manga page with rich SIFT texture and a crisp white speech bubble."""
    rng = np.random.default_rng(42)
    img = np.full((height, width, 3), 210, dtype=np.uint8)

    # Rich geometric & halftone-like artwork features outside the bubble for SIFT matching
    for y in range(20, height - 20, 32):
        for x in range(20, width - 20, 32):
            c = int((x * 7 + y * 13) % 160)
            cv2.rectangle(img, (x, y), (x + 14, y + 14), (c, (c + 50) % 200, (c + 100) % 200), -1)
            cv2.line(img, (x, y + 16), (x + 22, y + 4), (30, 30, 30), 1)
    # Add fine deterministic noise texture so SIFT finds abundant keypoints
    noise = rng.integers(-18, 19, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # White speech bubble with black border and fake Japanese text strokes inside
    bx1, by1, bx2, by2 = 150, 180, 330, 320
    cv2.rectangle(img, (bx1 - 6, by1 - 6), (bx2 + 6, by2 + 6), (25, 25, 25), 3)
    cv2.rectangle(img, (bx1 - 3, by1 - 3), (bx2 + 3, by2 + 3), (252, 252, 252), -1)
    # Fake original text lines inside bubble (dark strokes)
    cv2.line(img, (185, 220), (295, 220), (20, 20, 20), 4)
    cv2.line(img, (195, 255), (285, 255), (20, 20, 20), 4)
    cv2.line(img, (210, 290), (270, 290), (20, 20, 20), 4)

    region = {
        "id": 0,
        "bbox_xyxy": [bx1, by1, bx2, by2],
        "open_text": False,
    }
    return img, region


def test_roundtrip_guide_generation_and_red_corners() -> None:
    """White guide copies only context boxes, keeps rest pure white, and puts red L-corners outside coverage."""
    assert "roundtrip" in list_engines()
    assert get_engine("roundtrip").capabilities().supports_image_roundtrip is True

    h, w = 360, 320
    src = np.full((h, w, 3), 120, dtype=np.uint8)
    # Region 1: enclosed bubble
    r_bubble = {"id": 0, "bbox_xyxy": [40, 40, 120, 100], "open_text": False}
    # Region 2: open floating text on textured background
    r_open = {"id": 1, "bbox_xyxy": [180, 200, 260, 260], "open_text": True}

    guide, coverage, manifest, prompt = build_guide_image(src, [r_bubble, r_open])
    assert guide.shape == src.shape
    assert prompt.startswith(DEFAULT_ROUNDTRIP_PROMPT)
    assert len(manifest["regions"]) == 2

    # Uncovered area far from regions must be pure white (255, 255, 255)
    assert tuple(int(v) for v in guide[5, 5]) == (255, 255, 255)
    assert tuple(int(v) for v in guide[h - 5, w - 5]) == (255, 255, 255)

    # Original pixels inside coverage must remain intact (never overwritten by red corners)
    assert np.array_equal(guide[coverage], src[coverage])

    # Red L-corner pixels (238, 28, 39) must exist strictly outside coverage near the open text region
    red_mask = (guide[:, :, 0] == 238) & (guide[:, :, 1] == 28) & (guide[:, :, 2] == 39)
    assert int(np.count_nonzero(red_mask)) > 0
    assert int(np.count_nonzero(red_mask & coverage)) == 0


def test_roundtrip_filename_matching(tmp_path: Path) -> None:
    """Strict 1-to-1 matching supports exact stem, Chrome (1), localized suffixes, unique numbers, and rejects ambiguity."""
    origs = [
        tmp_path / "page_001.png",
        tmp_path / "page_002.png",
        tmp_path / "page_003.png",
        tmp_path / "page_004.png",
        tmp_path / "page_005.png",
    ]
    for p in origs:
        p.write_bytes(b"orig")

    ret_dir = tmp_path / "ret"
    ret_dir.mkdir()
    r1 = ret_dir / "page_001.png"  # exact stem
    r2 = ret_dir / "page_002 (1).png"  # Chrome duplicate suffix
    r3 = ret_dir / "page_003_translated.png"  # _translated suffix
    r4 = ret_dir / "page_004_中文.png"  # _中文 suffix
    r5 = ret_dir / "gemini_out_5.png"  # unique numeric index
    for p in (r1, r2, r3, r4, r5):
        p.write_bytes(b"ret")

    mapping = match_returned_files([r1, r2, r3, r4, r5], origs)
    assert mapping["page_001"] == r1
    assert mapping["page_002"] == r2
    assert mapping["page_003"] == r3
    assert mapping["page_004"] == r4
    assert mapping["page_005"] == r5

    # Ambiguous duplicates (two candidates claiming page_002) must NOT be silently mis-matched
    amb_dir = tmp_path / "amb"
    amb_dir.mkdir()
    a1 = amb_dir / "page_002_zh.png"
    a2 = amb_dir / "page_002_回传.png"
    a1.write_bytes(b"a1")
    a2.write_bytes(b"a2")
    amb_map = match_returned_files([a1, a2], [origs[1]])
    assert "page_002" not in amb_map


def test_roundtrip_sift_align_and_direct_composite_lossless() -> None:
    """SIFT aligns 0.85x translated return within 1.5px, composites bubble cleanly, keeps artwork 100% lossless."""
    src, region = _make_textured_manga_page(480, 640)
    bx1, by1, bx2, by2 = region["bbox_xyxy"]

    # Build simulated Gemini returned image: same artwork + translated text in bubble, scaled to 0.85x
    translated_full = src.copy()
    cv2.rectangle(translated_full, (bx1, by1), (bx2, by2), (248, 248, 248), -1)
    # Draw distinct blue translated glyph marker inside bubble
    cv2.rectangle(translated_full, (205, 230), (275, 270), (20, 60, 210), -1)

    scaled_w = int(round(src.shape[1] * 0.85))
    scaled_h = int(round(src.shape[0] * 0.85))
    returned_small = cv2.resize(translated_full, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)

    aligned, meta = align_returned_image(src, returned_small, [region])
    assert meta["mode"] == "sift_affine"
    assert float(meta["median_px"]) < 1.5

    composited = composite_direct_patches(src, aligned, [region], feather_px=3)
    assert composited.shape == src.shape

    # Outside bbox_xyxy must be 100% pixel-identical to original HD artwork
    outside_mask = np.ones(src.shape[:2], dtype=bool)
    outside_mask[by1:by2, bx1:bx2] = False
    assert np.array_equal(composited[outside_mask], src[outside_mask])

    # Inside bubble center must contain the translated blue patch (not original dark lines)
    center_rgb = composited[250, 240]
    assert int(center_rgb[2]) > 150 and int(center_rgb[0]) < 80

    # Featureless flat image should gracefully fall back to resize_fallback (within <= 2% AR diff)
    flat_src = np.full((300, 200, 3), 240, dtype=np.uint8)
    flat_ret = np.full((270, 180, 3), 240, dtype=np.uint8)
    _aligned_flat, flat_meta = align_returned_image(flat_src, flat_ret, [{"bbox_xyxy": [20, 20, 80, 80]}])
    assert flat_meta["mode"] == "resize_fallback"

    # Aspect ratio mismatch > 8% must raise ValueError
    wrong_ar = np.full((300, 400, 3), 240, dtype=np.uint8)
    with pytest.raises(ValueError, match="Aspect ratio mismatch"):
        align_returned_image(flat_src, wrong_ar, [{"bbox_xyxy": [20, 20, 80, 80]}])


def test_roundtrip_pipeline_cdp_mock_and_manual_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Mock CDP WebSocket + full pipeline run (--via cdp with resume cache, --via manual, --via api rejection) + roundtrip CLI."""
    import websockets

    manga_dir = tmp_path / "ch01"
    manga_dir.mkdir()
    src, region = _make_textured_manga_page(480, 640)
    page_path = manga_dir / "001.png"
    Image.fromarray(src, mode="RGB").save(page_path)

    # Prepare MTU-format detection JSON so detect_regions_auto works offline with zero GPU
    json_dir = manga_dir / "manga_translator_work" / "json"
    json_dir.mkdir(parents=True)
    bx1, by1, bx2, by2 = region["bbox_xyxy"]
    mtu_json = {
        str(page_path): {
            "regions": [
                {
                    "lines": [[[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]]],
                    "text": "テスト",
                }
            ]
        }
    }
    (json_dir / "001_translations.json").write_text(json.dumps(mtu_json), encoding="utf-8")

    # Prepare the simulated translated image that our mock CDP server will return as data:image/png;base64,...
    translated_full = src.copy()
    cv2.rectangle(translated_full, (bx1, by1), (bx2, by2), (250, 250, 250), -1)
    cv2.rectangle(translated_full, (205, 230), (275, 270), (20, 60, 210), -1)
    buf = io.BytesIO()
    Image.fromarray(translated_full, mode="RGB").save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    ws_calls = {"uploaded_files": [], "inserted_prompts": [], "poll_count": 0}
    server_info: dict[str, Any] = {}
    ready_evt = threading.Event()
    stop_loop_ref: dict[str, Any] = {}

    async def _mock_cdp_handler(websocket: Any) -> None:
        async for raw_msg in websocket:
            req = json.loads(raw_msg)
            req_id = req.get("id")
            method = req.get("method")
            params = req.get("params") or {}
            res_payload: dict[str, Any] = {}
            if method in {"Page.enable", "Runtime.enable", "DOM.enable", "Page.navigate"}:
                res_payload = {}
            elif method == "DOM.getDocument":
                res_payload = {"root": {"nodeId": 1}}
            elif method == "DOM.querySelector":
                res_payload = {"nodeId": 42}
            elif method == "DOM.setFileInputFiles":
                ws_calls["uploaded_files"].append(params.get("files"))
                res_payload = {}
            elif method == "Input.insertText":
                ws_calls["inserted_prompts"].append(params.get("text"))
                res_payload = {}
            elif method == "Runtime.evaluate":
                expr = str(params.get("expression") or "")
                if expr == "location.href":
                    val: Any = "https://gemini.google.com/app/mock"
                elif "beforeSet" in expr:
                    ws_calls["poll_count"] += 1
                    val = {
                        "ready": True,
                        "busy": False,
                        "dataUrl": data_url,
                        "width": 480,
                        "height": 640,
                        "lastText": "",
                    }
                elif "return srcs" in expr or "Array.from(document.querySelectorAll('img'))" in expr:
                    val = []
                else:
                    val = True
                res_payload = {"result": {"type": "object", "value": val}}
            await websocket.send(json.dumps({"id": req_id, "result": res_payload}))

    def _run_ws_server() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        stop_future = loop.create_future()
        stop_loop_ref["loop"] = loop
        stop_loop_ref["stop"] = stop_future

        async def _serve() -> None:
            async with websockets.serve(_mock_cdp_handler, "127.0.0.1", 0) as srv:
                port = srv.sockets[0].getsockname()[1]
                server_info["ws_url"] = f"ws://127.0.0.1:{port}/devtools/page/mock"
                ready_evt.set()
                await stop_future

        loop.run_until_complete(_serve())
        loop.close()

    t = threading.Thread(target=_run_ws_server, daemon=True)
    t.start()
    assert ready_evt.wait(timeout=5.0)

    try:
        from cli_anything.manga_translator.translators.cdp import protocol as cdp_proto

        monkeypatch.setattr(
            cdp_proto.CdpRoute,
            "select",
            lambda self, endpoint, site="gemini": (
                "gemini",
                {"id": "mock-tab", "webSocketDebuggerUrl": server_info["ws_url"]},
                False,
            ),
        )
        monkeypatch.setattr(cdp_proto, "_LAST_CDP_FINISH_TS", 0.0)

        runner = CliRunner()

        # 1) Full automated pipeline run (--engine roundtrip --via cdp)
        res_cdp = runner.invoke(
            cli,
            [
                "--json",
                "pipeline",
                "run",
                str(manga_dir),
                "--engine",
                "roundtrip",
                "--via",
                "cdp",
                "--cdp-site",
                "gemini",
                "--preset",
                "chinese_png",
            ],
        )
        assert res_cdp.exit_code == 0, res_cdp.output
        payload_cdp = json.loads(res_cdp.output)
        assert payload_cdp["ok"] is True, payload_cdp
        assert payload_cdp["engine"] == "roundtrip"
        assert payload_cdp["via"] == "cdp"
        assert payload_cdp["applied"] == 1
        assert payload_cdp["generated_pages"] == ["001"]
        assert len(ws_calls["uploaded_files"]) == 1
        assert (manga_dir / "Chinese" / "001.png").is_file()

        # 2) Rerun with --no-overwrite should reuse 02_returned/001.png cache without hitting CDP again
        res_cached = runner.invoke(
            cli,
            [
                "--json",
                "pipeline",
                "run",
                str(manga_dir),
                "--engine",
                "roundtrip",
                "--via",
                "cdp",
                "--cdp-site",
                "gemini",
                "--no-overwrite",
            ],
        )
        assert res_cached.exit_code == 0, res_cached.output
        payload_cached = json.loads(res_cached.output)
        assert payload_cached["ok"] is True
        assert payload_cached["cached_pages"] == ["001"]
        assert payload_cached["generated_pages"] == []
        assert len(ws_calls["uploaded_files"]) == 1

        # 3) --engine roundtrip --via manual exports guides and returns awaiting_manual_returns
        res_manual = runner.invoke(
            cli,
            [
                "--json",
                "pipeline",
                "run",
                str(manga_dir),
                "--engine",
                "roundtrip",
                "--via",
                "manual",
            ],
        )
        assert res_manual.exit_code == 0, res_manual.output
        payload_manual = json.loads(res_manual.output)
        assert payload_manual["ok"] is True
        assert payload_manual["status"] == "awaiting_manual_returns"
        assert Path(payload_manual["prompt_file"]).is_file()

        # 4) --engine roundtrip --via api must be rejected clearly
        res_bad = runner.invoke(
            cli,
            [
                "--json",
                "pipeline",
                "run",
                str(manga_dir),
                "--engine",
                "roundtrip",
                "--via",
                "api",
            ],
        )
        assert res_bad.exit_code != 0
        assert "cdp" in res_bad.output.lower() and "manual" in res_bad.output.lower()

        # 5) Standalone CLI: roundtrip export + roundtrip apply
        res_exp = runner.invoke(
            cli,
            ["--json", "roundtrip", "export", str(manga_dir), "--detector", "mtu"],
        )
        assert res_exp.exit_code == 0, res_exp.output
        exp_data = json.loads(res_exp.output)
        assert exp_data["ok"] is True and exp_data["exported"] == 1

        out_custom = tmp_path / "custom_out"
        res_app = runner.invoke(
            cli,
            [
                "--json",
                "roundtrip",
                "apply",
                str(manga_dir),
                "--returned-dir",
                str(manga_dir / "manga_translator_work" / "roundtrip" / "02_returned"),
                "--output-dir",
                str(out_custom),
                "--detector",
                "mtu",
            ],
        )
        assert res_app.exit_code == 0, res_app.output
        app_data = json.loads(res_app.output)
        assert app_data["ok"] is True and app_data["applied"] == 1
        assert (out_custom / "001.png").is_file()
    finally:
        loop = stop_loop_ref.get("loop")
        stop_fut = stop_loop_ref.get("stop")
        if loop is not None and stop_fut is not None:
            loop.call_soon_threadsafe(stop_fut.set_result, None)
        t.join(timeout=3.0)
