import asyncio
import base64
import io
import time

import pytest
from PIL import Image
from cli_anything.manga_translator.translators.cdp.image_result import (
    best_image,
    WebCdpError,
)


def test_best_image(tmp_path):
    guide = tmp_path / "page.png"
    Image.new("RGB", (800, 1200)).save(guide)

    def url(size):
        buf = io.BytesIO()
        Image.new("RGB", size).save(buf, "PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    state = {"src": url((400, 600)), "urls": [url((1500, 900)), url((800, 1200))]}
    raw, info = asyncio.run(best_image(None, state, guide, time.monotonic() + 10))
    assert info["pixels"] == [800, 1200] and not info["below_guide"]
    assert raw == guide.read_bytes()
    with pytest.raises(WebCdpError):
        asyncio.run(
            best_image(
                None,
                {"src": "data:image/png;base64,AAAA"},
                guide,
                time.monotonic() + 10,
            )
        )


def test_roundtrip_group_and_margin():
    import numpy as np
    from cli_anything.manga_translator.engines.roundtrip.guide import build_guide_image

    src = np.full((1200, 800, 3), 255, np.uint8)
    src[200:300, 200:290] = 100
    regions = [
        {"id": i, "bbox_xyxy": box, "open_text": True}
        for i, box in enumerate(
            [[200, 200, 290, 300], [210, 209, 295, 302], [382, 1140, 400, 1156]]
        )
    ]
    guide, coverage, meta, _ = build_guide_image(src, regions)
    assert np.array_equal(guide[coverage], src[coverage])
    assert meta["marker_groups"] == [0]
    assert meta["regions"][1]["marker_group"] == 0
    assert meta["regions"][2]["guide_kind"] == "margin"
    assert meta["regions"][2]["red_corners_drawn"] == 0


def test_roundtrip_per_page_prompt(tmp_path, monkeypatch):
    from cli_anything.manga_translator.engines.roundtrip import engine
    from pathlib import Path

    def detect(path, **kwargs):
        x = int(path.stem) * 100
        return [{"bbox_xyxy": [x, 100, x + 50, 180], "open_text": True}], "mtu"

    monkeypatch.setattr(engine, "detect_regions_auto", detect)
    paths = [tmp_path / f"{i}.png" for i in (1, 2)]
    for path in paths:
        Image.new("RGB", (500, 600)).save(path)
    backend = engine.RoundtripEngine()
    pages = backend.export_guides(paths, tmp_path)["pages"]
    prompts = [Path(p["prompt_file"]).read_text(encoding="utf8") for p in pages]
    assert "25.0%" in prompts[0] and "45.0%" in prompts[1]
    assert "45.0%" not in prompts[0] and "25.0%" not in prompts[1]
    custom = backend.export_guides(paths, tmp_path, prompt="custom")["pages"]
    assert all(Path(p["prompt_file"]).read_text().strip() == "custom" for p in custom)


@pytest.mark.parametrize("url,code", [
    ("https://accounts.google.com/ServiceLogin", "cdp_login_required"),
    ("https://gemini.google.com/image", "cdp_input_not_ready"),
])
def test_roundtrip_input_timeout(url, code):
    from cli_anything.manga_translator.translators.cdp.protocol import _raise_image_input_error
    with pytest.raises(WebCdpError) as exc:
        _raise_image_input_error("gemini", url)
    assert exc.value.error == code


@pytest.mark.parametrize("context", [[0,0,30,60], [30,10,60,50], [0,30,60,90], [-10,0,90,30]])
def test_roundtrip_partial_context_preserves_text(context):
    import numpy as np
    from cli_anything.manga_translator.engines.roundtrip.composite import composite_direct_patches
    src = np.full((100,100,3), 255, np.uint8)
    returned = src.copy()
    returned[20:40,20:40] = 0
    region = {"bbox_xyxy":[20,20,40,40], "context_bbox_xyxy":context}
    out = composite_direct_patches(src, returned, [region])
    assert (out[23:37,23:37] < 200).all()


def test_roundtrip_white_bubble_expands_inside_border():
    import numpy as np
    from cli_anything.manga_translator.engines.roundtrip.composite import composite_direct_patches
    src = np.zeros((100,100,3), np.uint8)
    src[10:70,10:70] = 255
    returned = np.full_like(src, 255)
    returned[25:50,25:35] = 0
    region = {"bbox_xyxy":[20,20,40,40], "context_bbox_xyxy":[0,0,90,90]}
    out = composite_direct_patches(src, returned, [region])
    assert out[45,30,0] < 100 and np.array_equal(src[70:], out[70:])
