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
