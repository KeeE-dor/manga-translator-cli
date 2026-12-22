import asyncio
import base64
import io
import time

import pytest
from PIL import Image
from cli_anything.manga_translator.translators.cdp.image_result import best_image, WebCdpError


def test_best_image(tmp_path):
    guide = tmp_path / "page.png"
    Image.new("RGB", (800, 1200)).save(guide)

    def url(size):
        buf = io.BytesIO()
        Image.new("RGB", size).save(buf, "PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    state = {"src": url((400, 600)), "urls": [url((1500, 900)), url((800, 1200))]}
    raw, info = asyncio.run(best_image(None, state, guide, time.monotonic()+10))
    assert info["pixels"] == [800, 1200] and not info["below_guide"]
    assert raw == guide.read_bytes()
    with pytest.raises(WebCdpError):
        asyncio.run(best_image(None, {"src": "data:image/png;base64,AAAA"}, guide, time.monotonic()+10))
