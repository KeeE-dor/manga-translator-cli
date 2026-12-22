"""Read image variants through the browser without exporting login cookies."""
import asyncio
import base64
import io
import json
import time

from .profiles import WebCdpError


async def _read(cdp, url, timeout):
    if url.startswith("data:image/"):
        return base64.b64decode(url.split(",", 1)[1], validate=True)
    if not url.startswith(("https://", "blob:")):
        return None
    script = """(async url => {
        try {
            const response = await fetch(url, {signal: AbortSignal.timeout(8000)});
            if (!response.ok) return null;
            const blob = await response.blob();
            if (blob.size > 32000000) return null;
            return await new Promise(resolve => {
                const reader = new FileReader();
                reader.onload = () => resolve(reader.result.split(",")[1]);
                reader.onerror = () => resolve(null);
                reader.readAsDataURL(blob);
            });
        } catch { return null; }
    })(""" + json.dumps(url) + ")"
    encoded = await cdp.eval_js(script, await_promise=True, timeout=timeout)
    if not encoded:
        # Chrome can serve already-loaded cross-origin image resources.
        tree = await cdp.send("Page.getResourceTree", timeout=timeout)
        frame = tree["frameTree"]["frame"]["id"]
        resource = await cdp.send("Page.getResourceContent", {"frameId": frame, "url": url}, timeout=timeout)
        encoded = resource.get("content") if resource.get("base64Encoded") else None
    return base64.b64decode(encoded, validate=True) if encoded else None


def _size(data):
    from PIL import Image
    with Image.open(io.BytesIO(data)) as image:
        image.verify()
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return image.size


async def best_image(cdp, state, guide, deadline):
    from PIL import Image
    with Image.open(guide) as image:
        gw, gh = image.size
    displayed = state.get("dataUrl") or state.get("src")
    urls = dict.fromkeys([displayed, *(state.get("urls") or [])])
    best = None
    for url in urls:
        if not url or time.monotonic() >= deadline:
            continue
        try:
            data = await _read(cdp, url, min(12, max(1, deadline - time.monotonic())))
            if not data:
                continue
            w, h = await asyncio.to_thread(_size, data)
        except (OSError, ValueError, KeyError, IndexError, WebCdpError, asyncio.TimeoutError):
            continue
        if min(w, h) < min(200, gw, gh) or abs(w * gh / (h * gw) - 1) > 0.25:
            continue
        if best is None or w*h > best[0]:
            best = w*h, data, {"pixels": [w,h], "guide_pixels": [gw,gh],
                               "below_guide": w < gw or h < gh, "higher_resolution_variant": url != displayed}
    if best is None:
        raise WebCdpError("No decodable image matching guide geometry.", error="cdp_image_invalid")
    return best[1], best[2]
