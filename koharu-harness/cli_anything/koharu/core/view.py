"""Page preview rendering and JPEG decoding helper for Koharu MCP."""

from __future__ import annotations

import base64
import binascii
import struct
from pathlib import Path
from typing import Any, Optional

from cli_anything.koharu.core.mcp_client import KoharuMcpClient, KoharuMcpError

_REGION_KEYS = {"x", "y", "width", "height"}


def _parse_jpeg_dimensions(data: bytes) -> tuple[Optional[int], Optional[int]]:
    """Parse (width, height) from JPEG SOF markers using pure Python."""
    if len(data) < 4 or not data.startswith(b"\xff\xd8"):
        return None, None
    idx = 2
    size = len(data)
    while idx + 1 < size:
        if data[idx] != 0xFF:
            idx += 1
            continue
        while idx < size and data[idx] == 0xFF:
            idx += 1
        if idx >= size:
            break
        marker = data[idx]
        idx += 1
        if marker in {0xD8, 0xD9, 0x01} or (0xD0 <= marker <= 0xD7):
            continue
        if idx + 2 > size:
            break
        seg_len = struct.unpack(">H", data[idx : idx + 2])[0]
        if seg_len < 2 or idx + seg_len > size:
            break
        if marker in {
            0xC0, 0xC1, 0xC2, 0xC3,
            0xC5, 0xC6, 0xC7,
            0xC9, 0xCA, 0xCB,
            0xCD, 0xCE, 0xCF,
        } and seg_len >= 7:
            height, width = struct.unpack(">HH", data[idx + 3 : idx + 7])
            return int(width), int(height)
        idx += seg_len
    return None, None


def _normalize_region(region: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    if region is None:
        return None
    if not isinstance(region, dict) or set(region.keys()) != _REGION_KEYS:
        raise KoharuMcpError(
            "View region must be a dict with exact keys: x, y, width, height.",
            error="invalid_region",
            exit_code=2,
            details={"region": region},
        )
    return {
        "x": region["x"],
        "y": region["y"],
        "width": region["width"],
        "height": region["height"],
    }


def _extract_image_base64(result: Any) -> tuple[str, str]:
    """Extract (base64_str, mime_type) from a ``view`` tool result."""
    if isinstance(result, dict):
        if isinstance(result.get("data"), str) and result["data"].strip():
            return result["data"].strip(), str(result.get("mimeType") or "image/jpeg")
        content = result.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "image" and block.get("data"):
                    return str(block["data"]).strip(), str(block.get("mimeType") or "image/jpeg")
    if isinstance(result, str) and result.strip():
        return result.strip(), "image/jpeg"
    raise KoharuMcpError(
        "Koharu 'view' tool returned no image data.",
        error="missing_image_data",
        exit_code=1,
        details={"result_type": type(result).__name__},
    )


def save_page_preview(
    client: KoharuMcpClient,
    page_id: Any,
    out_path: str | Path,
    original: bool = False,
    region: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Fetch a page preview via ``view``, decode base64 JPEG bytes, and save to disk."""
    norm_region = _normalize_region(region)
    result = client.call_tool(
        "view",
        {
            "page": page_id,
            "original": bool(original),
            "region": norm_region,
        },
    )
    b64_data, mime_type = _extract_image_base64(result)
    try:
        raw_bytes = base64.b64decode(b64_data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise KoharuMcpError(
            f"Failed to decode base64 image from Koharu 'view': {exc}",
            error="invalid_image_base64",
            exit_code=1,
        ) from exc

    if not raw_bytes:
        raise KoharuMcpError(
            "Decoded preview image is empty.",
            error="empty_image_data",
            exit_code=1,
        )

    dest = Path(str(out_path)).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw_bytes)

    width, height = _parse_jpeg_dimensions(raw_bytes)
    return {
        "page": page_id,
        "original": bool(original),
        "region": norm_region,
        "out_path": str(dest),
        "mime_type": mime_type,
        "bytes": len(raw_bytes),
        "width": width,
        "height": height,
    }
