"""Export format builder and page export helper for Koharu MCP."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

from cli_anything.koharu.core.mcp_client import KoharuMcpClient, KoharuMcpError

SUPPORTED_EXPORT_FORMATS: tuple[str, ...] = (
    "png",
    "jpeg",
    "webp",
    "avif",
    "jxl",
    "psd",
    "cbz",
    "pdf",
)


def build_export_format(fmt: str, quality: int = 95) -> str | dict[str, Any]:
    """Build the exact Koharu 0.127.2 ``export.format`` payload."""
    normalized = (fmt or "").strip().lower()
    if normalized == "jpg":
        normalized = "jpeg"

    try:
        qual = int(quality)
    except (TypeError, ValueError) as exc:
        raise KoharuMcpError(
            f"Invalid quality value '{quality}': expected integer between 1 and 100.",
            error="invalid_quality",
            exit_code=2,
        ) from exc
    if not (1 <= qual <= 100):
        raise KoharuMcpError(
            f"Quality must be between 1 and 100, got {qual}.",
            error="invalid_quality",
            exit_code=2,
            details={"quality": qual},
        )

    if normalized == "png":
        return {"images": "png"}
    if normalized in {"jpeg", "webp", "avif", "jxl"}:
        return {"images": {normalized: {"quality": qual}}}
    if normalized == "psd":
        return {
            "psd": {
                "background": "Background",
                "cleanup": "Cleanup",
                "translation": "Translation",
            }
        }
    if normalized == "cbz":
        return {"cbz": "png"}
    if normalized == "pdf":
        return "pdf"

    raise KoharuMcpError(
        f"Unsupported export format '{fmt}'. Supported: {', '.join(SUPPORTED_EXPORT_FORMATS)}.",
        error="invalid_format",
        exit_code=2,
        details={"format": fmt, "supported": list(SUPPORTED_EXPORT_FORMATS)},
    )


def export_pages(
    client: KoharuMcpClient,
    destination: str | Path,
    fmt: str = "png",
    pages: Optional[Sequence[Any]] = None,
    quality: int = 95,
) -> Any:
    """Export rendered Koharu pages to an absolute destination path via ``export``."""
    raw_dest = str(destination).strip() if destination is not None else ""
    if not raw_dest:
        raise KoharuMcpError(
            "Export destination path must not be empty.",
            error="invalid_path",
            exit_code=2,
        )
    abs_dest = Path(raw_dest).expanduser().resolve()
    if not abs_dest.is_absolute():
        raise KoharuMcpError(
            f"Export destination could not be resolved to an absolute path: {destination}",
            error="invalid_path",
            exit_code=2,
        )

    format_payload = build_export_format(fmt, quality=quality)
    payload = {
        "destination": str(abs_dest),
        "pages": list(pages) if pages is not None else None,
        "format": format_payload,
    }
    return client.call_tool("export", payload)
