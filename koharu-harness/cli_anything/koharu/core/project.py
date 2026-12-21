"""Project inspection and page import helpers for Koharu MCP."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from cli_anything.koharu.core.mcp_client import KoharuMcpClient, KoharuMcpError


def get_project(client: KoharuMcpClient) -> dict[str, Any]:
    """Fetch current Koharu project metadata via ``get_project``."""
    result = client.call_tool("get_project", {})
    if isinstance(result, dict):
        return result
    return {"project": result}


def import_paths(
    client: KoharuMcpClient,
    paths: Sequence[str | Path],
    *,
    must_exist: bool = False,
) -> Any:
    """Import one or more files/folders into Koharu using validated absolute paths."""
    if not paths:
        raise KoharuMcpError(
            "At least one path must be provided to import.",
            error="invalid_arguments",
            exit_code=2,
        )
    abs_paths: list[str] = []
    for raw in paths:
        text = str(raw).strip() if raw is not None else ""
        if not text:
            raise KoharuMcpError(
                "Import path must not be empty.",
                error="invalid_path",
                exit_code=2,
            )
        resolved = Path(text).expanduser().resolve()
        if not resolved.is_absolute():
            raise KoharuMcpError(
                f"Import path could not be resolved to an absolute path: {raw}",
                error="invalid_path",
                exit_code=2,
            )
        if must_exist and not resolved.exists():
            raise KoharuMcpError(
                f"Import path does not exist: {resolved}",
                error="path_not_found",
                exit_code=2,
                details={"path": str(resolved)},
            )
        abs_paths.append(str(resolved))

    return client.call_tool("import", {"paths": abs_paths})


def extract_page_ids(project_payload: dict[str, Any]) -> list[Any]:
    """Extract ordered page identifiers from a ``get_project`` payload."""
    if not isinstance(project_payload, dict):
        return []
    pages = project_payload.get("pages")
    if not isinstance(pages, list):
        return []

    page_ids: list[Any] = []
    for item in pages:
        if isinstance(item, dict):
            pid = item.get("id")
            if pid is None:
                pid = item.get("page")
            if pid is None:
                pid = item.get("page_id")
            if pid is not None:
                page_ids.append(pid)
        elif item is not None:
            page_ids.append(item)
    return page_ids
