"""Page/layer inspection, text block extraction, and atomic edit helpers for Koharu MCP."""

from __future__ import annotations

from typing import Any

from cli_anything.koharu.core.mcp_client import KoharuMcpClient, KoharuMcpError

_CONTAINER_KEYS = ("children", "layers", "panels", "balloons", "blocks", "nodes", "items")
_BLOCK_KINDS = {"block", "text", "text_block", "textblock"}


def get_page(client: KoharuMcpClient, page_id: Any) -> dict[str, Any]:
    """Retrieve a full Koharu page document via ``get_page``."""
    result = client.call_tool("get_page", {"page": page_id})
    if isinstance(result, dict):
        return result
    return {"page": page_id, "data": result}


def get_layer(client: KoharuMcpClient, layer_id: Any) -> dict[str, Any]:
    """Retrieve a single Koharu layer or block via ``get_layer``."""
    result = client.call_tool("get_layer", {"layer": layer_id})
    if isinstance(result, dict):
        return result
    return {"layer": layer_id, "data": result}


def apply_ops(client: KoharuMcpClient, label: str, ops: list[dict[str, Any]]) -> Any:
    """Apply an atomic labeled edit operation batch via ``edit``."""
    if not isinstance(label, str) or not label.strip():
        raise KoharuMcpError(
            "Edit label must be a non-empty string.",
            error="invalid_arguments",
            exit_code=2,
        )
    if not isinstance(ops, list) or not all(isinstance(op, dict) for op in ops):
        raise KoharuMcpError(
            "Edit ops must be a list of JSON objects.",
            error="invalid_arguments",
            exit_code=2,
        )
    return client.call_tool("edit", {"label": label.strip(), "ops": ops})


def _pick_first(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _is_text_block_node(node: dict[str, Any], payload: dict[str, Any]) -> bool:
    kind = str(_pick_first(node, "kind", "type") or "").strip().lower()
    if kind in _BLOCK_KINDS:
        return True
    has_text_fields = any(
        key in payload for key in ("text", "source", "ocr", "translation", "translated")
    )
    has_children = any(isinstance(node.get(k), list) and node.get(k) for k in _CONTAINER_KEYS)
    return has_text_fields and not has_children


def extract_page_blocks(page_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Recursively extract normalized text blocks in reading order from a nested page tree."""
    blocks: list[dict[str, Any]] = []

    def _walk(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                _walk(item)
            return
        if not isinstance(node, dict):
            return

        inner_data = node.get("data") if isinstance(node.get("data"), dict) else {}
        merged = {**inner_data, **node}

        if _is_text_block_node(node, merged):
            layer_id = _pick_first(merged, "id", "layer_id", "layer", "block_id")
            text_val = _pick_first(merged, "text", "source", "ocr")
            trans_val = _pick_first(merged, "translation", "translated")
            bounds_val = _pick_first(merged, "bounds", "bbox", "rect", "box")
            blocks.append(
                {
                    "layer_id": layer_id,
                    "text": "" if text_val is None else str(text_val),
                    "translation": "" if trans_val is None else str(trans_val),
                    "bounds": bounds_val,
                }
            )

        if isinstance(node.get("root"), (dict, list)):
            _walk(node["root"])
        for key in _CONTAINER_KEYS:
            child = node.get(key)
            if isinstance(child, (list, dict)):
                _walk(child)
        if inner_data:
            for key in _CONTAINER_KEYS:
                child = inner_data.get(key)
                if isinstance(child, (list, dict)):
                    _walk(child)

    _walk(page_payload)
    return blocks
