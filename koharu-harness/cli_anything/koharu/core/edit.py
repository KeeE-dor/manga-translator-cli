"""Page/layer inspection, text block extraction, and atomic edit helpers for Koharu MCP."""

from __future__ import annotations

import logging
import math
import re
from typing import Any

from cli_anything.koharu.core.mcp_client import KoharuMcpClient, KoharuMcpError

_LOG = logging.getLogger(__name__)
_CONTAINER_KEYS = ("children", "layers", "panels", "balloons", "blocks", "nodes", "items")
_BLOCK_KINDS = {"block", "text", "text_block", "textblock"}
_SVG_NUM_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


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


def _plain_text(value: Any) -> str:
    if isinstance(value, dict):
        value = _pick_first(value, "content", "text", "plain")
    if isinstance(value, list):
        return "".join(str(span.get("insert") or "") for span in value if isinstance(span, dict))
    return "" if value is None else str(value)


def _apply_transform(
    raw_points: list[tuple[float, float]],
    transform: Any,
) -> list[float] | None:
    if len(raw_points) < 2:
        return None
    try:
        rows = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] if transform is None else list(transform)
        if len(rows) == 2:
            rows = [*rows, [0.0, 0.0, 1.0]]
        if len(rows) != 3:
            return None
        (a, b, c), (d, e, f), (g, i, j) = (
            (float(r[0]), float(r[1]), float(r[2])) for r in rows
        )
        if not all(math.isfinite(n) for n in (a, b, c, d, e, f, g, i, j)):
            return None
        points: list[tuple[float, float, float]] = []
        for u, v in raw_points:
            if not (math.isfinite(u) and math.isfinite(v)):
                return None
            z = g * u + i * v + j
            if not math.isfinite(z) or z == 0 or (points and (points[0][2] < 0) != (z < 0)):
                return None
            px = (a * u + b * v + c) / z
            py = (d * u + e * v + f) / z
            if not (math.isfinite(px) and math.isfinite(py)):
                return None
            points.append((px, py, z))
        xs, ys, _ = zip(*points)
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        if max_x <= min_x or max_y <= min_y:
            return None
        return [min_x, min_y, max_x, max_y]
    except (KeyError, TypeError, ValueError, IndexError, OverflowError):
        return None


def _extract_polygon_points(raw: Any) -> list[tuple[float, float]] | None:
    if isinstance(raw, dict):
        for key in ("points", "polygon", "vertices", "d", "path"):
            if key in raw and raw[key] is not None:
                pts = _extract_polygon_points(raw[key])
                if pts:
                    return pts
        if isinstance(raw.get("bounds"), dict):
            b = raw["bounds"]
            try:
                x, y, w, h = (float(b[k]) for k in ("x", "y", "width", "height"))
                if all(math.isfinite(n) for n in (x, y, w, h)) and w > 0 and h > 0:
                    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
            except (KeyError, TypeError, ValueError):
                return None
        return None
    if isinstance(raw, str):
        low = raw.lower()
        if "nan" in low or "inf" in low:
            return None
        nums = [float(tok) for tok in _SVG_NUM_RE.findall(raw)]
        if len(nums) < 4 or len(nums) % 2 != 0:
            return None
        return [(nums[idx], nums[idx + 1]) for idx in range(0, len(nums), 2)]
    if isinstance(raw, (list, tuple)):
        pts: list[tuple[float, float]] = []
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                try:
                    pts.append((float(item[0]), float(item[1])))
                except (TypeError, ValueError):
                    return None
            elif isinstance(item, dict) and "x" in item and "y" in item:
                try:
                    pts.append((float(item["x"]), float(item["y"])))
                except (TypeError, ValueError):
                    return None
            else:
                return None
        return pts if len(pts) >= 2 else None
    return None


def _page_bounds(text: Any) -> list[float] | None:
    """Koharu 0.127 stores box or path coordinates in the text's local frame."""
    if not isinstance(text, dict):
        return None
    frame = text.get("frame")
    if not isinstance(frame, dict):
        return None
    transform = text.get("transform")

    box_obj = frame.get("box")
    if isinstance(box_obj, dict):
        bounds = box_obj.get("bounds")
        if isinstance(bounds, dict):
            try:
                x, y, w, h = (float(bounds[k]) for k in ("x", "y", "width", "height"))
                if not all(math.isfinite(n) for n in (x, y, w, h)) or w <= 0 or h <= 0:
                    return None
                corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
                return _apply_transform(corners, transform)
            except (KeyError, TypeError, ValueError, OverflowError):
                return None
        if "points" in box_obj and box_obj["points"] is not None:
            pts = _extract_polygon_points(box_obj["points"])
            if pts:
                return _apply_transform(pts, transform)

    for key in ("path", "points", "polygon"):
        if key in frame and frame[key] is not None:
            pts = _extract_polygon_points(frame[key])
            if pts:
                return _apply_transform(pts, transform)
    return None


def _bounds_to_rect(bounds: Any) -> tuple[float, float, float, float] | None:
    if isinstance(bounds, (list, tuple)) and len(bounds) == 4:
        try:
            x1, y1, x2, y2 = (float(v) for v in bounds)
            if all(math.isfinite(n) for n in (x1, y1, x2, y2)) and x2 > x1 and y2 > y1:
                return (x1, y1, x2, y2)
        except (TypeError, ValueError):
            return None
        return None
    if isinstance(bounds, dict):
        try:
            x = float(bounds["x"])
            y = float(bounds["y"])
            if "width" in bounds and "height" in bounds:
                x2 = x + float(bounds["width"])
                y2 = y + float(bounds["height"])
            elif "x2" in bounds and "y2" in bounds:
                x2 = float(bounds["x2"])
                y2 = float(bounds["y2"])
            else:
                return None
            if all(math.isfinite(n) for n in (x, y, x2, y2)) and x2 > x and y2 > y:
                return (x, y, x2, y2)
        except (KeyError, TypeError, ValueError):
            return None
    return None


def _extract_page_size(page_payload: dict[str, Any]) -> list[float] | None:
    candidates = [page_payload]
    if isinstance(page_payload.get("page"), dict):
        candidates.append(page_payload["page"])
    for container in candidates:
        size = container.get("size")
        if isinstance(size, dict) and "width" in size and "height" in size:
            try:
                w, h = float(size["width"]), float(size["height"])
                if math.isfinite(w) and math.isfinite(h) and w > 0 and h > 0:
                    return [w, h]
            except (TypeError, ValueError):
                pass
        elif isinstance(size, (list, tuple)) and len(size) >= 2:
            try:
                w, h = float(size[0]), float(size[1])
                if math.isfinite(w) and math.isfinite(h) and w > 0 and h > 0:
                    return [w, h]
            except (TypeError, ValueError):
                pass
        if "width" in container and "height" in container:
            try:
                w, h = float(container["width"]), float(container["height"])
                if math.isfinite(w) and math.isfinite(h) and w > 0 and h > 0:
                    return [w, h]
            except (TypeError, ValueError):
                pass
    return None


def _normalize_rgb(val: Any) -> list[int] | None:
    if isinstance(val, dict):
        if "color" in val:
            return _normalize_rgb(val["color"])
        if all(k in val for k in ("r", "g", "b")):
            val = [val["r"], val["g"], val["b"]]
        else:
            return None
    if isinstance(val, str):
        raw = val.strip()
        if raw.startswith("#") and len(raw) in (7, 9):
            try:
                return [int(raw[1:3], 16), int(raw[3:5], 16), int(raw[5:7], 16)]
            except ValueError:
                return None
        return None
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        raw_channels = val[:3]
        try:
            floats = [float(c) for c in raw_channels]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(c) for c in floats):
            return None
        has_float = any(isinstance(c, float) for c in raw_channels)
        if has_float and all(0.0 <= c <= 1.0 for c in floats):
            scaled = [round(c * 255.0) for c in floats]
        else:
            scaled = [round(c) for c in floats]
        return [max(0, min(255, int(c))) for c in scaled]
    return None


def _normalize_direction(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    low = val.strip().lower()
    if low in ("vertical", "v", "ttb", "vertical-rl", "vertical-lr"):
        return "vertical"
    if low in ("horizontal", "h", "ltr", "rtl", "horizontal-tb"):
        return "horizontal"
    if low == "auto":
        return "auto"
    return None


def _normalize_alignment(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    low = val.strip().lower()
    if low in ("start", "left"):
        return "left"
    if low == "center":
        return "center"
    if low in ("end", "right"):
        return "right"
    if low:
        return "auto"
    return None


def _extract_angle(transform: Any) -> float | None:
    if not isinstance(transform, (list, tuple)) or len(transform) < 2:
        return None
    try:
        a = float(transform[0][0])
        d = float(transform[1][0])
        if not (math.isfinite(a) and math.isfinite(d)):
            return None
        return round(math.degrees(math.atan2(d, a)), 2)
    except (TypeError, ValueError, IndexError):
        return None


def _extract_style_metadata(trans_val: Any, text_val: Any, merged: dict[str, Any]) -> dict[str, Any]:
    """Extract style metadata preferring ``translation`` over ``source``."""
    sources = [obj for obj in (trans_val, text_val, merged) if isinstance(obj, dict)]
    meta: dict[str, Any] = {}

    for src in sources:
        if "direction" not in meta:
            d = _normalize_direction(src.get("direction"))
            if d is not None:
                meta["direction"] = d
        style = src.get("style")
        if isinstance(style, dict):
            if "alignment" not in meta and "align" in style:
                al = _normalize_alignment(style.get("align"))
                if al is not None:
                    meta["alignment"] = al
            chars = style.get("chars")
            if isinstance(chars, dict):
                if "font_size" not in meta and chars.get("size") is not None:
                    try:
                        fs = float(chars["size"])
                        if math.isfinite(fs) and fs > 0:
                            meta["font_size"] = fs
                    except (TypeError, ValueError):
                        pass
                if "fg_color" not in meta and chars.get("fill") is not None:
                    rgb = _normalize_rgb(chars.get("fill"))
                    if rgb is not None:
                        meta["fg_color"] = rgb
                if "bg_color" not in meta and chars.get("stroke") is not None:
                    rgb = _normalize_rgb(chars.get("stroke"))
                    if rgb is not None:
                        meta["bg_color"] = rgb
                if "stroke_width" not in meta:
                    sw_raw = chars.get("stroke_width")
                    if sw_raw is None and isinstance(chars.get("stroke"), dict):
                        sw_raw = chars["stroke"].get("width")
                    if sw_raw is not None:
                        try:
                            sw = float(sw_raw)
                            if math.isfinite(sw) and sw >= 0:
                                meta["stroke_width"] = sw
                        except (TypeError, ValueError):
                            pass
        if "angle" not in meta and "transform" in src:
            ang = _extract_angle(src.get("transform"))
            if ang is not None:
                meta["angle"] = ang

    return meta


def extract_page_blocks(page_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Recursively extract normalized text blocks in reading order from a nested page tree."""
    blocks: list[dict[str, Any]] = []
    page_id = _pick_first(page_payload, "id", "page", "page_id") if isinstance(page_payload, dict) else None
    page_size = _extract_page_size(page_payload) if isinstance(page_payload, dict) else None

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
            raw_bounds = _pick_first(merged, "bounds", "bbox", "rect", "box")
            bounds_field_type = type(raw_bounds).__name__ if raw_bounds is not None else "frame"
            if raw_bounds is not None:
                rect = _bounds_to_rect(raw_bounds)
                bounds_val = raw_bounds if rect is not None else None
            else:
                bounds_val = _page_bounds(trans_val) or _page_bounds(text_val) or _page_bounds(merged)
                rect = _bounds_to_rect(bounds_val)

            bounds_issue: str | None = None
            if rect is None:
                bounds_issue = "missing_or_invalid"
                _LOG.warning(
                    "Koharu block bounds issue: page=%r layer=%r field_type=%s issue=%s",
                    page_id,
                    layer_id,
                    bounds_field_type,
                    bounds_issue,
                )
            elif page_size is not None:
                min_x, min_y, max_x, max_y = rect
                page_w, page_h = page_size
                if max_x <= 0 or max_y <= 0 or min_x >= page_w or min_y >= page_h:
                    bounds_issue = "out_of_bounds"
                    _LOG.warning(
                        "Koharu block bounds issue: page=%r layer=%r field_type=%s issue=%s",
                        page_id,
                        layer_id,
                        bounds_field_type,
                        bounds_issue,
                    )

            entry: dict[str, Any] = {
                "layer_id": layer_id,
                "text": _plain_text(text_val),
                "translation": _plain_text(trans_val),
                "bounds": bounds_val,
            }
            if bounds_issue is not None:
                entry["bounds_issue"] = bounds_issue
            if page_size is not None:
                entry["page_size"] = list(page_size)
            style_meta = _extract_style_metadata(trans_val, text_val, merged)
            if style_meta:
                entry.update(style_meta)
            blocks.append(entry)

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
