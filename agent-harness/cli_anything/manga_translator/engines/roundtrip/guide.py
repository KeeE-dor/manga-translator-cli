"""White-background guide image builder & region detection for roundtrip engine.

Adapted from Folirina (MIT License).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

DEFAULT_ROUNDTRIP_PROMPT: str = (
    "保留整页画布、比例、分格及各段原位置。翻译日文，输出同一整页白底图。\n"
    "红色角标标记的是开放浮字或拟声词，不是气泡框。删掉角标，译字沿原有斜排、倾角和方向放在原位置，严禁增加气泡、边框、背景方块或阴影。原有气泡和文本框只保留已有边线，不重画或移动。不要把原画补到白色空白中。\n"
    "没有角标的字也要翻译；是否有框以原图为准，不能自行加框。不要裁切、旋转或重排。"
)


def page_prompt(regions, width, height):
    hints = [
        DEFAULT_ROUNDTRIP_PROMPT,
        "请用准确、自然的简体中文。先确定每句译文，再按完整汉字排版。笔画清楚，字间留白，"
        "长句优先换行或精简，避免挤压、断笔、重叠、伪字和残留日文。仅返回一张清晰的图片。",
    ]
    groups = {}
    for region in regions:
        kind = region["guide_kind"]
        if kind == "open" and region["label"] == "sfx":
            kind = "sfx"
        x, y, u, v = region["bbox_xyxy"]
        groups.setdefault(kind, []).append(
            f"({(x+u)*50/width:.1f}%,{(y+v)*50/height:.1f}%)"
        )
    labels = {
        "textbox": "方形文本框",
        "bubble": "气泡",
        "open": "无框文字",
        "sfx": "拟声词",
        "margin": "疑似页码",
        "review": "按原图判断",
    }
    if groups:
        hints.append(
            "位置仅供定位，不要画出数字或标记。坐标为从左上角起算的中心点（横向，纵向）。"
        )
        for kind, coords in groups.items():
            hints.append(labels[kind] + "：" + "、".join(coords[:12]))
    if "margin" in groups:
        hints.append("疑似页码请保持原样。")
    if "open" in groups or "sfx" in groups:
        hints.append("无框文字和拟声词保留原方向、倾角与位置，不添加外框。")
    return "\n".join(hints)


def _clamp_bbox(
    bbox: list[int] | tuple[int | float, ...],
    img_w: int,
    img_h: int,
) -> list[int]:
    x0 = max(0, min(img_w, int(round(float(bbox[0])))))
    y0 = max(0, min(img_h, int(round(float(bbox[1])))))
    x1 = max(0, min(img_w, int(round(float(bbox[2])))))
    y1 = max(0, min(img_h, int(round(float(bbox[3])))))
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return [x0, y0, x1, y1]


def expand_context_bbox(
    bbox_xyxy: list[int] | tuple[int | float, ...],
    img_w: int,
    img_h: int,
) -> list[int]:
    """Expand a region bounding box to include surrounding context artwork."""
    x0, y0, x1, y1 = _clamp_bbox(bbox_xyxy, img_w, img_h)
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)
    dx = min(83, max(29, round(w * 0.32)))
    dy = min(100, max(32, round(h * 0.24)))
    return [
        max(0, x0 - dx),
        max(0, y0 - dy),
        min(img_w, x1 + dx),
        min(img_h, y1 + dy),
    ]


def _load_image_size(image_path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(image_path) as img:
        return int(img.width), int(img.height)


def _bbox_from_lines(lines: Any) -> Optional[list[int]]:
    if not isinstance(lines, list) or not lines:
        return None
    xs: list[float] = []
    ys: list[float] = []
    for poly in lines:
        if not isinstance(poly, list):
            continue
        for pt in poly:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                try:
                    xs.append(float(pt[0]))
                    ys.append(float(pt[1]))
                except (TypeError, ValueError):
                    continue
    if not xs or not ys:
        return None
    return [
        int(round(min(xs))),
        int(round(min(ys))),
        int(round(max(xs))),
        int(round(max(ys))),
    ]


def _bounds_to_bbox(bounds: Any) -> Optional[list[int]]:
    if isinstance(bounds, (list, tuple)) and len(bounds) == 4:
        try:
            vals = [float(v) for v in bounds]
            return [
                int(round(vals[0])),
                int(round(vals[1])),
                int(round(vals[2])),
                int(round(vals[3])),
            ]
        except (TypeError, ValueError):
            return None
    if isinstance(bounds, dict):
        try:
            x = float(bounds.get("x", 0.0))
            y = float(bounds.get("y", 0.0))
            if "width" in bounds and "height" in bounds:
                return [
                    int(round(x)),
                    int(round(y)),
                    int(round(x + float(bounds["width"]))),
                    int(round(y + float(bounds["height"]))),
                ]
            if "x2" in bounds and "y2" in bounds:
                return [
                    int(round(x)),
                    int(round(y)),
                    int(round(float(bounds["x2"]))),
                    int(round(float(bounds["y2"]))),
                ]
        except (TypeError, ValueError):
            return None
    return None


def _normalize_label(raw_label: Any, has_bubble: bool) -> str:
    low = str(raw_label or "").strip().lower()
    if low in {"bubble", "text", "sfx"}:
        return low
    if "sfx" in low or "onomatopoeia" in low:
        return "sfx"
    if "bubble" in low or "balloon" in low:
        return "bubble"
    return "bubble" if has_bubble else "text"


def _detect_regions_mtu(
    image_path: Path, img_w: int, img_h: int
) -> list[dict[str, Any]]:
    json_path = (
        image_path.parent
        / "manga_translator_work"
        / "json"
        / f"{image_path.stem}_translations.json"
    )
    if not json_path.is_file():
        return []
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return []

    raw_regions: list[Any] = []
    if isinstance(payload, dict):
        if isinstance(payload.get("regions"), list):
            raw_regions = payload["regions"]
        else:
            for val in payload.values():
                if isinstance(val, dict) and isinstance(val.get("regions"), list):
                    raw_regions = val["regions"]
                    break
    elif isinstance(payload, list):
        raw_regions = payload

    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_regions):
        if not isinstance(item, dict):
            continue
        bbox = (
            _bbox_from_lines(item.get("lines"))
            or _bounds_to_bbox(item.get("bbox_xyxy"))
            or _bounds_to_bbox(item.get("xyxy"))
            or _bounds_to_bbox(item.get("bbox"))
        )
        if not bbox:
            continue
        bbox = _clamp_bbox(bbox, img_w, img_h)
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        if "has_bubble" in item:
            has_bubble = bool(item["has_bubble"])
        else:
            raw_lbl = str(item.get("label") or "").strip().lower()
            if raw_lbl in {"sfx", "text", "floating"}:
                has_bubble = False
            elif raw_lbl == "bubble":
                has_bubble = True
            else:
                has_bubble = not bool(item.get("is_sfx", False))
        label = _normalize_label(item.get("label"), has_bubble)
        out.append(
            {
                "id": idx,
                "label": label,
                "export_outline": item.get("export_outline"),
                "bbox_xyxy": bbox,
                "context_bbox_xyxy": expand_context_bbox(bbox, img_w, img_h),
                "has_bubble": has_bubble,
            }
        )
    return out


def _detect_regions_koharu(
    image_path: Path,
    img_w: int,
    img_h: int,
    *,
    koharu_mcp_url: Optional[str] = None,
    timeout_sec: float = 120.0,
) -> list[dict[str, Any]]:
    from cli_anything.koharu.core import edit as koharu_edit
    from cli_anything.koharu.core import mcp_client as koharu_mcp
    from cli_anything.koharu.core import pipeline as koharu_pipeline
    from cli_anything.koharu.core import project as koharu_project

    url = str(koharu_mcp_url or "http://127.0.0.1:7878/mcp").strip()
    client = koharu_mcp.KoharuMcpClient(
        url=url, timeout_sec=min(float(timeout_sec), 30.0)
    )
    proj = koharu_project.get_project(client)
    norm_target = str(image_path.resolve())
    page_id: Any = None
    pages = proj.get("pages") if isinstance(proj, dict) else None
    if isinstance(pages, list):
        for p in pages:
            if not isinstance(p, dict):
                continue
            pid = p.get("id", p.get("page", p.get("page_id")))
            for k in ("path", "source_path", "file", "source", "name", "filename"):
                val = p.get(k)
                if isinstance(val, str) and (
                    val == norm_target
                    or Path(val).stem.lower() == image_path.stem.lower()
                ):
                    page_id = pid
                    break
            if page_id is not None:
                break

    if page_id is None:
        imp = koharu_project.import_paths(client, [norm_target])
        created = imp.get("created") if isinstance(imp, dict) else None
        if isinstance(created, list) and created:
            first = created[0]
            if isinstance(first, dict):
                page_id = first.get("id", first.get("page"))
        if page_id is None:
            proj_after = koharu_project.get_project(client)
            ids = koharu_project.extract_page_ids(proj_after)
            if ids:
                page_id = ids[-1]

    if page_id is None:
        raise RuntimeError(f"Koharu MCP failed to resolve page ID for {image_path}")

    run_res = koharu_pipeline.run_stages(
        client, ["detect"], target={"pages": [page_id]}
    )
    run_id = run_res.get("run") if isinstance(run_res, dict) else None
    if run_id is not None:
        koharu_pipeline.wait_run(client, run_id, timeout_sec=float(timeout_sec))

    page_payload = koharu_edit.get_page(client, page_id)
    blocks = koharu_edit.extract_page_blocks(page_payload)

    # The shared text adapter intentionally omits layout roles.
    def sfx_ids(node):
        if isinstance(node, list):
            for child in node:
                yield from sfx_ids(child)
        elif isinstance(node, dict):
            if node.get("role") == "sfx" and node.get("id") is not None:
                yield node["id"]
            for key in ("root", "layers", "children", "data"):
                yield from sfx_ids(node.get(key))

    sound_effects = set(sfx_ids(page_payload))
    out: list[dict[str, Any]] = []
    for idx, blk in enumerate(blocks):
        bbox = _bounds_to_bbox(blk.get("bounds"))
        if not bbox:
            continue
        bbox = _clamp_bbox(bbox, img_w, img_h)
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        is_sfx = blk.get("layer_id") in sound_effects or blk.get("label") == "sfx"
        has_bubble = bool(blk.get("has_bubble", not is_sfx))
        label = _normalize_label("sfx" if is_sfx else blk.get("label"), has_bubble)
        out.append(
            {
                "id": idx,
                "label": label,
                "bbox_xyxy": bbox,
                "context_bbox_xyxy": expand_context_bbox(bbox, img_w, img_h),
                "has_bubble": has_bubble,
            }
        )
    return out


def detect_regions_auto(
    image_path: str | Path,
    *,
    detector: str = "auto",
    koharu_mcp_url: Optional[str] = None,
    timeout_sec: float = 120.0,
) -> tuple[list[dict[str, Any]], str]:
    """Detect text/bubble regions via Koharu MCP (if available) or MTU JSON fallback."""
    det = str(detector or "auto").strip().lower()
    if det not in {"auto", "koharu", "mtu"}:
        raise ValueError(
            f"Unsupported roundtrip detector '{detector}'. Expected auto, koharu, or mtu."
        )
    img_path = Path(image_path).expanduser().resolve()
    img_w, img_h = _load_image_size(img_path)

    if det == "koharu":
        return (
            _detect_regions_koharu(
                img_path,
                img_w,
                img_h,
                koharu_mcp_url=koharu_mcp_url,
                timeout_sec=timeout_sec,
            ),
            "koharu",
        )
    if det == "mtu":
        return _detect_regions_mtu(img_path, img_w, img_h), "mtu"

    try:
        regions = _detect_regions_koharu(
            img_path,
            img_w,
            img_h,
            koharu_mcp_url=koharu_mcp_url,
            timeout_sec=timeout_sec,
        )
        return regions, "koharu"
    except Exception:
        return _detect_regions_mtu(img_path, img_w, img_h), "mtu"


def build_guide_image(
    src_rgb: Any,
    regions: list[dict[str, Any]],
    *,
    prompt: Optional[str] = None,
) -> tuple[Any, Any, dict[str, Any], str]:
    """Build a white-canvas guide image copying only region context boxes plus red L-corners for open text."""
    import numpy as np

    src = np.asarray(src_rgb, dtype=np.uint8)
    if src.ndim != 3 or src.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {src.shape}")
    src = src[:, :, :3]
    h, w = src.shape[:2]

    from .guide_markers import guide_region_kind, render_guide

    coverage = np.zeros((h, w), dtype=bool)

    normalized_regions: list[dict[str, Any]] = []
    for idx, reg in enumerate(regions):
        bbox = _clamp_bbox(reg["bbox_xyxy"], w, h)
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        ctx_raw = reg.get("context_bbox_xyxy", reg.get("gemini_context_bbox_xyxy"))
        ctx = (
            _clamp_bbox(ctx_raw, w, h)
            if ctx_raw is not None
            else expand_context_bbox(bbox, w, h)
        )
        cx0, cy0, cx1, cy1 = ctx
        if cx1 > cx0 and cy1 > cy0:
            coverage[cy0:cy1, cx0:cx1] = True
        if "has_bubble" in reg:
            has_bubble = bool(reg["has_bubble"])
        elif "open_text" in reg:
            has_bubble = not bool(reg["open_text"])
        else:
            has_bubble = reg.get("label") not in {"sfx", "floating"} and reg.get(
                "export_kind"
            ) not in {"tight_text", "tight_sfx"}
        normalized_regions.append(
            {
                "id": reg.get("id", idx),
                "label": _normalize_label(reg.get("label"), has_bubble),
                "bbox_xyxy": bbox,
                "context_bbox_xyxy": ctx,
                "has_bubble": has_bubble,
                "red_corners_drawn": 0,
                "export_kind": reg.get("export_kind")
                or ("bubble" if has_bubble else "tight_text"),
                "export_outline": reg.get("export_outline"),
                "focus_review": bool(reg.get("focus_review")),
            }
        )

    for reg in normalized_regions:
        reg["guide_kind"] = guide_region_kind(src, reg)
    guide, marked, skipped = render_guide(src, coverage, normalized_regions)

    prompt_text = (
        str(prompt).strip()
        if prompt and str(prompt).strip()
        else page_prompt(normalized_regions, w, h)
    )
    manifest = {
        "image_size": [int(w), int(h)],
        "region_count": len(normalized_regions),
        "marker_groups": marked,
        "skipped_markers": skipped,
        "regions": normalized_regions,
    }
    return guide, coverage, manifest, prompt_text
