"""Manga panel detection (OpenCV white-gutter contours) and natural reading order."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _panel_center_and_area(panel: tuple[int, int, int, int]) -> tuple[float, float, float]:
    x, y, w, h = panel
    return (x + w * 0.5, y + h * 0.5, float(max(0, w) * max(0, h)))


def _sort_panels_reading_order(
    panels: list[tuple[int, int, int, int]],
    *,
    right_to_left: bool = True,
) -> list[tuple[int, int, int, int]]:
    """Sort panel bounding boxes ``(x, y, w, h)`` in manga reading order using recursive XY-cut."""
    if len(panels) <= 1:
        return list(panels)

    boxes = [tuple(int(v) for v in p) for p in panels]  # type: ignore[misc]
    min_x = min(b[0] for b in boxes)
    max_x = max(b[0] + b[2] for b in boxes)
    min_y = min(b[1] for b in boxes)
    max_y = max(b[1] + b[3] for b in boxes)
    span_w = max(1, max_x - min_x)
    span_h = max(1, max_y - min_y)
    tol_y = min(12, int(0.02 * span_h))
    tol_x = min(12, int(0.02 * span_w))

    # 1. Try clean horizontal gutter cut (top-to-bottom).
    y_cuts = sorted({b[1] for b in boxes} | {b[1] + b[3] for b in boxes})
    best_h_split: tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]] | None = None
    best_h_gap = float("-inf")
    for split_y in y_cuts:
        top = [b for b in boxes if (b[1] + b[3]) <= split_y + tol_y]
        bot = [b for b in boxes if b[1] >= split_y - tol_y]
        if not top or not bot:
            continue
        if len(top) + len(bot) != len(boxes):
            continue
        if len(set(top) & set(bot)) > 0:
            continue
        top_max = max(b[1] + b[3] for b in top)
        bot_min = min(b[1] for b in bot)
        gap = float(bot_min - top_max)
        if gap > best_h_gap:
            best_h_gap = gap
            best_h_split = (top, bot)

    if best_h_split is not None:
        top, bot = best_h_split
        return _sort_panels_reading_order(top, right_to_left=right_to_left) + _sort_panels_reading_order(
            bot, right_to_left=right_to_left
        )

    # 2. Try clean vertical gutter cut (RTL or LTR).
    x_cuts = sorted({b[0] for b in boxes} | {b[0] + b[2] for b in boxes})
    best_v_split: tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]] | None = None
    best_v_gap = float("-inf")
    for split_x in x_cuts:
        left = [b for b in boxes if (b[0] + b[2]) <= split_x + tol_x]
        right = [b for b in boxes if b[0] >= split_x - tol_x]
        if not left or not right:
            continue
        if len(left) + len(right) != len(boxes):
            continue
        if len(set(left) & set(right)) > 0:
            continue
        left_max = max(b[0] + b[2] for b in left)
        right_min = min(b[0] for b in right)
        gap = float(right_min - left_max)
        if gap > best_v_gap:
            best_v_gap = gap
            best_v_split = (left, right)

    if best_v_split is not None:
        left, right = best_v_split
        first, second = (right, left) if right_to_left else (left, right)
        return _sort_panels_reading_order(first, right_to_left=right_to_left) + _sort_panels_reading_order(
            second, right_to_left=right_to_left
        )

    # 3. Fallback: band-RTL sorting by (cy, cx).
    if right_to_left:
        return sorted(
            boxes,
            key=lambda b: (
                round((b[1] + b[3] * 0.5) / max(1.0, float(span_h) * 0.15)),
                -(b[0] + b[2] * 0.5),
                b[1],
            ),
        )
    return sorted(
        boxes,
        key=lambda b: (
            round((b[1] + b[3] * 0.5) / max(1.0, float(span_h) * 0.15)),
            (b[0] + b[2] * 0.5),
            b[1],
        ),
    )


_PANEL_CACHE: dict[tuple[str, int, int], list[tuple[int, int, int, int]]] = {}
_PANEL_CACHE_MAX = 256


def detect_manga_panels(image_path: str | Path) -> list[tuple[int, int, int, int]]:
    """Detect manga panel bounding boxes ``(x, y, w, h)`` using white-gutter contours."""
    if not image_path:
        return []
    path = Path(image_path)
    if not path.is_file():
        return []
    try:
        st = path.stat()
        cache_key = (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        cache_key = None
    if cache_key is not None and cache_key in _PANEL_CACHE:
        return list(_PANEL_CACHE[cache_key])
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except Exception:
        return []

    try:
        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        if raw_bytes.size == 0:
            return []
        gray = cv2.imdecode(raw_bytes, cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.size == 0:
            return []
        img_h, img_w = gray.shape[:2]
        page_area = float(img_w * img_h)
        if page_area <= 0:
            return []
        mask = ((gray < 240).astype(np.uint8)) * 255
        contours_info = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = contours_info[0] if len(contours_info) == 2 else contours_info[1]
        candidates: list[tuple[int, int, int, int]] = []
        for cnt in contours or []:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 20 or h < 20:
                continue
            area = float(w * h)
            if area < 0.02 * page_area or area > 0.92 * page_area:
                continue
            candidates.append((int(x), int(y), int(w), int(h)))

        candidates = list(dict.fromkeys(candidates))
        filtered: list[tuple[int, int, int, int]] = []
        for i, (x1, y1, w1, h1) in enumerate(candidates):
            r1, b1 = x1 + w1, y1 + h1
            contained = False
            for j, (x2, y2, w2, h2) in enumerate(candidates):
                if i == j:
                    continue
                r2, b2 = x2 + w2, y2 + h2
                if x2 <= x1 and y2 <= y1 and r2 >= r1 and b2 >= b1 and (w2 * h2) > (w1 * h1):
                    contained = True
                    break
            if not contained:
                filtered.append((x1, y1, w1, h1))

        result = [] if len(filtered) < 2 else filtered
        if cache_key is not None:
            if len(_PANEL_CACHE) >= _PANEL_CACHE_MAX:
                _PANEL_CACHE.clear()
            _PANEL_CACHE[cache_key] = list(result)
        return result
    except Exception:
        return []


def _sort_valid_items_band_rtl(
    valid_items: list[tuple[int, float, float, float]],
    *,
    right_to_left: bool = True,
) -> list[int]:
    if not valid_items:
        return []
    heights_sorted = sorted(item[3] for item in valid_items)
    mid = len(heights_sorted) // 2
    if len(heights_sorted) % 2 == 1:
        median_h = heights_sorted[mid]
    else:
        median_h = (heights_sorted[mid - 1] + heights_sorted[mid]) * 0.5
    tol = max(45.0, median_h * 0.6) if median_h > 0 else 45.0

    by_y = sorted(valid_items, key=lambda item: (item[2], item[0]))

    bands: list[tuple[float, list[tuple[int, float, float, float]]]] = []
    for item in by_y:
        _idx, _cx, cy, _h = item
        if not bands:
            bands.append((cy, [item]))
            continue
        anchor_cy, members = bands[-1]
        if cy - anchor_cy <= tol:
            members.append(item)
        else:
            bands.append((cy, [item]))

    ordered: list[int] = []
    for _anchor_cy, members in bands:
        if right_to_left:
            members_sorted = sorted(members, key=lambda item: (-item[1], item[2], item[0]))
        else:
            members_sorted = sorted(members, key=lambda item: (item[1], item[2], item[0]))
        ordered.extend(item[0] for item in members_sorted)
    return ordered


def order_regions_for_reading(
    regions: list[dict[str, Any]],
    *,
    right_to_left: bool = True,
    image_path: str | Path | None = None,
    panels: list[tuple[int, int, int, int]] | None = None,
) -> list[int]:
    """Return a permutation of region indices ordered for natural manga reading."""
    valid_items: list[tuple[int, float, float, float]] = []
    invalid_indices: list[int] = []
    heights: list[float] = []

    for idx, reg in enumerate(regions):
        if not isinstance(reg, dict):
            invalid_indices.append(idx)
            continue
        lines = reg.get("lines")
        if not isinstance(lines, list) or not lines:
            invalid_indices.append(idx)
            continue
        xs: list[float] = []
        ys: list[float] = []
        for poly in lines:
            if not isinstance(poly, (list, tuple)):
                continue
            for pt in poly:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    try:
                        xs.append(float(pt[0]))
                        ys.append(float(pt[1]))
                    except (TypeError, ValueError):
                        continue
        if not xs or not ys:
            invalid_indices.append(idx)
            continue
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        cx = (min_x + max_x) * 0.5
        cy = (min_y + max_y) * 0.5
        h = max(0.0, max_y - min_y)
        valid_items.append((idx, cx, cy, h))
        heights.append(h)

    if not valid_items:
        return list(range(len(regions)))

    resolved_panels: list[tuple[int, int, int, int]] | None = None
    if panels is not None:
        resolved_panels = [tuple(int(v) for v in p) for p in panels]  # type: ignore[misc]
    elif image_path:
        resolved_panels = detect_manga_panels(image_path)

    if resolved_panels and len(resolved_panels) >= 2:
        sorted_panels = _sort_panels_reading_order(resolved_panels, right_to_left=right_to_left)
        panel_buckets: list[list[tuple[int, float, float, float]]] = [[] for _ in sorted_panels]
        unmatched: list[tuple[int, float, float, float]] = []
        pad = 4.0

        p_min_x = min(p[0] for p in sorted_panels)
        p_max_x = max(p[0] + p[2] for p in sorted_panels)
        p_min_y = min(p[1] for p in sorted_panels)
        p_max_y = max(p[1] + p[3] for p in sorted_panels)
        edge_dist_limit = max(120.0, 0.15 * float(max(p_max_x - p_min_x, p_max_y - p_min_y)))

        for item in valid_items:
            _idx, cx, cy, _h = item
            containing: list[tuple[float, int]] = []
            for p_idx, (px, py, pw, ph) in enumerate(sorted_panels):
                if (px - pad) <= cx <= (px + pw + pad) and (py - pad) <= cy <= (py + ph + pad):
                    containing.append((float(pw * ph), p_idx))
            if containing:
                containing.sort(key=lambda pair: (pair[0], pair[1]))
                panel_buckets[containing[0][1]].append(item)
                continue

            best_p = -1
            best_dist = float("inf")
            for p_idx, (px, py, pw, ph) in enumerate(sorted_panels):
                dx = max(float(px) - cx, 0.0, cx - float(px + pw))
                dy = max(float(py) - cy, 0.0, cy - float(py + ph))
                dist = (dx * dx + dy * dy) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_p = p_idx
            if best_p >= 0 and best_dist <= edge_dist_limit:
                panel_buckets[best_p].append(item)
            else:
                unmatched.append(item)

        ordered: list[int] = []
        for bucket in panel_buckets:
            if bucket:
                ordered.extend(_sort_valid_items_band_rtl(bucket, right_to_left=right_to_left))
        if unmatched:
            ordered.extend(_sort_valid_items_band_rtl(unmatched, right_to_left=right_to_left))
        ordered.extend(invalid_indices)
        return ordered

    ordered = _sort_valid_items_band_rtl(valid_items, right_to_left=right_to_left)
    ordered.extend(invalid_indices)
    return ordered


__all__ = [
    "_PANEL_CACHE",
    "_PANEL_CACHE_MAX",
    "_panel_center_and_area",
    "_sort_panels_reading_order",
    "_sort_valid_items_band_rtl",
    "detect_manga_panels",
    "order_regions_for_reading",
]
