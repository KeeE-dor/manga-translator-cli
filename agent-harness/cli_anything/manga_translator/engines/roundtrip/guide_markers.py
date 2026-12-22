"""Folirina guide markers. Copyright (c) 2026 Amster-Ilvil, MIT, see FOLIRINA_LICENSE.txt."""


def cover(a, b):
    x, y, r, d = a
    u, v, s, t = b
    return max(0, min(r, s) - max(x, u)) * max(0, min(d, t) - max(y, v))


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def open_region(r):
    return (
        not r.get("focus_review")
        and not r.get("export_outline")
        and r.get("export_kind") in ("tight_text", "tight_sfx")
        and r.get("label") not in ("manual", "manual_blank")
    )


def guide_region_kind(source, r):
    """Classify translation hints only; no changes to export or paste geometry."""
    import cv2 as cv
    import numpy as np

    if r.get("focus_review"):
        return "review"
    outline = r.get("export_outline")
    if outline:
        poly = np.asarray(outline, np.int32)
        _, _, w, h = cv.boundingRect(poly)
        vertices = cv.approxPolyDP(
            poly, 0.035 * cv.arcLength(poly, True), True
        ).reshape(-1, 2)
        if (
            len(vertices) == 4
            and cv.isContourConvex(vertices)
            and cv.contourArea(poly) >= 0.88 * w * h
        ):
            edges = (np.roll(vertices, -1, axis=0) - vertices).astype(np.float32)
            norms = np.maximum(1, np.linalg.norm(edges, axis=1))
            unit = edges / norms[:, None]
            if np.max(np.abs(np.sum(unit * np.roll(unit, -1, axis=0), axis=1))) <= 0.20:
                return "textbox"
        return "bubble"
    if open_region(r):
        h, w = source.shape[:2]
        x, y, u, v = r["bbox_xyxy"]
        # Small isolated lower-margin labels may be printed page numbers.
        # Do not give them automatic open-dialogue instructions.
        if (
            r.get("label") == "text"
            and y >= 0.90 * h
            and v - y <= 0.025 * h
            and u - x <= 0.095 * w
            and v + 12 < h
            and np.mean(
                source[v + 8 : h : 3, max(0, x - 30) : min(w, u + 30) : 3].min(axis=2)
                > 233
            )
            >= 0.98
        ):
            return "margin"
        return "open"
    return "bubble" if r.get("has_bubble") else "review"


def _corners(box, occupied, *, arm, thick):
    """Reserve isolated L marks; no overlays on any original exported pixels."""
    import cv2 as cv
    import numpy as np

    x, y, u, v = box
    h, w = occupied.shape
    result = []
    for px, py, sx, sy in (
        (x, y, 1, 1),
        (u - 1, y, -1, 1),
        (x, v - 1, 1, -1),
        (u - 1, v - 1, -1, -1),
    ):
        for gap in (4, 8, 13, 20):
            # At very narrow gutters also try a one-axis position.
            options = ((gap, gap), (gap, 0), (0, gap))
            for gx, gy in options:
                a, b = px - sx * gx, py - sy * gy
                e, f = a + sx * arm, b + sy * arm
                l, t, r, d = (
                    min(a, e) - thick,
                    min(b, f) - thick,
                    max(a, e) + thick + 1,
                    max(b, f) + thick + 1,
                )
                if min(l, t) < 0 or r > w or d > h:
                    continue
                stamp = np.zeros((d - t, r - l), np.uint8)
                cv.line(stamp, (a - l, b - t), (e - l, b - t), 1, thick)
                cv.line(stamp, (a - l, b - t), (a - l, f - t), 1, thick)
                if np.any(occupied[t:d, l:r] & (stamp != 0)):
                    continue
                result.append(((l, t, r, d), stamp != 0))
                # Reserve immediately to avoid doubled strokes.
                occupied[t:d, l:r] |= stamp != 0
                break
            else:
                continue
            break
    return result


def render_guide(src, coverage, regions, *, marked_only=None):
    import cv2 as cv
    import numpy as np

    h, w = coverage.shape
    canvas = np.full_like(src, 255)
    canvas[coverage] = src[coverage]
    occupied = cv.dilate(np.uint8(coverage), np.ones((5, 5), np.uint8)) != 0
    outlines = np.zeros((h, w), np.uint8)
    for r in regions:
        if r.get("export_outline") and not r.get("focus_review"):
            cv.fillPoly(outlines, [np.asarray(r["export_outline"], np.int32)], 1)
    marked = []
    skipped = []
    arm = max(7, min(15, round(min(w, h) * 0.008)))
    thick = max(2, min(4, round(min(w, h) * 0.002)))
    eligible = []
    for r in regions:
        typ = guide_region_kind(src, r)
        if typ != "open" and not (
            typ == "margin" and marked_only is not None and r["id"] in marked_only
        ):
            continue
        box = r["bbox_xyxy"]
        a, b, c, d = box
        if np.mean(outlines[b:d, a:c]) > 0.15:
            skipped.append(r["id"])
            continue
        eligible.append((r, box))
    # Overlaid Koharu text/SFX proposals often describe the same lettering.
    # One set of red corners for the union, rather than a frame per detection.
    groups = list(range(len(eligible)))

    def find(i):
        while groups[i] != i:
            i = groups[i]
        return i

    for i, (_, first) in enumerate(eligible):
        for j, (_, second) in enumerate(eligible[:i]):
            if cover(first, second) >= max(1, 0.20 * min(area(first), area(second))):
                groups[find(i)] = find(j)
    united = {}
    for i, (r, _) in enumerate(eligible):
        united.setdefault(find(i), []).append(r)
    for group in united.values():
        if marked_only is not None and not any(r["id"] in marked_only for r in group):
            continue
        z = list(zip(*(r["context_bbox_xyxy"] for r in group)))
        box = (min(z[0]), min(z[1]), max(z[2]), max(z[3]))
        # Only commit markings if the target can be identified by two corners.
        work = occupied.copy()
        stamps = _corners(box, work, arm=arm, thick=thick)
        if len(stamps) < 2:
            skipped.extend(r["id"] for r in group)
            continue
        occupied = work
        for (x, y, u, v), stamp in stamps:
            canvas[y:v, x:u][stamp] = (238, 28, 39)
        for member in group:
            member["red_corners_drawn"] = len(stamps)
            member["marker_group"] = group[0]["id"]
        marked.append(group[0]["id"])
    assert np.array_equal(canvas[coverage], src[coverage])
    return canvas, marked, skipped
