"""Filename matching, SIFT+RANSAC alignment, and lossless direct patch compositing.

Adapted from Folirina (MIT License).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Optional

_CHROME_DUP_RE = re.compile(r"\s*\(\d+\)\s*$")
_COPY_SUFFIX_RE = re.compile(r"(?:\s*-\s*copy|\s+copy)$", re.IGNORECASE)
_ALIAS_SUFFIX_RE = re.compile(
    r"(?:[_\-\s]+(?:translated|translate|trans|zh|chs|cht|cn|中文|译图|回传|returned|output|out))+$",
    re.IGNORECASE,
)


def _normalize_alias_stem(stem: str) -> str:
    """Strip Chrome duplicate counters and common translation suffixes."""
    cur = str(stem or "").strip()
    while True:
        prev = cur
        cur = _CHROME_DUP_RE.sub("", cur).strip()
        cur = _COPY_SUFFIX_RE.sub("", cur).strip()
        cur = _ALIAS_SUFFIX_RE.sub("", cur).strip()
        if cur == prev:
            break
    return cur.lower()


def _extract_number_key(stem: str) -> Optional[int]:
    """Extract the primary numeric index from a filename stem after removing Chrome ``(1)`` counters."""
    cleaned = _CHROME_DUP_RE.sub("", str(stem or "").strip()).strip()
    nums = re.findall(r"\d+", cleaned)
    if not nums:
        return None
    return int(nums[-1])


def match_returned_files(
    returned_paths: Iterable[str | Path],
    original_paths: Iterable[str | Path],
) -> dict[str, Path]:
    """Match returned image files to original pages without blind positional pairing.

    Resolution order (strict 1-to-1 only; ambiguous duplicates are never paired):
      1. Exact case-insensitive stem match.
      2. Normalized alias stem match (stripping ``(1)``, ``_translated``, ``_中文``, ``_zh``, ``_回传``).
      3. Unique numeric index match.

    Returns a mapping ``{orig_stem: returned_path}``.
    """
    orig_list = [Path(p) for p in original_paths]
    ret_list = [Path(p) for p in returned_paths]

    matched: dict[str, Path] = {}
    used_orig: set[int] = set()
    used_ret: set[int] = set()

    def _pair_by_key(key_fn: Any) -> None:
        orig_buckets: dict[Any, list[int]] = {}
        for idx, op in enumerate(orig_list):
            if idx in used_orig:
                continue
            k = key_fn(op.stem)
            if k is None or k == "":
                continue
            orig_buckets.setdefault(k, []).append(idx)

        ret_buckets: dict[Any, list[int]] = {}
        for ridx, rp in enumerate(ret_list):
            if ridx in used_ret:
                continue
            k = key_fn(rp.stem)
            if k is None or k == "":
                continue
            ret_buckets.setdefault(k, []).append(ridx)

        for key, o_idxs in orig_buckets.items():
            r_idxs = ret_buckets.get(key)
            if not r_idxs:
                continue
            if len(o_idxs) == 1 and len(r_idxs) == 1:
                oi = o_idxs[0]
                ri = r_idxs[0]
                matched[orig_list[oi].stem] = ret_list[ri]
                used_orig.add(oi)
                used_ret.add(ri)

    _pair_by_key(lambda s: str(s).strip().lower())
    _pair_by_key(_normalize_alias_stem)
    _pair_by_key(_extract_number_key)

    return matched


def align_returned_image(
    src_rgb: Any,
    ret_rgb: Any,
    regions: list[dict[str, Any]],
) -> tuple[Any, dict[str, Any]]:
    """Align a returned Gemini image back to ``src_rgb`` using SIFT+RANSAC on context rings.

    Falls back to Lanczos resize when keypoints/inliers are insufficient and aspect ratio error <= 2%.
    Raises ``ValueError("Aspect ratio mismatch")`` when aspect ratio differs by > 8%.
    """
    import cv2
    import numpy as np

    src = np.asarray(src_rgb, dtype=np.uint8)[:, :, :3]
    ret = np.asarray(ret_rgb, dtype=np.uint8)[:, :, :3]
    sh, sw = src.shape[:2]
    rh, rw = ret.shape[:2]

    src_ar = sw / max(1.0, float(sh))
    ret_ar = rw / max(1.0, float(rh))
    ar_diff = abs(src_ar - ret_ar) / max(1e-6, src_ar)
    if ar_diff > 0.08:
        raise ValueError(
            f"Aspect ratio mismatch: src={sw}x{sh} ({src_ar:.4f}), ret={rw}x{rh} ({ret_ar:.4f}), diff={ar_diff:.2%}"
        )

    mask_src = np.zeros((sh, sw), dtype=np.uint8)
    for reg in regions or []:
        ctx = reg.get("context_bbox_xyxy") or reg.get("bbox_xyxy")
        bbox = reg.get("bbox_xyxy")
        if ctx and len(ctx) == 4:
            cx0 = max(0, min(sw, int(round(ctx[0]))))
            cy0 = max(0, min(sh, int(round(ctx[1]))))
            cx1 = max(0, min(sw, int(round(ctx[2]))))
            cy1 = max(0, min(sh, int(round(ctx[3]))))
            if cx1 > cx0 and cy1 > cy0:
                mask_src[cy0:cy1, cx0:cx1] = 255
        if bbox and len(bbox) == 4:
            bx0 = max(0, min(sw, int(round(bbox[0]))))
            by0 = max(0, min(sh, int(round(bbox[1]))))
            bx1 = max(0, min(sw, int(round(bbox[2]))))
            by1 = max(0, min(sh, int(round(bbox[3]))))
            if bx1 > bx0 and by1 > by0:
                mask_src[by0:by1, bx0:bx1] = 0

    use_mask_src = mask_src if int(mask_src.sum()) > 0 else None
    use_mask_ret = (
        cv2.resize(mask_src, (rw, rh), interpolation=cv2.INTER_NEAREST)
        if use_mask_src is not None
        else None
    )

    src_gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
    ret_gray = cv2.cvtColor(ret, cv2.COLOR_RGB2GRAY)

    reason = "insufficient_features"
    try:
        sift = cv2.SIFT_create(nfeatures=3200, contrastThreshold=0.02)
        kp_ret, des_ret = sift.detectAndCompute(ret_gray, use_mask_ret)
        kp_src, des_src = sift.detectAndCompute(src_gray, use_mask_src)

        if des_ret is not None and des_src is not None and len(kp_ret) >= 6 and len(kp_src) >= 6:
            bf = cv2.BFMatcher(cv2.NORM_L2)
            knn = bf.knnMatch(des_ret, des_src, k=2)
            good = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
            if len(good) >= 6:
                pts_ret = np.float32([kp_ret[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                pts_src = np.float32([kp_src[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                M, inliers = cv2.estimateAffinePartial2D(
                    pts_ret,
                    pts_src,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=4.0,
                    maxIters=4000,
                    confidence=0.995,
                )
                if M is not None and inliers is not None:
                    inlier_mask = inliers.ravel().astype(bool)
                    n_inliers = int(inlier_mask.sum())
                    if n_inliers >= 6:
                        pred = cv2.transform(pts_ret[inlier_mask], M)
                        errs = np.linalg.norm(
                            pred.reshape(-1, 2) - pts_src[inlier_mask].reshape(-1, 2),
                            axis=1,
                        )
                        median_px = float(np.median(errs))
                        p95_px = float(np.percentile(errs, 95))
                        scale_est = float(np.hypot(M[0, 0], M[0, 1]))
                        expected_scale = sw / max(1.0, float(rw))
                        if (
                            0.5 * expected_scale <= scale_est <= 1.5 * expected_scale
                            and median_px <= 8.0
                        ):
                            aligned = cv2.warpAffine(
                                ret,
                                M,
                                (sw, sh),
                                flags=cv2.INTER_LANCZOS4,
                                borderMode=cv2.BORDER_REPLICATE,
                            )
                            return aligned, {
                                "mode": "sift_affine",
                                "inliers": n_inliers,
                                "median_px": round(median_px, 4),
                                "p95_px": round(p95_px, 4),
                            }
                        reason = f"unreliable_affine(scale={scale_est:.3f},median={median_px:.2f})"
                    else:
                        reason = f"insufficient_inliers({n_inliers})"
                else:
                    reason = "ransac_failed"
            else:
                reason = f"insufficient_matches({len(good)})"
        else:
            reason = f"insufficient_keypoints(ret={len(kp_ret or [])},src={len(kp_src or [])})"
    except Exception as exc:
        reason = f"sift_error:{exc}"

    if ar_diff <= 0.02:
        aligned = cv2.resize(ret, (sw, sh), interpolation=cv2.INTER_LANCZOS4)
        return aligned, {"mode": "resize_fallback", "reason": reason}

    raise ValueError(
        f"SIFT alignment failed ({reason}) and aspect ratio diff {ar_diff:.2%} exceeds 2% resize fallback threshold."
    )


def _extract_border_pixels(patch: Any, border: int = 3) -> Any:
    import numpy as np

    h, w = patch.shape[:2]
    b = max(1, min(border, h // 4 if h >= 4 else 1, w // 4 if w >= 4 else 1))
    top = patch[:b, :, :].reshape(-1, 3)
    bot = patch[h - b :, :, :].reshape(-1, 3)
    left = patch[b : h - b, :b, :].reshape(-1, 3) if h > 2 * b else np.empty((0, 3), dtype=patch.dtype)
    right = patch[b : h - b, w - b :, :].reshape(-1, 3) if h > 2 * b else np.empty((0, 3), dtype=patch.dtype)
    return np.concatenate([top, bot, left, right], axis=0)


def composite_direct_patches(
    src_rgb: Any,
    aligned_rgb: Any,
    regions: list[dict[str, Any]],
    *,
    feather_px: int = 3,
) -> Any:
    """Directly composite translated region patches onto HD ``src_rgb`` without LaMa.

    Pixels outside all region boxes remain 100% bit-for-bit identical to ``src_rgb``.
    """
    import cv2
    import numpy as np

    src = np.asarray(src_rgb, dtype=np.uint8)[:, :, :3]
    aligned = np.asarray(aligned_rgb, dtype=np.uint8)[:, :, :3]
    if aligned.shape[:2] != src.shape[:2]:
        aligned = cv2.resize(aligned, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_LANCZOS4)

    out = src.copy()
    h, w = src.shape[:2]
    fp = max(1, int(feather_px))

    for reg in regions or []:
        bbox = reg.get("bbox_xyxy")
        if not bbox or len(bbox) != 4:
            continue
        x0 = max(0, min(w, int(round(bbox[0]))))
        y0 = max(0, min(h, int(round(bbox[1]))))
        x1 = max(0, min(w, int(round(bbox[2]))))
        y1 = max(0, min(h, int(round(bbox[3]))))
        if x1 <= x0 or y1 <= y0:
            continue

        # Determine paste area: for enclosed white bubbles/boxes, expand cleanly inside
        # the connected bright interior within context_bbox_xyxy so slightly taller/wider
        # Chinese lines from Gemini are never clipped, while never crossing the dark border.
        ctx_raw = reg.get("context_bbox_xyxy")
        if ctx_raw and len(ctx_raw) == 4:
            cx0 = max(0, min(w, int(round(ctx_raw[0]))))
            cy0 = max(0, min(h, int(round(ctx_raw[1]))))
            cx1 = max(0, min(w, int(round(ctx_raw[2]))))
            cy1 = max(0, min(h, int(round(ctx_raw[3]))))
        else:
            cx0, cy0, cx1, cy1 = x0, y0, x1, y1

        src_tight = src[y0:y1, x0:x1]
        src_border = _extract_border_pixels(src_tight, border=3).astype(np.float32)
        src_lum = 0.299 * src_border[:, 0] + 0.587 * src_border[:, 1] + 0.114 * src_border[:, 2]
        src_chroma = np.max(src_border, axis=1) - np.min(src_border, axis=1)
        is_white_bubble = float(np.median(src_lum)) >= 235.0 and float(np.median(src_chroma)) <= 15.0

        use_interior_mask = None
        px0, py0, px1, py1 = x0, y0, x1, y1
        contains_text = cx0 <= x0 and cy0 <= y0 and cx1 >= x1 and cy1 >= y1
        if is_white_bubble and contains_text and (cx0, cy0, cx1, cy1) != (x0, y0, x1, y1):
            ctx_src = src[cy0:cy1, cx0:cx1]
            ctx_gray = cv2.cvtColor(ctx_src, cv2.COLOR_RGB2GRAY)
            # Treat pixels >= 210 as bright bubble interior; dark bubble outline (< 210) acts as hard wall
            bright = (ctx_gray >= 210).astype(np.uint8)
            # Include tight text bbox seed pixels so dark original glyphs inside bubble stay connected
            seed_y0, seed_y1 = y0 - cy0, y1 - cy0
            seed_x0, seed_x1 = x0 - cx0, x1 - cx0
            bright[seed_y0:seed_y1, seed_x0:seed_x1] = 1
            num_labels, labels = cv2.connectedComponents(bright, connectivity=4)
            if num_labels > 1:
                seed_labels = set(np.unique(labels[seed_y0:seed_y1, seed_x0:seed_x1])) - {0}
                if seed_labels:
                    interior = np.isin(labels, list(seed_labels)).astype(np.uint8)
                    # Erode slightly away from the dark bubble wall, then union with tight bbox
                    eroded = cv2.erode(interior, np.ones((5, 5), dtype=np.uint8), iterations=1)
                    eroded[seed_y0:seed_y1, seed_x0:seed_x1] = 1
                    ys, xs = np.nonzero(eroded)
                    if len(ys) > 0:
                        px0 = cx0 + int(xs.min())
                        py0 = cy0 + int(ys.min())
                        px1 = cx0 + int(xs.max()) + 1
                        py1 = cy0 + int(ys.max()) + 1
                        use_interior_mask = eroded[
                            py0 - cy0 : py1 - cy0, px0 - cx0 : px1 - cx0
                        ].astype(np.float32)

        src_patch = src[py0:py1, px0:px1]
        ret_patch = aligned[py0:py1, px0:px1].astype(np.float32)
        ph, pw = src_patch.shape[:2]

        if is_white_bubble:
            src_bg = np.median(src_border, axis=0)
            ret_border = _extract_border_pixels(ret_patch, border=3)
            ret_border_lum = 0.299 * ret_border[:, 0] + 0.587 * ret_border[:, 1] + 0.114 * ret_border[:, 2]
            bright_ret = ret_border[ret_border_lum >= 180.0]
            ret_bg = np.median(bright_ret, axis=0) if len(bright_ret) > 0 else np.median(ret_border, axis=0)
            delta = src_bg - ret_bg
            if float(np.linalg.norm(delta)) > 1.0:
                patch_lum = 0.299 * ret_patch[:, :, 0] + 0.587 * ret_patch[:, :, 1] + 0.114 * ret_patch[:, :, 2]
                bg_weight = np.clip((patch_lum - 90.0) / 110.0, 0.0, 1.0)[..., None]
                ret_patch = np.clip(ret_patch + delta[None, None, :] * bg_weight, 0.0, 255.0)

        if use_interior_mask is not None:
            k = fp * 2 + 1
            mask = cv2.GaussianBlur(use_interior_mask, (k, k), 0)
            # Zero out outside the connected interior so dark bubble outline is never blurred
            mask = np.clip(mask * use_interior_mask, 0.0, 1.0)
            max_v = float(mask.max())
            if max_v > 1e-6:
                mask = np.clip(mask / max_v, 0.0, 1.0)
        else:
            mask = np.zeros((ph, pw), dtype=np.float32)
            inset = min(fp, max(0, min(ph, pw) // 4))
            if inset > 0 and ph > 2 * inset and pw > 2 * inset:
                mask[inset : ph - inset, inset : pw - inset] = 1.0
                k = fp * 2 + 1
                mask = cv2.GaussianBlur(mask, (k, k), 0)
                max_v = float(mask.max())
                if max_v > 1e-6:
                    mask = np.clip(mask / max_v, 0.0, 1.0)
            else:
                mask[:, :] = 1.0

        alpha = mask[..., None]
        blended = np.clip(
            np.round(ret_patch * alpha + src_patch.astype(np.float32) * (1.0 - alpha)),
            0.0,
            255.0,
        ).astype(np.uint8)
        out[py0:py1, px0:px1] = blended

    return out
