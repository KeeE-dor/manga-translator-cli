"""Export Koharu text layers alongside the original images for MTU editing."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.core.page_data import get_work_json_path


def _norm_rgb(value: Any, default: list[int]) -> list[int]:
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        try:
            channels = [float(c) for c in value[:3]]
            if all(math.isfinite(c) for c in channels):
                if any(isinstance(c, float) for c in value[:3]) and all(0.0 <= c <= 1.0 for c in channels):
                    return [max(0, min(255, int(round(c * 255.0)))) for c in channels]
                return [max(0, min(255, int(round(c)))) for c in channels]
        except (TypeError, ValueError):
            pass
    return list(default)


def _rgb_to_hex(rgb: list[int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _get_inpainted_dest_path(image_path: str) -> Path:
    img = Path(image_path).expanduser().resolve()
    ext = img.suffix or ".png"
    return img.parent / "manga_translator_work" / "inpainted" / f"{img.stem}_inpainted{ext}"


def _is_path_within(candidate: Path, directory: Path) -> bool:
    try:
        candidate.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


def _validate_clean_inpainted_candidate(
    candidate_path: Path,
    *,
    image_path: str,
    rendered_output_dir: Optional[Path | str],
) -> Path:
    cand = Path(candidate_path).expanduser().resolve()
    if rendered_output_dir is not None:
        out_dir = Path(rendered_output_dir).expanduser().resolve()
        if cand == out_dir or _is_path_within(cand, out_dir):
            raise ValueError("Rejected rendered output file as clean inpainted background")
    img_chinese = Path(image_path).expanduser().resolve().parent / "Chinese"
    if _is_path_within(cand, img_chinese):
        raise ValueError("Rejected Chinese/ rendered file as clean inpainted background")
    if any(part.lower() == "chinese" for part in cand.parent.parts):
        raise ValueError("Rejected Chinese/ directory file as clean inpainted background")
    return cand


def _probe_image_size(image_path: str, blocks: Any) -> Optional[tuple[int, int]]:
    img_file = Path(image_path)
    if img_file.is_file():
        try:
            from PIL import Image

            with Image.open(img_file) as im:
                w, h = im.size
                if w > 0 and h > 0:
                    return (int(w), int(h))
        except Exception:
            pass
    for blk in blocks or ():
        meta = getattr(blk, "metadata", None)
        if isinstance(meta, dict) and isinstance(meta.get("page_size"), (list, tuple)) and len(meta["page_size"]) >= 2:
            try:
                w, h = float(meta["page_size"][0]), float(meta["page_size"][1])
                if math.isfinite(w) and math.isfinite(h) and w > 0 and h > 0:
                    return (int(round(w)), int(round(h)))
            except (TypeError, ValueError):
                pass
    return None


def _build_inpainted_and_mask(
    image_path: str,
    clean_inpainted_path: Path,
    regions: list[dict[str, Any]],
) -> tuple[int, int, str, Any]:
    """Load original + clean inpainted images and compute refined 8-bit PNG mask_raw."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    with Image.open(image_path) as orig_im:
        orig_rgb = orig_im.convert("RGB")
    orig_w, orig_h = orig_rgb.size

    with Image.open(clean_inpainted_path) as inp_im:
        inp_rgb = inp_im.convert("RGB")
    if inp_rgb.size != (orig_w, orig_h):
        inp_rgb = inp_rgb.resize((orig_w, orig_h), Image.Resampling.LANCZOS)

    orig_arr = np.asarray(orig_rgb, dtype=np.int16)
    inp_arr = np.asarray(inp_rgb, dtype=np.int16)
    diff = np.max(np.abs(orig_arr - inp_arr), axis=2)
    diff_mask = (diff > 15).astype(np.uint8) * 255
    mask_img = Image.fromarray(diff_mask, mode="L").filter(ImageFilter.MaxFilter(5))

    if regions:
        draw = ImageDraw.Draw(mask_img)
        for region in regions:
            for poly in region.get("lines") or ():
                pts = [(float(p[0]), float(p[1])) for p in poly]
                if len(pts) >= 3:
                    draw.polygon(pts, fill=255)

    buf = io.BytesIO()
    mask_img.save(buf, format="PNG")
    mask_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return orig_w, orig_h, mask_b64, inp_rgb


def _region(
    block: Any,
    *,
    target_lang: str = "CHS",
    region_index: int = 0,
    image_size: Optional[tuple[int, int]] = None,
) -> dict[str, Any]:
    xyxy = getattr(block, "xyxy", None)
    if not xyxy or len(xyxy) != 4 or not all(math.isfinite(float(v)) for v in xyxy):
        raise ValueError(f"region[{region_index}]: missing or non-finite bounds")
    x, y, right, bottom = (float(v) for v in xyxy)
    if right <= x or bottom <= y:
        raise ValueError(f"region[{region_index}]: non-positive bounds")
    if image_size is not None:
        img_w, img_h = image_size
        if right <= 0 or bottom <= 0 or x >= img_w or y >= img_h:
            raise ValueError(f"region[{region_index}]: out_of_bounds")

    meta = getattr(block, "metadata", None)
    if not isinstance(meta, dict):
        meta = {}

    direction = meta.get("direction")
    if direction not in ("vertical", "horizontal", "auto"):
        direction = "auto"

    alignment = meta.get("alignment")
    if alignment not in ("left", "center", "right", "auto"):
        alignment = "auto"

    font_size = max(1, round(min(right - x, bottom - y)))
    raw_fs = meta.get("font_size")
    if raw_fs is not None:
        try:
            fs_val = float(raw_fs)
            if math.isfinite(fs_val) and fs_val > 0:
                font_size = max(1, round(fs_val))
        except (TypeError, ValueError):
            pass

    fg_colors = _norm_rgb(meta.get("fg_color"), [0, 0, 0])
    bg_colors = _norm_rgb(meta.get("bg_color"), [255, 255, 255])

    angle: float | int = 0
    raw_angle = meta.get("angle")
    if raw_angle is not None:
        try:
            ang_val = float(raw_angle)
            if math.isfinite(ang_val):
                angle = ang_val
        except (TypeError, ValueError):
            pass

    stroke_width = 0.2
    raw_sw = meta.get("stroke_width")
    if raw_sw is not None:
        try:
            sw_val = float(raw_sw)
            if math.isfinite(sw_val) and sw_val >= 0:
                if sw_val > 1.0:
                    stroke_width = round(min(0.5, sw_val / (2.0 * max(1.0, float(font_size)))), 3)
                else:
                    stroke_width = round(min(0.5, sw_val), 3)
        except (TypeError, ValueError):
            pass

    return {
        "text": block.text,
        "texts": [block.text],
        "translation": block.translation,
        "translation_raw": block.translation,
        "lines": [[[x, y], [right, y], [right, bottom], [x, bottom]]],
        "center": [(x + right) / 2, (y + bottom) / 2],
        "target_lang": target_lang,
        "line_spacing": 1.0,
        "letter_spacing": 1.0,
        "stroke_width": stroke_width,
        "angle": angle,
        "direction": direction,
        "alignment": alignment,
        "font_size": font_size,
        "fg_colors": fg_colors,
        "font_color": _rgb_to_hex(fg_colors),
        "bg_colors": bg_colors,
        "bg_color": list(bg_colors),
    }


def _lookup_clean_inpainted(
    clean_inpainted_map: Optional[dict[str, Path | str]],
    raw_path: Any,
    resolved_image: str,
) -> Optional[Path]:
    if not clean_inpainted_map:
        return None
    for key in (resolved_image, str(raw_path)):
        if key in clean_inpainted_map and clean_inpainted_map[key] is not None:
            return Path(clean_inpainted_map[key])
    for map_k, map_v in clean_inpainted_map.items():
        if map_v is None:
            continue
        try:
            if str(Path(map_k).expanduser().resolve()) == resolved_image:
                return Path(map_v)
        except OSError:
            continue
    return None


def export_pages(
    pages: Any,
    *,
    clean_inpainted_map: Optional[dict[str, Path | str]] = None,
    rendered_output_dir: Optional[Path | str] = None,
    target_lang: str = "CHS",
) -> dict[str, Any]:
    """Never replace a reviewer's edits; isolate single-page failures."""
    seen_dests: set[Path] = set()
    written: list[str] = []
    preserved: list[str] = []
    inpainted_written: list[str] = []
    inpainted_preserved: list[str] = []
    failed_pages: list[dict[str, str]] = []

    for path, blocks in pages:
        image = str(Path(path).expanduser().resolve())
        try:
            dest = get_work_json_path(image)
            if dest in seen_dests:
                raise ValueError(f"Multiple images map to the same MTU file: {dest}")
            seen_dests.add(dest)

            block_list = list(blocks)
            clean_candidate = _lookup_clean_inpainted(clean_inpainted_map, path, image)
            verified_clean: Optional[Path] = None
            if clean_candidate is not None:
                verified_clean = _validate_clean_inpainted_candidate(
                    clean_candidate,
                    image_path=image,
                    rendered_output_dir=rendered_output_dir,
                )

            image_size = _probe_image_size(image, block_list)
            json_exists = dest.exists()
            regions: list[dict[str, Any]] = []
            if not json_exists:
                regions = [
                    _region(
                        block,
                        target_lang=target_lang,
                        region_index=idx,
                        image_size=image_size,
                    )
                    for idx, block in enumerate(block_list)
                ]

            image_entry: dict[str, Any] = {"regions": regions}
            inpainted_img_obj: Any = None
            if verified_clean is not None and verified_clean.is_file():
                orig_w, orig_h, mask_b64, inpainted_img_obj = _build_inpainted_and_mask(
                    image,
                    verified_clean,
                    regions,
                )
                image_entry["original_width"] = orig_w
                image_entry["original_height"] = orig_h
                image_entry["mask_raw"] = mask_b64
                image_entry["mask_is_refined"] = True
            elif image_size is not None:
                image_entry["original_width"] = image_size[0]
                image_entry["original_height"] = image_size[1]

            if json_exists:
                preserved.append(str(dest))
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                payload = json.dumps({image: image_entry}, ensure_ascii=False, indent=2, allow_nan=False)
                try:
                    with dest.open("x", encoding="utf-8") as stream:
                        stream.write(payload)
                except FileExistsError:
                    preserved.append(str(dest))
                else:
                    written.append(str(dest))

            if inpainted_img_obj is not None:
                inp_dest = _get_inpainted_dest_path(image)
                if inp_dest.exists():
                    inpainted_preserved.append(str(inp_dest))
                else:
                    inp_dest.parent.mkdir(parents=True, exist_ok=True)
                    if inp_dest.suffix.lower() == ".webp":
                        inpainted_img_obj.save(inp_dest, lossless=True)
                    else:
                        inpainted_img_obj.save(inp_dest)
                    inpainted_written.append(str(inp_dest))
        except Exception as exc:
            failed_pages.append({"image_path": image, "error": str(exc)})

    return {
        "ok": len(failed_pages) == 0,
        "written": written,
        "preserved": preserved,
        "inpainted_written": inpainted_written,
        "inpainted_preserved": inpainted_preserved,
        "failed_pages": failed_pages,
    }
