"""Export Koharu text layers alongside the original images for MTU editing."""
import json
import math
from pathlib import Path

from cli_anything.manga_translator.core.page_data import get_work_json_path


def _region(block):
    if not block.xyxy or not all(map(math.isfinite, block.xyxy)):
        raise ValueError("Missing or non-finite Koharu text bounds")
    x, y, right, bottom = block.xyxy
    if right <= x or bottom <= y:
        raise ValueError(f"Invalid Koharu text bounds: {block.xyxy}")
    return {
        "text": block.text, "texts": [block.text], "translation": block.translation,
        "lines": [[[x, y], [right, y], [right, bottom], [x, bottom]]],
        "center": [(x + right) / 2, (y + bottom) / 2],
        "line_spacing": 1.0, "letter_spacing": 1.0, "stroke_width": 0.2,
        "angle": 0, "direction": "auto", "alignment": "auto",
        "font_size": max(1, round(min(right - x, bottom - y))),
        "fg_colors": [0, 0, 0], "bg_colors": [255, 255, 255],
    }


def export_pages(pages):
    """Never replace a reviewer's edits, including legacy sidecars."""
    pending = {}
    preserved = []
    for path, blocks in pages:
        image = str(Path(path).resolve())
        dest = get_work_json_path(image)
        if dest in pending:
            raise ValueError(f"Multiple images map to the same MTU file: {dest}")
        if dest.exists():
            preserved.append(str(dest))
            continue
        try:
            regions = [_region(block) for block in blocks]
        except ValueError as exc:
            raise ValueError(f"{image}: {exc}") from exc
        pending[dest] = {image: {"regions": regions}}

    written = []
    for dest, data in pending.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
        try:
            with dest.open("x", encoding="utf-8") as stream:
                stream.write(payload)
        except FileExistsError:
            preserved.append(str(dest))
        else:
            written.append(str(dest))
    return {"ok": True, "written": written, "preserved": preserved}
