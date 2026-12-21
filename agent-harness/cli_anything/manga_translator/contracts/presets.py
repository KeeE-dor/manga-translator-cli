"""Shared export presets decoupled from pipeline execution."""

from __future__ import annotations

from typing import Any

EXPORT_PRESETS: dict[str, dict[str, Any]] = {
    "chinese_png": {
        "name": "chinese_png",
        "description": "Save rendered PNG files to <source_dir>/Chinese/.",
        "save_to_chinese_dir": True,
        "output_format": "png",
        "inpaint_only": False,
    },
    "chinese_original": {
        "name": "chinese_original",
        "description": "Save rendered images in original extension to <source_dir>/Chinese/.",
        "save_to_chinese_dir": True,
        "output_format": None,
        "inpaint_only": False,
    },
    "custom_png": {
        "name": "custom_png",
        "description": "Save rendered PNG files to an explicit --output-dir.",
        "save_to_chinese_dir": False,
        "output_format": "png",
        "inpaint_only": False,
    },
    "custom_webp": {
        "name": "custom_webp",
        "description": "Save rendered WebP files to an explicit --output-dir.",
        "save_to_chinese_dir": False,
        "output_format": "webp",
        "inpaint_only": False,
    },
    "inpaint_only": {
        "name": "inpaint_only",
        "description": "Erase text into manga_translator_work/inpainted/ without rendering text.",
        "save_to_chinese_dir": False,
        "output_format": None,
        "inpaint_only": True,
    },
}
