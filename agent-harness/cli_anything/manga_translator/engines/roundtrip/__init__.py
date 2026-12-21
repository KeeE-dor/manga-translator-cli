"""Pluggable image-roundtrip engine (white-background guide -> Gemini Web image -> direct patch composite)."""

from __future__ import annotations

from cli_anything.manga_translator.engines.roundtrip.engine import RoundtripEngine
from cli_anything.manga_translator.engines.roundtrip.guide import DEFAULT_ROUNDTRIP_PROMPT

__all__ = [
    "DEFAULT_ROUNDTRIP_PROMPT",
    "RoundtripEngine",
]
