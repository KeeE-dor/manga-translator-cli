"""Pluggable vision/inpainting/rendering engine layer."""

from __future__ import annotations

from cli_anything.manga_translator.engines.mtu import MtuEngine, MtuSession
from cli_anything.manga_translator.engines.registry import (
    get_engine,
    get_engine_capabilities,
    list_engines,
    register_engine,
)

__all__ = [
    "MtuEngine",
    "MtuSession",
    "get_engine",
    "get_engine_capabilities",
    "list_engines",
    "register_engine",
]
