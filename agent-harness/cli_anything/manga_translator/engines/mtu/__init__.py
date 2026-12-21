"""MTU (manga-translator-ui) vision/inpaint/render engine package."""

from __future__ import annotations

from cli_anything.manga_translator.engines.mtu.engine import MtuEngine, MtuSession
from cli_anything.manga_translator.engines.mtu.reading_order import (
    detect_manga_panels,
    order_regions_for_reading,
)
from cli_anything.manga_translator.engines.mtu.worker_client import (
    WORKER_RUNTIME_PATH,
    PersistentBackendWorker,
    find_backend_python,
    find_gemlatch_binary,
    run_backend_stage,
)


def __getattr__(name: str):
    if name == "read_page_blocks":
        from cli_anything.manga_translator.engines.mtu.storage import read_page_blocks

        return read_page_blocks
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "MtuEngine",
    "MtuSession",
    "PersistentBackendWorker",
    "WORKER_RUNTIME_PATH",
    "detect_manga_panels",
    "find_backend_python",
    "find_gemlatch_binary",
    "order_regions_for_reading",
    "read_page_blocks",
    "run_backend_stage",
]
