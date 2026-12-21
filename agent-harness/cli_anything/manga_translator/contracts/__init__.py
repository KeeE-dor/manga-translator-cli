"""Public contract exports for manga-translator-cli."""

from __future__ import annotations

from cli_anything.manga_translator.contracts.errors import (
    EXIT_CDP_UNAVAILABLE,
    EXIT_CODE_LABELS,
    EXIT_GATE_MISMATCH,
    EXIT_GATEWAY_UNREACHABLE,
    EXIT_NEEDS_HUMAN,
    EXIT_RATE_LIMITED,
    EXIT_TIMEOUT,
    HARD_FATAL_EXIT_CODES,
    MangaCliError,
)
from cli_anything.manga_translator.contracts.models import (
    EngineCapabilities,
    HealthStatus,
    TextBlock,
    TranslateReply,
    TranslatorCapabilities,
)
from cli_anything.manga_translator.contracts.presets import EXPORT_PRESETS
from cli_anything.manga_translator.contracts.protocols import (
    EngineBackend,
    EngineSession,
    TranslatorBackend,
)

__all__ = [
    "EXIT_CDP_UNAVAILABLE",
    "EXIT_CODE_LABELS",
    "EXIT_GATE_MISMATCH",
    "EXIT_GATEWAY_UNREACHABLE",
    "EXIT_NEEDS_HUMAN",
    "EXIT_RATE_LIMITED",
    "EXIT_TIMEOUT",
    "EXPORT_PRESETS",
    "EngineBackend",
    "EngineCapabilities",
    "EngineSession",
    "HARD_FATAL_EXIT_CODES",
    "HealthStatus",
    "MangaCliError",
    "TextBlock",
    "TranslateReply",
    "TranslatorBackend",
    "TranslatorCapabilities",
]
