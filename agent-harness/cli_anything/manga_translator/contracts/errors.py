"""Unified error hierarchy and exit codes for manga-translator-cli."""

from __future__ import annotations

from typing import Any, Optional

EXIT_NEEDS_HUMAN: int = 4
EXIT_TIMEOUT: int = 5
EXIT_GATEWAY_UNREACHABLE: int = 10
EXIT_CDP_UNAVAILABLE: int = 12
EXIT_GATE_MISMATCH: int = 13
EXIT_RATE_LIMITED: int = 15

HARD_FATAL_EXIT_CODES: frozenset[int] = frozenset(
    {
        EXIT_NEEDS_HUMAN,
        EXIT_GATEWAY_UNREACHABLE,
        EXIT_CDP_UNAVAILABLE,
        EXIT_GATE_MISMATCH,
        EXIT_RATE_LIMITED,
    }
)

EXIT_CODE_LABELS: dict[int, str] = {
    EXIT_NEEDS_HUMAN: "needs_human",
    EXIT_TIMEOUT: "timeout",
    EXIT_GATEWAY_UNREACHABLE: "gateway_unreachable",
    EXIT_CDP_UNAVAILABLE: "cdp_unavailable",
    EXIT_GATE_MISMATCH: "gate_mismatch",
    EXIT_RATE_LIMITED: "rate_limited",
}


class MangaCliError(RuntimeError):
    """Base structured error shared across all CLI backends and translators."""

    def __init__(
        self,
        message: str,
        *,
        exit_code: int = 1,
        error: str = "manga_cli_error",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.exit_code: int = int(exit_code)
        self.error: str = error
        self.details: dict[str, Any] = details or {}

    def to_payload(self) -> dict[str, Any]:
        """Serialize this error into a structured JSON-ready dictionary."""
        return {
            "ok": False,
            "error": self.error,
            "message": str(self),
            "exit_code": self.exit_code,
            "details": self.details,
        }
