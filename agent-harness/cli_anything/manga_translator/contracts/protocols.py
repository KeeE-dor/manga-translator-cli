"""Structural protocols for modular engine and translator backends."""

from __future__ import annotations

from typing import Any, Optional, Protocol, runtime_checkable

from cli_anything.manga_translator.contracts.models import (
    EngineCapabilities,
    HealthStatus,
    TranslateReply,
    TranslatorCapabilities,
)


@runtime_checkable
class EngineSession(Protocol):
    """Long-lived worker session capable of executing per-page vision/render stages."""

    def __enter__(self) -> "EngineSession": ...

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool: ...

    def close(self) -> None: ...

    def extract_page(
        self,
        image_path: str,
        *,
        overwrite: bool = True,
        config_overrides: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]: ...

    def inpaint_page(
        self,
        image_path: str,
        *,
        overwrite: bool = True,
        config_overrides: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]: ...

    def render_page(
        self,
        image_path: str,
        *,
        output_dir: Optional[str] = None,
        save_to_chinese_dir: bool = True,
        output_format: Optional[str] = None,
        overwrite: bool = True,
        config_overrides: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]: ...


@runtime_checkable
class EngineBackend(Protocol):
    """Contract implemented by any image-processing engine backend (e.g. MTU)."""

    name: str

    def capabilities(self) -> EngineCapabilities: ...

    def health_check(self) -> HealthStatus: ...

    def run_stage(
        self,
        stage: str,
        image_paths: list[str],
        *,
        config_overrides: Optional[dict[str, Any]] = None,
        output_dir: Optional[str] = None,
        save_to_chinese_dir: bool = True,
        output_format: Optional[str] = None,
        overwrite: bool = True,
        timeout_sec: int = 3600,
    ) -> dict[str, Any]: ...

    def open_session(
        self,
        *,
        config_overrides: Optional[dict[str, Any]] = None,
        timeout_sec: int = 3600,
    ) -> EngineSession: ...


@runtime_checkable
class TranslatorBackend(Protocol):
    """Contract implemented by any translation transport backend (API, CDP, GemLatch, etc.)."""

    name: str

    def capabilities(self) -> TranslatorCapabilities: ...

    def health_check(self) -> HealthStatus: ...

    def translate_batch(
        self,
        prompt: str,
        *,
        attachments: Optional[list[str]] = None,
        continue_chat: bool = False,
        timeout_sec: int = 600,
        **kwargs: Any,
    ) -> TranslateReply: ...
