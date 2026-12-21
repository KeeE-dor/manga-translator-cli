"""Engine- and translator-agnostic data models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class TextBlock:
    """Backend-neutral representation of a detected/translated manga text region."""

    text: str
    translation: str = ""
    lines: list[Any] = field(default_factory=list)
    xyxy: Optional[tuple[float, float, float, float]] = None
    angle: float = 0.0
    font_size: Optional[int] = None
    direction: Optional[str] = None
    alignment: Optional[str] = None
    fg_color: Optional[str] = None
    bg_color: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class HealthStatus:
    """Structured health check result for an engine or translator backend."""

    ok: bool
    backend: str = ""
    detail: str = ""
    error: Optional[str] = None
    exit_code: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class TranslateReply:
    """Normalized reply returned by a translator backend call."""

    text: str
    raw_payload: dict[str, Any] = field(default_factory=dict)
    chat_url: Optional[str] = None
    model: Optional[str] = None
    provider: Optional[str] = None
    usage: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: int = 0


@dataclass(frozen=True)
class EngineCapabilities:
    """Feature flags advertised by a vision/rendering engine backend."""

    name: str = ""
    supports_extract: bool = True
    supports_inpaint: bool = True
    supports_render: bool = True
    supports_builtin_translate: bool = False
    supports_persistent_session: bool = False
    supports_gpu: bool = True
    supports_concurrent_pages: bool = False
    supports_inpaint_stage: bool = True
    supports_external_edit: bool = False
    supports_openai_bridge: bool = False
    supports_agent_bridge: bool = False
    supports_image_roundtrip: bool = False
    output_formats: tuple[str, ...] = ("png", "jpg", "webp")
    uses_project_artifacts: bool = False


@dataclass(frozen=True)
class TranslatorCapabilities:
    """Feature flags advertised by a text translation backend."""

    name: str = ""
    supports_multimodal: bool = False
    supports_continue_chat: bool = False
    supports_glossary_extraction: bool = True
    supports_streaming: bool = False
    requires_browser: bool = False
    supports_delete_old_chat: bool = False
    preferred_idle_flush_sec: float = 0.0
    requires_gateway: bool = False
    supports_concurrent: bool = False
