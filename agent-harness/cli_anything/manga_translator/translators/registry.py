"""Translator backend registry and static capability declarations."""

from __future__ import annotations

from typing import Any, Callable, Optional

from cli_anything.manga_translator.contracts.models import TranslatorCapabilities
from cli_anything.manga_translator.contracts.protocols import TranslatorBackend
from cli_anything.manga_translator.translators.api import ApiTranslator
from cli_anything.manga_translator.translators.cdp import CdpTranslator
from cli_anything.manga_translator.translators.cmd import CmdTranslator
from cli_anything.manga_translator.translators.gemlatch import GemlatchTranslator

_TRANSLATOR_REGISTRY: dict[str, Callable[..., Any]] = {}
_TRANSLATOR_CAPABILITIES: dict[str, TranslatorCapabilities] = {}


def _normalize_name(name: str) -> str:
    key = str(name or "").strip().lower()
    if not key:
        raise ValueError("Translator backend name must be a non-empty string.")
    return key


def register_translator(
    name: str,
    factory: Callable[..., Any],
    *,
    capabilities: Optional[TranslatorCapabilities] = None,
    overwrite: bool = True,
) -> None:
    """Register a translator backend factory (and optional static capabilities)."""
    key = _normalize_name(name)
    if not overwrite and key in _TRANSLATOR_REGISTRY:
        raise ValueError(f"Translator backend '{key}' is already registered.")
    _TRANSLATOR_REGISTRY[key] = factory
    if capabilities is not None:
        _TRANSLATOR_CAPABILITIES[key] = capabilities


def supports_concurrent(name: str) -> bool:
    """Only registered transports that opt in can run on the translation thread."""
    key = _normalize_name(name)
    return key in _TRANSLATOR_REGISTRY and get_translator_capabilities(key).supports_concurrent


def list_translators() -> list[str]:
    """Return the names of all registered translator backends."""
    return list(_TRANSLATOR_REGISTRY.keys())


def get_translator(name: str, **kwargs: Any) -> TranslatorBackend:
    """Instantiate a registered translator backend by name."""
    key = _normalize_name(name)
    factory = _TRANSLATOR_REGISTRY.get(key)
    if factory is None:
        available = ", ".join(list_translators())
        raise KeyError(f"Unknown translator backend '{name}'. Available: {available}")
    return factory(**kwargs)


def get_translator_capabilities(name: str) -> TranslatorCapabilities:
    """Return static ``TranslatorCapabilities`` for a known translator mode."""
    key = _normalize_name(name)
    if key in _TRANSLATOR_CAPABILITIES:
        return _TRANSLATOR_CAPABILITIES[key]
    factory = _TRANSLATOR_REGISTRY.get(key)
    if factory is not None:
        return factory().capabilities()
    available = ", ".join(sorted(set(_TRANSLATOR_REGISTRY.keys()) | set(_TRANSLATOR_CAPABILITIES.keys())))
    raise KeyError(f"Unknown translator capabilities '{name}'. Available: {available}")


register_translator(
    "cdp",
    CdpTranslator,
    capabilities=TranslatorCapabilities(
        name="cdp",
        supports_concurrent=True,
        supports_continue_chat=True,
        supports_multimodal=True,
        supports_delete_old_chat=True,
        preferred_idle_flush_sec=8.0,
        requires_gateway=False,
        requires_browser=True,
    ),
)

register_translator(
    "gemlatch",
    GemlatchTranslator,
    capabilities=TranslatorCapabilities(
        name="gemlatch",
        supports_concurrent=True,
        supports_continue_chat=True,
        supports_multimodal=True,
        supports_delete_old_chat=True,
        preferred_idle_flush_sec=1.5,
        requires_gateway=True,
        requires_browser=True,
    ),
)

register_translator(
    "api",
    ApiTranslator,
    capabilities=TranslatorCapabilities(
        name="api",
        supports_concurrent=True,
        supports_continue_chat=False,
        supports_multimodal=True,
        supports_delete_old_chat=False,
        preferred_idle_flush_sec=1.5,
        requires_gateway=False,
        requires_browser=False,
    ),
)

register_translator(
    "cmd",
    CmdTranslator,
    capabilities=TranslatorCapabilities(
        name="cmd",
        supports_continue_chat=False,
        supports_multimodal=False,
        supports_delete_old_chat=False,
        preferred_idle_flush_sec=1.5,
        requires_gateway=False,
        requires_browser=False,
    ),
)

_TRANSLATOR_CAPABILITIES["agent"] = TranslatorCapabilities(
    name="agent",
    supports_continue_chat=False,
    supports_multimodal=False,
    supports_delete_old_chat=False,
    preferred_idle_flush_sec=1.5,
    requires_gateway=False,
    requires_browser=False,
)


__all__ = [
    "get_translator",
    "get_translator_capabilities",
    "list_translators",
    "supports_concurrent",
    "register_translator",
]

def pipeline_modes() -> tuple[str, ...]:
    """Preserve CLI ordering and include registered concurrent backends."""
    modes = ("gemlatch", "cdp", "agent", "api", "cmd", "builtin", "manual")
    return modes + tuple(k for k in list_translators() if k not in modes and supports_concurrent(k))
