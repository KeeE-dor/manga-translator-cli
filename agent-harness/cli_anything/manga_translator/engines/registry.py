"""Vision/inpaint/render engine registry and static capability declarations."""

from __future__ import annotations

from typing import Any, Callable, Optional

from cli_anything.manga_translator.contracts.models import EngineCapabilities
from cli_anything.manga_translator.contracts.protocols import EngineBackend
from cli_anything.manga_translator.engines.koharu.engine import KoharuEngine
from cli_anything.manga_translator.engines.mtu.engine import MtuEngine
from cli_anything.manga_translator.engines.roundtrip.engine import RoundtripEngine

_ENGINE_REGISTRY: dict[str, Callable[..., Any]] = {}
_ENGINE_CAPABILITIES: dict[str, EngineCapabilities] = {}


def _normalize_name(name: str) -> str:
    key = str(name or "").strip().lower()
    if not key:
        raise ValueError("Engine backend name must be a non-empty string.")
    return key


def register_engine(
    name: str,
    factory: Callable[..., Any],
    *,
    capabilities: Optional[EngineCapabilities] = None,
    overwrite: bool = True,
) -> None:
    """Register an engine backend factory (and optional static capabilities)."""
    key = _normalize_name(name)
    if not overwrite and key in _ENGINE_REGISTRY:
        raise ValueError(f"Engine backend '{key}' is already registered.")
    _ENGINE_REGISTRY[key] = factory
    if capabilities is not None:
        _ENGINE_CAPABILITIES[key] = capabilities


def list_engines() -> list[str]:
    """Return the names of all registered engine backends."""
    return list(_ENGINE_REGISTRY.keys())


def get_engine(name: str, **kwargs: Any) -> EngineBackend:
    """Instantiate a registered engine backend by name."""
    key = _normalize_name(name)
    factory = _ENGINE_REGISTRY.get(key)
    if factory is None:
        available = ", ".join(list_engines())
        raise KeyError(f"Unknown engine backend '{name}'. Available: {available}")
    return factory(**kwargs)


def get_engine_capabilities(name: str) -> EngineCapabilities:
    """Return static ``EngineCapabilities`` for a registered engine."""
    key = _normalize_name(name)
    if key in _ENGINE_CAPABILITIES:
        return _ENGINE_CAPABILITIES[key]
    factory = _ENGINE_REGISTRY.get(key)
    if factory is not None:
        return factory().capabilities()
    available = ", ".join(sorted(set(_ENGINE_REGISTRY.keys()) | set(_ENGINE_CAPABILITIES.keys())))
    raise KeyError(f"Unknown engine capabilities '{name}'. Available: {available}")


register_engine(
    "mtu",
    MtuEngine,
    capabilities=MtuEngine.CAPABILITIES,
)


register_engine(
    "koharu",
    KoharuEngine,
    capabilities=KoharuEngine.CAPABILITIES,
)


register_engine(
    "roundtrip",
    RoundtripEngine,
    capabilities=RoundtripEngine.CAPABILITIES,
)


__all__ = [
    "get_engine",
    "get_engine_capabilities",
    "list_engines",
    "register_engine",
]
