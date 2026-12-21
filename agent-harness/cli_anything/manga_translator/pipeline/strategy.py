"""Select the execution path before opening a session or modifying engine config."""
from enum import Enum
from cli_anything.manga_translator.contracts.protocols import EngineBackend


class EngineStrategy(Enum):
    BUILTIN = "builtin"
    AGENT_BRIDGE = "agent_bridge"
    BRIDGE = "bridge"
    IMAGE_ROUNDTRIP = "image_roundtrip"
    EXTERNAL = "external"


def uses_project_artifacts(engine: EngineBackend, key: str) -> bool:
    """Older MTU adapters predate the artifact flag."""
    if key == "mtu":
        return True
    return getattr(engine.capabilities(), "uses_project_artifacts", False) is True


def select_strategy(engine: EngineBackend, via: str, requested: str) -> EngineStrategy:
    caps = engine.capabilities()
    mode = str(requested or "bridge").strip().lower()
    if caps.supports_image_roundtrip and callable(getattr(engine, "run_image_roundtrip_pipeline", None)):
        if via in {"cdp", "manual"}:
            return EngineStrategy.IMAGE_ROUNDTRIP
    if (mode == "builtin" or via == "builtin") and caps.supports_builtin_translate:
        if callable(getattr(engine, "run_builtin_pipeline", None)):
            return EngineStrategy.BUILTIN
    if via == "agent" and caps.supports_agent_bridge:
        if callable(getattr(engine, "start_agent_bridge_session", None)):
            return EngineStrategy.AGENT_BRIDGE
    if mode == "bridge" and via in {"cmd", "api", "cdp", "gemlatch"}:
        if caps.supports_openai_bridge and callable(getattr(engine, "run_bridge_pipeline", None)):
            return EngineStrategy.BRIDGE
    return EngineStrategy.EXTERNAL
