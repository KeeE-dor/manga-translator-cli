"""Koharu 0.127.x MCP engine backend and local OpenAI-compatible translation bridge."""

from __future__ import annotations

from cli_anything.manga_translator.engines.koharu.engine import (
    DEFAULT_KOHARU_MCP_URL,
    KoharuEngine,
    KoharuSession,
)
from cli_anything.manga_translator.engines.koharu.launcher import (
    KoharuConfigOverlay,
    ensure_koharu_ready,
    find_koharu_binary,
    map_target_lang_to_bcp47,
    patch_koharu_config_toml,
)
from cli_anything.manga_translator.engines.koharu.openai_bridge import (
    DEFAULT_KOHARU_BRIDGE_PORT,
    KoharuOpenAiBridge,
)

__all__ = [
    "DEFAULT_KOHARU_BRIDGE_PORT",
    "DEFAULT_KOHARU_MCP_URL",
    "KoharuConfigOverlay",
    "KoharuEngine",
    "KoharuOpenAiBridge",
    "KoharuSession",
    "ensure_koharu_ready",
    "find_koharu_binary",
    "map_target_lang_to_bcp47",
    "patch_koharu_config_toml",
]
