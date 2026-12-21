"""Koharu 0.127.x MCP engine backend and local OpenAI-compatible translation bridge."""

from __future__ import annotations

from cli_anything.manga_translator.engines.koharu.agent_daemon import (
    KoharuAgentBridgeController,
    agent_reply_to_koharu_json,
    http_agent_request,
    is_pid_alive,
    koharu_json_to_compact_tsv,
    parse_koharu_source_json,
    pick_available_loopback_port,
    spawn_koharu_agent_daemon,
    terminate_pid,
    wait_pid_exit,
)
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
    "KoharuAgentBridgeController",
    "KoharuConfigOverlay",
    "KoharuEngine",
    "KoharuOpenAiBridge",
    "KoharuSession",
    "agent_reply_to_koharu_json",
    "ensure_koharu_ready",
    "find_koharu_binary",
    "http_agent_request",
    "is_pid_alive",
    "koharu_json_to_compact_tsv",
    "map_target_lang_to_bcp47",
    "parse_koharu_source_json",
    "patch_koharu_config_toml",
    "pick_available_loopback_port",
    "spawn_koharu_agent_daemon",
    "terminate_pid",
    "wait_pid_exit",
]
