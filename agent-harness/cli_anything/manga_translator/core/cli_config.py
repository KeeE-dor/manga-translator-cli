"""Compatibility re-export facade for ``infra.config_store`` (CLI preferences)."""

from __future__ import annotations

import sys

from cli_anything.manga_translator.infra import config_store as _impl
from cli_anything.manga_translator.infra.config_store import (
    CLI_CONFIG_EXAMPLE_FILENAME,
    CLI_CONFIG_FILENAME,
    DEFAULT_CLI_CONFIG,
    DEPRECATED_AGENT_CLI_KEYS,
    GEMLATCH_ONLY_OPTIONS,
    LEGACY_CLI_CONFIG_EXAMPLE_FILENAME,
    LEGACY_CLI_CONFIG_FILENAME,
    _read_json_dict,
    find_repo_root,
    get_cli_config_paths,
    load_cli_config,
    register_config_save_hook,
    save_cli_config,
    validate_cli_mode_exclusivity,
)

__all__ = [
    "CLI_CONFIG_EXAMPLE_FILENAME",
    "CLI_CONFIG_FILENAME",
    "DEFAULT_CLI_CONFIG",
    "DEPRECATED_AGENT_CLI_KEYS",
    "GEMLATCH_ONLY_OPTIONS",
    "LEGACY_CLI_CONFIG_EXAMPLE_FILENAME",
    "LEGACY_CLI_CONFIG_FILENAME",
    "_read_json_dict",
    "find_repo_root",
    "get_cli_config_paths",
    "load_cli_config",
    "register_config_save_hook",
    "save_cli_config",
    "validate_cli_mode_exclusivity",
]

sys.modules[__name__] = _impl
