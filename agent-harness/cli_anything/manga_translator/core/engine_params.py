"""Compatibility re-export facade for ``infra.config_store`` (engine parameters)."""

from __future__ import annotations

import sys

from cli_anything.manga_translator.infra import config_store as _impl
from cli_anything.manga_translator.infra.config_store import (
    ENGINE_FLAG_MAP,
    ROOT_SCALAR_FIELDS,
    SECTIONS,
    add_engine_param_options,
    build_engine_overrides,
    deep_merge_dict,
    extract_engine_overrides,
    find_repo_root,
    list_engine_params,
    load_engine_config,
    parse_set_override,
    reset_engine_config,
    save_engine_config,
    set_engine_param,
    validate_engine_overrides,
)

__all__ = [
    "ENGINE_FLAG_MAP",
    "ROOT_SCALAR_FIELDS",
    "SECTIONS",
    "add_engine_param_options",
    "build_engine_overrides",
    "deep_merge_dict",
    "extract_engine_overrides",
    "find_repo_root",
    "list_engine_params",
    "load_engine_config",
    "parse_set_override",
    "reset_engine_config",
    "save_engine_config",
    "set_engine_param",
    "validate_engine_overrides",
]

sys.modules[__name__] = _impl
