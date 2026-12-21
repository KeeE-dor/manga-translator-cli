"""Compatibility re-export facade for ``infra.run_logger``."""

from __future__ import annotations

import sys

from cli_anything.manga_translator.infra import run_logger as _impl
from cli_anything.manga_translator.infra.run_logger import (
    LOG_DETAIL_LEVELS,
    append_run_log,
    build_config_snapshot,
    build_translation_pairs,
    clean_run_logs,
    clear_log_settings_cache,
    create_run_log_path,
    find_repo_root,
    format_missing_ids,
    get_log_settings,
    get_readable_log_path,
    list_run_logs,
    load_cli_config,
    resolve_log_dir,
    sanitize_log_data,
)

__all__ = [
    "LOG_DETAIL_LEVELS",
    "append_run_log",
    "build_config_snapshot",
    "build_translation_pairs",
    "clean_run_logs",
    "clear_log_settings_cache",
    "create_run_log_path",
    "find_repo_root",
    "format_missing_ids",
    "get_log_settings",
    "get_readable_log_path",
    "list_run_logs",
    "load_cli_config",
    "resolve_log_dir",
    "sanitize_log_data",
]

sys.modules[__name__] = _impl
