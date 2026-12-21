"""Modular Click CLI package for manga-translator-cli.

Importing this package registers all command groups onto :data:`cli`.
"""

from __future__ import annotations

from cli_anything.manga_translator.cli import (
    app,
    cmd_config,
    cmd_pipeline,
    cmd_project,
    cmd_roundtrip,
    cmd_translate,
)
from cli_anything.manga_translator.cli.app import (
    _PASS_STATE,
    _CliState,
    _auto_save_callback,
    _emit,
    _ensure_utf8_stdio,
    _handle_errors,
    _parse_cli_value,
    _require_or_auto_project,
    _require_project,
    _resolve_auto_project_path,
    _resolve_page_json_path,
    _set_nested_key,
    _unset_nested_key,
    cli,
    main,
    repl,
)
from cli_anything.manga_translator.cli.cmd_config import (
    config,
    doctor_cmd,
    logs_group,
)
from cli_anything.manga_translator.cli.cmd_pipeline import (
    pipeline,
    pipeline_run,
)
from cli_anything.manga_translator.cli.cmd_project import (
    extract,
    glossary,
    project,
    region,
    render,
    session,
    style,
    text,
)
from cli_anything.manga_translator.cli.cmd_roundtrip import roundtrip
from cli_anything.manga_translator.cli.cmd_translate import (
    translate,
)

__all__ = [
    "_CliState",
    "_PASS_STATE",
    "_auto_save_callback",
    "_emit",
    "_ensure_utf8_stdio",
    "_handle_errors",
    "_parse_cli_value",
    "_require_or_auto_project",
    "_require_project",
    "_resolve_auto_project_path",
    "_resolve_page_json_path",
    "_set_nested_key",
    "_unset_nested_key",
    "app",
    "cli",
    "cmd_config",
    "cmd_pipeline",
    "cmd_project",
    "cmd_roundtrip",
    "cmd_translate",
    "config",
    "doctor_cmd",
    "extract",
    "glossary",
    "logs_group",
    "main",
    "pipeline",
    "pipeline_run",
    "project",
    "region",
    "render",
    "repl",
    "roundtrip",
    "session",
    "style",
    "text",
    "translate",
]
