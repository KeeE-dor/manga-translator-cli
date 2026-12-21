"""Backward-compatible Click CLI facade for manga-translator-cli.

All CLI groups and commands now live under ``cli_anything.manga_translator.cli``.
This module re-exports the public CLI API and forwards attribute monkeypatches
into the underlying ``cli.*`` submodules so existing callers and tests remain
100% compatible.
"""

from __future__ import annotations

import sys
import types
from typing import Any

from cli_anything.manga_translator.cli import (
    app as _app,
    cmd_config as _cmd_config,
    cmd_pipeline as _cmd_pipeline,
    cmd_project as _cmd_project,
    cmd_translate as _cmd_translate,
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
    config_cli_reset,
    config_cli_set,
    config_cli_show,
    config_engine_reset,
    config_engine_set,
    config_engine_show,
    config_list_params,
    config_set,
    config_show,
    config_ui,
    config_unset,
    doctor_cmd,
    format_doctor_report,
    get_cli_config_paths,
    load_cli_config,
    load_engine_config,
    logs_clean,
    logs_group,
    logs_list,
    run_doctor,
    save_cli_config,
)
from cli_anything.manga_translator.cli.cmd_pipeline import (
    pipeline,
    pipeline_run,
    run_pipeline,
)
from cli_anything.manga_translator.cli.cmd_project import (
    apply_translations,
    audit_project_translations,
    export_manifest,
    extract,
    extract_run,
    glossary,
    glossary_delete,
    glossary_list,
    glossary_show,
    project,
    project_info_cmd,
    project_new,
    project_open,
    project_profiles,
    project_save,
    project_status,
    region,
    region_delete,
    region_list,
    region_set,
    render,
    render_inpaint,
    render_pages,
    render_presets,
    render_run,
    run_extract,
    run_inpaint,
    session,
    session_history,
    session_redo,
    session_status,
    session_undo,
    style,
    style_apply_preset,
    style_list_presets,
    text,
    text_apply,
    text_export,
    text_qa,
)
from cli_anything.manga_translator.cli.cmd_translate import (
    check_gemlatch_health,
    inspect_api_config,
    translate,
    translate_agent_abort_cmd,
    translate_agent_next_cmd,
    translate_agent_status_cmd,
    translate_agent_submit_cmd,
    translate_api_cmd,
    translate_check_api,
    translate_check_cdp,
    translate_check_gemlatch,
    translate_gemlatch_cmd,
    translate_via_api,
    translate_via_gemlatch,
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
    "apply_translations",
    "audit_project_translations",
    "check_gemlatch_health",
    "cli",
    "config",
    "config_cli_reset",
    "config_cli_set",
    "config_cli_show",
    "config_engine_reset",
    "config_engine_set",
    "config_engine_show",
    "config_list_params",
    "config_set",
    "config_show",
    "config_ui",
    "config_unset",
    "doctor_cmd",
    "export_manifest",
    "extract",
    "extract_run",
    "format_doctor_report",
    "get_cli_config_paths",
    "glossary",
    "glossary_delete",
    "glossary_list",
    "glossary_show",
    "inspect_api_config",
    "load_cli_config",
    "load_engine_config",
    "logs_clean",
    "logs_group",
    "logs_list",
    "main",
    "pipeline",
    "pipeline_run",
    "project",
    "project_info_cmd",
    "project_new",
    "project_open",
    "project_profiles",
    "project_save",
    "project_status",
    "region",
    "region_delete",
    "region_list",
    "region_set",
    "render",
    "render_inpaint",
    "render_pages",
    "render_presets",
    "render_run",
    "repl",
    "run_doctor",
    "run_extract",
    "run_inpaint",
    "run_pipeline",
    "save_cli_config",
    "session",
    "session_history",
    "session_redo",
    "session_status",
    "session_undo",
    "style",
    "style_apply_preset",
    "style_list_presets",
    "text",
    "text_apply",
    "text_export",
    "text_qa",
    "translate",
    "translate_agent_abort_cmd",
    "translate_agent_next_cmd",
    "translate_agent_status_cmd",
    "translate_agent_submit_cmd",
    "translate_api_cmd",
    "translate_check_api",
    "translate_check_cdp",
    "translate_check_gemlatch",
    "translate_gemlatch_cmd",
    "translate_via_api",
    "translate_via_gemlatch",
]

_SYNC_TARGETS = (_app, _cmd_pipeline, _cmd_translate, _cmd_project, _cmd_config)


class _CliFacadeModule(types.ModuleType):
    """Module proxy that forwards monkeypatches on ``manga_translator_cli`` into ``cli.*``."""

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        for mod in _SYNC_TARGETS:
            if hasattr(mod, name):
                setattr(mod, name, value)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        for mod in _SYNC_TARGETS:
            if hasattr(mod, name):
                delattr(mod, name)


_this = sys.modules[__name__]
if not isinstance(_this, _CliFacadeModule):
    _proxy = _CliFacadeModule(__name__, __doc__)
    _proxy.__dict__.update(_this.__dict__)
    sys.modules[__name__] = _proxy


if __name__ == "__main__":
    main()
