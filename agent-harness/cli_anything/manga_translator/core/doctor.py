"""Backward-compatible facade for environment diagnostics (``manga-translator-cli doctor``).

All diagnostic logic now lives in ``cli_anything.manga_translator.diagnostics.doctor``.
Rebinding ``sys.modules[__name__]`` preserves all test monkeypatches targeting
``cli_anything.manga_translator.core.doctor.*``.
"""

from __future__ import annotations

import sys

from cli_anything.manga_translator.diagnostics import doctor as _impl
from cli_anything.manga_translator.diagnostics.doctor import (
    _check_active_config_deps,
    _check_api,
    _check_cdp,
    _check_configs,
    _check_engine,
    _check_gemlatch,
    _check_models,
    _check_packages,
    _check_python,
    _check_repo_root,
    _check_torch_cuda,
    _make_check,
    _resolve_config_file_path,
    check_gemlatch_health,
    find_gemlatch_binary,
    find_repo_root,
    format_doctor_report,
    get_cli_config_paths,
    inspect_api_config,
    load_cli_config,
    run_doctor,
)

__all__ = [
    "_check_active_config_deps",
    "_check_api",
    "_check_cdp",
    "_check_configs",
    "_check_engine",
    "_check_gemlatch",
    "_check_models",
    "_check_packages",
    "_check_python",
    "_check_repo_root",
    "_check_torch_cuda",
    "_make_check",
    "_resolve_config_file_path",
    "check_gemlatch_health",
    "find_gemlatch_binary",
    "find_repo_root",
    "format_doctor_report",
    "get_cli_config_paths",
    "inspect_api_config",
    "load_cli_config",
    "run_doctor",
]

sys.modules[__name__] = _impl

