"""Compatibility facade for ``engines.mtu.worker_client`` and ``infra.paths``."""

from __future__ import annotations

from cli_anything.manga_translator.engines.mtu.worker_client import (
    WORKER_RUNTIME_PATH,
    PersistentBackendWorker,
    _RUNNER_SCRIPT,
    _VALID_STAGES,
    _WORKER_JSON_PREFIX,
    _conda_env_python,
    _current_env_has_backend,
    _probe_conda_manga_env,
    find_backend_python,
    find_gemlatch_binary,
    run_backend_stage,
)
from cli_anything.manga_translator.infra.paths import (
    _is_repo_root,
    _walk_up_for_repo_root,
    deep_merge_dict,
    find_repo_root,
)

__all__ = [
    "PersistentBackendWorker",
    "WORKER_RUNTIME_PATH",
    "_RUNNER_SCRIPT",
    "_VALID_STAGES",
    "_WORKER_JSON_PREFIX",
    "_conda_env_python",
    "_current_env_has_backend",
    "_is_repo_root",
    "_probe_conda_manga_env",
    "_walk_up_for_repo_root",
    "deep_merge_dict",
    "find_backend_python",
    "find_gemlatch_binary",
    "find_repo_root",
    "run_backend_stage",
]








