"""Backward-compatible facade for pipeline orchestration and export presets.

All pipeline logic lives under ``cli_anything.manga_translator.pipeline``.
This module re-exports the public API and propagates attribute patches (such as
``unittest.mock.patch.object(export_mod, ...)``) to the underlying pipeline
submodules so existing callers and tests remain 100% compatible.
"""

from __future__ import annotations

import sys
import types
from typing import Any

from cli_anything.manga_translator.contracts.presets import EXPORT_PRESETS
from cli_anything.manga_translator.core.gemlatch_translator import (
    GemlatchError,
    check_gemlatch_health,
    translate_via_gemlatch,
)
from cli_anything.manga_translator.core.manifest import apply_translations
from cli_anything.manga_translator.pipeline import (
    batch_executor as _batch_executor,
    concurrent_runner as _concurrent_runner,
    orchestrator as _orchestrator,
    qa_audit as _qa_audit,
    transport as _transport,
)
from cli_anything.manga_translator.pipeline.batch_executor import (
    DEFAULT_IDLE_FLUSH_SEC,
    _make_cdp_invoke_adapter,
    build_batch_payload,
    expected_render_output_path as _expected_render_output_path,
    extract_reply_meta_with_warnings,
    page_has_json_and_regions as _page_has_json_and_regions,
    page_needs_translation as _page_needs_translation,
    resolve_engine_backend,
    resolve_idle_flush_sec,
    select_image_paths as _select_image_paths,
    sync_stage_items_into_project as _sync_stage_items_into_project,
)
from cli_anything.manga_translator.pipeline.concurrent_runner import run_concurrent_pipeline
from cli_anything.manga_translator.pipeline.orchestrator import (
    render,
    run_extract,
    run_inpaint,
    run_pipeline,
)
from cli_anything.manga_translator.pipeline.qa_audit import audit_project_translations
from cli_anything.manga_translator.utils.manga_backend import (
    PersistentBackendWorker,
    find_gemlatch_binary,
    find_repo_root,
    run_backend_stage,
)

__all__ = [
    "DEFAULT_IDLE_FLUSH_SEC",
    "EXPORT_PRESETS",
    "GemlatchError",
    "PersistentBackendWorker",
    "_expected_render_output_path",
    "_make_cdp_invoke_adapter",
    "_page_has_json_and_regions",
    "_page_needs_translation",
    "_select_image_paths",
    "_sync_stage_items_into_project",
    "apply_translations",
    "audit_project_translations",
    "build_batch_payload",
    "check_gemlatch_health",
    "extract_reply_meta_with_warnings",
    "find_gemlatch_binary",
    "find_repo_root",
    "render",
    "resolve_engine_backend",
    "resolve_idle_flush_sec",
    "run_backend_stage",
    "run_concurrent_pipeline",
    "run_extract",
    "run_inpaint",
    "run_pipeline",
    "translate_via_gemlatch",
]

_SYNC_TARGETS = (_orchestrator, _concurrent_runner, _batch_executor, _qa_audit, _transport)
_ALIAS_MAP = {
    "_select_image_paths": "select_image_paths",
    "_sync_stage_items_into_project": "sync_stage_items_into_project",
    "_page_has_json_and_regions": "page_has_json_and_regions",
    "_page_needs_translation": "page_needs_translation",
    "_expected_render_output_path": "expected_render_output_path",
}


class _ExportFacadeModule(types.ModuleType):
    """Module proxy that forwards monkeypatches on ``core.export`` into ``pipeline.*``."""

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        target_name = _ALIAS_MAP.get(name, name)
        for mod in _SYNC_TARGETS:
            if hasattr(mod, target_name):
                setattr(mod, target_name, value)
            elif target_name != name and hasattr(mod, name):
                setattr(mod, name, value)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        target_name = _ALIAS_MAP.get(name, name)
        for mod in _SYNC_TARGETS:
            if hasattr(mod, target_name):
                delattr(mod, target_name)


_this = sys.modules[__name__]
if not isinstance(_this, _ExportFacadeModule):
    _proxy = _ExportFacadeModule(__name__, __doc__)
    _proxy.__dict__.update(_this.__dict__)
    sys.modules[__name__] = _proxy

