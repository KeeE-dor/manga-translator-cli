"""Engine- and translator-agnostic pipeline orchestration package."""

from __future__ import annotations

from cli_anything.manga_translator.pipeline.batch_executor import (
    DEFAULT_IDLE_FLUSH_SEC,
    _make_cdp_invoke_adapter,
    build_batch_payload,
    expected_render_output_path,
    extract_reply_meta_with_warnings,
    page_has_json_and_regions,
    page_needs_translation,
    resolve_engine_backend,
    resolve_idle_flush_sec,
    select_image_paths,
    sync_stage_items_into_project,
)
from cli_anything.manga_translator.pipeline.concurrent_runner import run_concurrent_pipeline
from cli_anything.manga_translator.pipeline.orchestrator import (
    render,
    run_extract,
    run_inpaint,
    run_pipeline,
)
from cli_anything.manga_translator.pipeline.qa_audit import audit_project_translations

__all__ = [
    "DEFAULT_IDLE_FLUSH_SEC",
    "_make_cdp_invoke_adapter",
    "audit_project_translations",
    "build_batch_payload",
    "expected_render_output_path",
    "extract_reply_meta_with_warnings",
    "page_has_json_and_regions",
    "page_needs_translation",
    "render",
    "resolve_engine_backend",
    "resolve_idle_flush_sec",
    "run_concurrent_pipeline",
    "run_extract",
    "run_inpaint",
    "run_pipeline",
    "select_image_paths",
    "sync_stage_items_into_project",
]
