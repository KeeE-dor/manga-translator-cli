"""Page-level concurrent Extract <-> Translate <-> Render pipeline runner."""

from __future__ import annotations

import queue
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.contracts.presets import EXPORT_PRESETS
from cli_anything.manga_translator.contracts.protocols import EngineBackend
from cli_anything.manga_translator.core.manifest import (
    apply_translations,
    build_prev_context_turns,
    export_manifest,
    format_prev_context_block,
    load_context_size_default,
    order_regions_for_reading,
    parse_patch_text,
)
from cli_anything.manga_translator.core.project import (
    parse_pages_spec,
    refresh_project_pages,
)
from cli_anything.manga_translator.infra.glossary import (
    SessionGlossary,
    load_extract_glossary_default,
    parse_new_terms_block,
)
from cli_anything.manga_translator.infra.paths import deep_merge_dict, find_repo_root
from cli_anything.manga_translator.infra.run_logger import (
    build_config_snapshot,
    build_translation_pairs,
    format_missing_ids,
    get_readable_log_path,
)
from cli_anything.manga_translator.pipeline.batch_executor import (
    build_batch_payload,
    expected_render_output_path,
    extract_reply_meta_with_warnings,
    page_has_json_and_regions,
    page_needs_translation,
    resolve_engine_backend,
    resolve_idle_flush_sec,
    validate_render_paths,
)
from cli_anything.manga_translator.pipeline.qa_audit import audit_project_translations
from cli_anything.manga_translator.translators.gemlatch import (
    _HARD_FATAL_EXIT_CODES,
    GemlatchError,
    _build_subset_batch,
    _build_task_prompt,
    _delete_cdp_gemini_chat,
    _is_moderation_refusal,
    _is_transient_tool_error,
    _load_semantic_linebreak_config,
    _merge_patch,
    _prepare_batch_attachments,
    append_gemlatch_log,
    create_gemlatch_log_path,
    extract_translation_block,
    find_missing_entries,
    load_prompt_instructions,
    resolve_default_prompt_file,
)
from cli_anything.manga_translator.translators.registry import (
    get_translator_capabilities,
    supports_concurrent,
)

from .batching import TranslationBatch, pull_batch, retry_attempts
from .transport import connect


class _EngineSessionWorkerAdapter:
    """Adapt an ``EngineBackend.open_session()`` to the worker ``run_stage`` interface."""

    def __init__(
        self,
        engine_backend: EngineBackend,
        *,
        config_overrides: Optional[dict[str, Any]] = None,
        timeout_sec: int = 3600,
    ) -> None:
        self._engine_backend = engine_backend
        self._config_overrides = dict(config_overrides or {})
        self._timeout_sec = int(timeout_sec)
        self._session: Any = None

    def __enter__(self) -> "_EngineSessionWorkerAdapter":
        self._session = self._engine_backend.open_session(
            config_overrides=self._config_overrides,
            timeout_sec=self._timeout_sec,
        )
        self._session.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if self._session is not None:
            try:
                return bool(self._session.__exit__(exc_type, exc, tb))
            finally:
                self._session = None
        return False

    @property
    def _log_file(self) -> Any:
        if self._session is None:
            return None
        direct = getattr(self._session, "_log_file", None)
        if direct:
            return direct
        inner = getattr(self._session, "_worker", None)
        return getattr(inner, "_log_file", None) if inner is not None else None

    def run_stage(
        self,
        stage: str,
        image_paths: list[str],
        *,
        config_overrides: Optional[dict[str, Any]] = None,
        output_dir: Optional[str] = None,
        save_to_chinese_dir: bool = True,
        overwrite: bool = True,
        output_format: Optional[str] = None,
        timeout_sec: int = 3600,
    ) -> dict[str, Any]:
        _ = timeout_sec
        if self._session is None:
            raise RuntimeError("Engine session is not active.")
        img_path = image_paths[0] if image_paths else ""
        if stage == "extract":
            return self._session.extract_page(
                img_path,
                overwrite=overwrite,
                config_overrides=config_overrides,
            )
        if stage == "inpaint":
            return self._session.inpaint_page(
                img_path,
                overwrite=overwrite,
                config_overrides=config_overrides,
            )
        if stage == "render":
            return self._session.render_page(
                img_path,
                output_dir=output_dir,
                save_to_chinese_dir=save_to_chinese_dir,
                output_format=output_format,
                overwrite=overwrite,
                config_overrides=config_overrides,
            )
        raise ValueError(f"Unsupported worker stage '{stage}'.")


def run_concurrent_pipeline(
    project: dict[str, Any],
    *,
    target_lang: str = "CHS",
    prompt_file: Optional[str] = None,
    batch_regions: int = 150,
    preset: str = "chinese_png",
    output_dir: Optional[str] = None,
    inpaint: bool = True,
    no_render: bool = False,
    pages_spec: Optional[str] = None,
    cdp_port: int = 9333,
    cdp_site: str = "auto",
    cdp_url: Optional[str] = None,
    port: int = 3006,
    mention: str = "Gemlatch",
    web_model: Optional[str] = None,
    ui_mode: Optional[str] = None,
    gemlatch_bin: Optional[str] = None,
    max_retries: int = 3,
    timeout_sec: int = 3600,
    gemlatch_timeout_sec: int = 600,
    overwrite: bool = True,
    prompt_refresh_every: int = 30,
    skip_on_refusal: bool = True,
    semantic_linebreak: Optional[bool] = None,
    multimodal: bool = False,
    multimodal_max_size: int = 1280,
    delete_old_chat: bool = True,
    batch_pages: int = 5,
    glossary_file: Optional[str] = None,
    extract_glossary: Optional[bool] = None,
    save_glossary: bool = False,
    save_glossary_name: Optional[str] = None,
    via: str = "gemlatch",
    api_provider: Optional[str] = None,
    api_model: Optional[str] = None,
    api_base: Optional[str] = None,
    api_call_fn: Any = None,
    worker_factory: Any = None,
    invoke_gemlatch_fn: Any = None,
    context_size: Optional[int] = None,
    config_overrides: Optional[dict[str, Any]] = None,
    engine: str = "mtu",
    idle_flush_sec: Optional[float] = None,
) -> dict[str, Any]:
    """Run page-level concurrent Extract <-> Translate <-> Render pipeline."""
    return _Pipeline(
        project=project,
        target_lang=target_lang,
        prompt_file=prompt_file,
        batch_regions=batch_regions,
        preset=preset,
        output_dir=output_dir,
        inpaint=inpaint,
        no_render=no_render,
        pages_spec=pages_spec,
        cdp_port=cdp_port,
        cdp_site=cdp_site,
        cdp_url=cdp_url,
        port=port,
        mention=mention,
        web_model=web_model,
        ui_mode=ui_mode,
        gemlatch_bin=gemlatch_bin,
        max_retries=max_retries,
        timeout_sec=timeout_sec,
        gemlatch_timeout_sec=gemlatch_timeout_sec,
        overwrite=overwrite,
        prompt_refresh_every=prompt_refresh_every,
        skip_on_refusal=skip_on_refusal,
        semantic_linebreak=semantic_linebreak,
        multimodal=multimodal,
        multimodal_max_size=multimodal_max_size,
        delete_old_chat=delete_old_chat,
        batch_pages=batch_pages,
        glossary_file=glossary_file,
        extract_glossary=extract_glossary,
        save_glossary=save_glossary,
        save_glossary_name=save_glossary_name,
        via=via,
        api_provider=api_provider,
        api_model=api_model,
        api_base=api_base,
        api_call_fn=api_call_fn,
        worker_factory=worker_factory,
        invoke_gemlatch_fn=invoke_gemlatch_fn,
        context_size=context_size,
        config_overrides=config_overrides,
        engine=engine,
        idle_flush_sec=idle_flush_sec,
    ).run()


@dataclass(kw_only=True)
class _Pipeline:
    """One invocation. Only the translation thread owns the current batch."""

    project: dict[str, Any]
    target_lang: str = "CHS"
    prompt_file: Optional[str] = None
    batch_regions: int = 150
    preset: str = "chinese_png"
    output_dir: Optional[str] = None
    inpaint: bool = True
    no_render: bool = False
    pages_spec: Optional[str] = None
    cdp_port: int = 9333
    cdp_site: str = "auto"
    cdp_url: Optional[str] = None
    port: int = 3006
    mention: str = "Gemlatch"
    web_model: Optional[str] = None
    ui_mode: Optional[str] = None
    gemlatch_bin: Optional[str] = None
    max_retries: int = 3
    timeout_sec: int = 3600
    gemlatch_timeout_sec: int = 600
    overwrite: bool = True
    prompt_refresh_every: int = 30
    skip_on_refusal: bool = True
    semantic_linebreak: Optional[bool] = None
    multimodal: bool = False
    multimodal_max_size: int = 1280
    delete_old_chat: bool = True
    batch_pages: int = 5
    glossary_file: Optional[str] = None
    extract_glossary: Optional[bool] = None
    save_glossary: bool = False
    save_glossary_name: Optional[str] = None
    via: str = "gemlatch"
    api_provider: Optional[str] = None
    api_model: Optional[str] = None
    api_base: Optional[str] = None
    api_call_fn: Any = None
    worker_factory: Any = None
    invoke_gemlatch_fn: Any = None
    context_size: Optional[int] = None
    config_overrides: Optional[dict[str, Any]] = None
    engine: str = "mtu"
    idle_flush_sec: Optional[float] = None

    def run(self) -> dict[str, Any]:
        self._connect()
        self._prepare()
        self._schedule()
        return self._summary()

    def _connect(self) -> None:
        self.norm_via = str(self.via or "gemlatch").strip().lower()
        if not supports_concurrent(self.norm_via):
            raise ValueError(f"Unsupported concurrent pipeline mode '{self.via}'. Expected gemlatch, cdp, or api.")
        self.engine_backend = resolve_engine_backend(self.engine)
        self.effective_idle_flush_sec = resolve_idle_flush_sec(self.norm_via, self.idle_flush_sec)
        self.capabilities = get_translator_capabilities(self.norm_via)
        self.transport = connect(self.norm_via, self)

    def _prepare(self) -> None:
        if self.preset not in EXPORT_PRESETS:
            raise ValueError(
                f"Unknown export preset '{self.preset}'. Available: {', '.join(sorted(EXPORT_PRESETS))}"
            )
        self.preset_cfg = EXPORT_PRESETS[self.preset]
        self.effective_chinese = self.preset_cfg["save_to_chinese_dir"]
        if self.output_dir:
            self.effective_chinese = False
        self.effective_format = self.preset_cfg["output_format"]

        refresh_project_pages(self.project)
        self.pages = self.project.get("pages") or []
        self.selected_indices = parse_pages_spec(self.pages_spec, len(self.pages))
        if self.output_dir and not self.no_render:
            validate_render_paths(
                [self.pages[i]["image_path"] for i in self.selected_indices],
                self.output_dir,
                self.effective_format,
            )
        self.total_pages = len(self.selected_indices)
        self.merged_cfg = deep_merge_dict(self.project.get("config_overrides") or {}, self.config_overrides or {})

        if self.worker_factory is not None:
            self.worker_cls = self.worker_factory
        else:

            def worker_cls() -> _EngineSessionWorkerAdapter:
                return _EngineSessionWorkerAdapter(
                    self.engine_backend,
                    config_overrides=self.merged_cfg,
                    timeout_sec=self.timeout_sec,
                )

            self.worker_cls = worker_cls
        self.repo_root: Optional[Path] = None
        try:
            self.repo_root = find_repo_root()
        except Exception:
            self.repo_root = None
        self.prompt_instructions = load_prompt_instructions(self.prompt_file, repo_root=self.repo_root)
        resolved_prompt = resolve_default_prompt_file(self.prompt_file, repo_root=self.repo_root)
        cfg_lb_enabled, cfg_lb_prompt = _load_semantic_linebreak_config(self.repo_root)
        self.use_semantic_lb = cfg_lb_enabled if self.semantic_linebreak is None else bool(self.semantic_linebreak)
        self.lb_instructions = cfg_lb_prompt if self.use_semantic_lb else ""
        self.extra_glossary = (
            self.project.get("glossary") if isinstance(self.project.get("glossary"), dict) else {}
        )
        self.use_extract_glossary = (
            load_extract_glossary_default(self.repo_root)
            if self.extract_glossary is None
            else bool(self.extract_glossary)
        )
        self.session_glossary = SessionGlossary()
        self.session_glossary.load_initial(
            self.glossary_file, repo_root=self.repo_root, extra_flat=self.extra_glossary
        )
        self.session_t0 = time.monotonic()
        self.extracted_terms_count = 0
        self.saved_glossary_path = ""
        self.log_path = create_gemlatch_log_path("cli_pipeline", repo_root=self.repo_root)
        self.readable_log_file = str(get_readable_log_path(self.log_path)) if self.log_path else ""
        self.worker_log_file = ""
        append_gemlatch_log(
            self.log_path,
            {
                "event": "session_start",
                "via": self.norm_via,
                "engine": self.engine_backend.name,
                "concurrent": True,
                "total_pages": self.total_pages,
                "target_lang": self.target_lang,
                "prompt_file": resolved_prompt,
                "prompt_chars": len(self.prompt_instructions),
                "semantic_linebreak": self.use_semantic_lb,
                "multimodal": bool(self.multimodal),
                "delete_old_chat": bool(self.delete_old_chat),
                "max_retries": int(self.max_retries),
                "prompt_refresh_every": int(self.prompt_refresh_every),
                "idle_flush_sec": self.effective_idle_flush_sec,
                "preset": self.preset,
                "config_snapshot": build_config_snapshot(
                    repo_root=self.repo_root, engine_config=self.merged_cfg or None
                ),
            },
        )

        self.project_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.fatal_error: list[BaseException] = []
        self.stage_elapsed_ms: dict[str, float] = {
            "extract": 0.0,
            "translate": 0.0,
            "inpaint": 0.0,
            "render": 0.0,
            "qa": 0.0,
        }

        self.effective_ctx_size = (
            load_context_size_default(self.repo_root)
            if self.context_size is None
            else max(0, int(self.context_size))
        )
        self.cache_hits = 0
        self.cache_stats_available = False
        self.extracted_pages = 0
        self.translated_pages = 0
        self.rendered_pages = 0
        self.rendered_paths: list[str] = []
        self.skipped_pages: list[dict[str, Any]] = []
        self.failed_pages: list[dict[str, Any]] = []

        self.to_extract: list[int] = []
        self.translate_queue: queue.Queue[Optional[int]] = queue.Queue()
        self.render_queue: queue.Queue[Optional[int]] = queue.Queue()
        self.skip_inpaint_pages: set[int] = set()
        initial_page_states: dict[str, str] = {}

        for pidx in self.selected_indices:
            page = self.pages[pidx]
            has_json, regions = page_has_json_and_regions(page)
            if not has_json:
                self.to_extract.append(pidx)
                initial_page_states[str(pidx)] = "extract"
            elif page_needs_translation(regions):
                if not regions:
                    self.skip_inpaint_pages.add(pidx)
                self.translate_queue.put(pidx)
                initial_page_states[str(pidx)] = "translate_only"
            else:
                if not regions:
                    self.skip_inpaint_pages.add(pidx)
                out_path = expected_render_output_path(
                    str(page.get("image_path") or ""),
                    self.preset_cfg,
                    self.output_dir,
                    self.effective_chinese,
                    self.effective_format,
                )
                if (not self.no_render and (self.overwrite or not out_path.is_file())) or (
                    self.inpaint and regions and not page.get("inpainted_path")
                ):
                    self.render_queue.put(pidx)
                    initial_page_states[str(pidx)] = "render_only"
                else:
                    initial_page_states[str(pidx)] = "skip"

        append_gemlatch_log(
            self.log_path,
            {
                "event": "initial_scan",
                "total_pages": self.total_pages,
                "to_extract": list(self.to_extract),
                "page_states": initial_page_states,
            },
        )

    def _add_stage_ms(self, stage_name: str, ms: float) -> None:
        with self.project_lock:
            self.stage_elapsed_ms[stage_name] = self.stage_elapsed_ms.get(stage_name, 0.0) + float(ms)

    def _extract_reply_meta(self, rep: Any) -> dict[str, Any]:
        return extract_reply_meta_with_warnings(rep, log_path=self.log_path, context=f"pipeline:{self.norm_via}")

    def _apply_page_patch(self, pidx: int, page_patch_map: dict[int, Any]) -> None:
        merged_p: dict[str, Any] = {"dedup": {}, "pages": {pidx: page_patch_map}}
        with self.project_lock:
            if page_patch_map:
                apply_translations(self.project, merged_p, keep_original_txt=False, postprocess=True)

    def _request_options(self) -> dict[str, Any]:
        """A fresh set of options for each attempt, starting a new chat by default."""
        return {
            "port": self.port,
            "cdp_port": self.cdp_port,
            "timeout_sec": self.gemlatch_timeout_sec,
            "continue_chat": False,
            "mention": self.mention,
            "web_model": self.web_model,
            "ui_mode": self.ui_mode,
            "attach_files": None,
        }

    def _translate_single_page_fallback(
        self,
        fpidx: int,
        orig_rows: list[tuple[int, str]],
        orig_line_counts: dict[int, int],
        existing_page_patch: dict[int, Any],
    ) -> tuple[bool, dict[int, Any], bool]:
        """Retry one page individually with fresh chat + guidelines up to max_retries times."""
        page_patch_map: dict[int, Any] = dict(existing_page_patch)
        page_batch = build_batch_payload(
            {fpidx: orig_rows},
            page_line_counts={fpidx: orig_line_counts},
            use_semantic_lb=self.use_semantic_lb,
        )
        last_refusal = False
        for attempt in retry_attempts(self.max_retries, fallback=True):
            if self.stop_event.is_set():
                return False, page_patch_map, last_refusal
            missing_info = find_missing_entries(page_batch, {"dedup": {}, "pages": {fpidx: page_patch_map}})
            if missing_info["missing_count"] == 0:
                return True, page_patch_map, last_refusal
            f_sub = _build_subset_batch(page_batch, missing_info) if attempt > 1 else page_batch
            retry_glossary = self.session_glossary.match_for_texts([t for _rid, t in orig_rows])
            retry_kwargs = self._request_options()
            ctx_pages_fb: list[Any] = []
            ctx_block_fb = ""
            if self.transport.build_api_prompts is not None:
                if self.effective_ctx_size > 0:
                    with self.project_lock:
                        ctx_turns = build_prev_context_turns(
                            self.project, fpidx, context_size=self.effective_ctx_size
                        )
                else:
                    ctx_turns = []
                ctx_pages_fb = [t.get("page") for t in ctx_turns if isinstance(t, dict)]
                sys_p, usr_p = self.transport.build_api_prompts(
                    f_sub,
                    target_lang=self.target_lang,
                    prompt_instructions=self.prompt_instructions,
                    glossary=retry_glossary,
                    batch_index=fpidx + 1,
                    total_batches=self.total_pages,
                    is_retry=True,
                    line_break_instructions=self.lb_instructions,
                    multimodal=False,
                    extract_glossary=self.use_extract_glossary,
                )
                retry_task = usr_p
                retry_kwargs["_api_system_prompt"] = sys_p
                retry_kwargs["_api_user_prompt"] = usr_p
                retry_kwargs["_api_context_turns"] = ctx_turns or None
            else:
                retry_task = _build_task_prompt(
                    f_sub,
                    target_lang=self.target_lang,
                    prompt_instructions=self.prompt_instructions,
                    glossary=retry_glossary,
                    batch_index=fpidx + 1,
                    total_batches=self.total_pages,
                    is_retry=True,
                    include_guidelines=True,
                    line_break_instructions=self.lb_instructions,
                    multimodal=False,
                    extract_glossary=self.use_extract_glossary,
                )
                if fpidx > 0 and self.effective_ctx_size > 0:
                    with self.project_lock:
                        ctx_turns = build_prev_context_turns(
                            self.project, fpidx, context_size=self.effective_ctx_size
                        )
                    ctx_pages_fb = [t.get("page") for t in ctx_turns if isinstance(t, dict)]
                    ctx_block_fb = format_prev_context_block(ctx_turns)
                    if ctx_block_fb:
                        retry_task = f"{ctx_block_fb}\n\n{retry_task}"
            self.send_count += 1
            old_url = self.active_chat_url
            if self.transport.can_delete_chat and self.delete_old_chat and old_url:
                retry_kwargs["delete_old_chat_url"] = old_url
            req_log_fb: dict[str, Any] = {
                "event": "page_translate_request",
                "stage": "single_page_fallback",
                "page": fpidx,
                "attempt": attempt,
                "region_count": f_sub.get("region_count", 0),
                "continue_chat": False,
                "include_guidelines": True,
                "prompt_chars": len(retry_task),
                "prompt": retry_task,
                "context_pages": ctx_pages_fb,
                "previous_context": ctx_block_fb,
                "matched_glossary": retry_glossary,
                "delete_old_chat_url": retry_kwargs.get("delete_old_chat_url"),
            }
            if self.transport.build_api_prompts is not None:
                req_log_fb["system_prompt"] = retry_kwargs.get("_api_system_prompt")
            append_gemlatch_log(self.log_path, req_log_fb)
            fb_t0 = time.monotonic()
            try:
                retry_report = self.transport.send(retry_task, **retry_kwargs)
                if isinstance(retry_report, dict) and retry_report.get("chat_url"):
                    self.active_chat_url = str(retry_report["chat_url"])
            except GemlatchError as exc:
                fb_elapsed_ms = round((time.monotonic() - fb_t0) * 1000.0, 2)
                self._add_stage_ms("translate", fb_elapsed_ms)
                append_gemlatch_log(
                    self.log_path,
                    {
                        "event": "page_translate_error",
                        "stage": "single_page_fallback",
                        "page": fpidx,
                        "attempt": attempt,
                        "exit_code": exc.exit_code,
                        "error": exc.error,
                        "message": str(exc)[:500],
                        "elapsed_ms": fb_elapsed_ms,
                        "details": exc.details,
                        "delete_old_chat_ok": (
                            exc.details.get("delete_old_chat_ok") if isinstance(exc.details, dict) else None
                        ),
                        "traceback": traceback.format_exc(),
                    },
                )
                if isinstance(exc.details, dict):
                    rep = exc.details.get("report")
                    if isinstance(rep, dict) and rep.get("chat_url"):
                        self.active_chat_url = str(rep["chat_url"])
                if exc.exit_code in _HARD_FATAL_EXIT_CODES or not self.skip_on_refusal:
                    self.fatal_error.append(exc)
                    self.stop_event.set()
                    return False, page_patch_map, last_refusal
                last_refusal = (
                    last_refusal or _is_moderation_refusal(str(exc)) or _is_moderation_refusal(exc.details)
                )
                continue
            fb_elapsed_ms = round((time.monotonic() - fb_t0) * 1000.0, 2)
            self._add_stage_ms("translate", fb_elapsed_ms)
            fb_terms: list[dict[str, Any]] = []
            if self.use_extract_glossary:
                fb_terms = parse_new_terms_block(retry_report)
                self.extracted_terms_count += self.session_glossary.merge_terms(fb_terms)
            retry_block = extract_translation_block(retry_report)
            retry_refusal = (not retry_block) and _is_moderation_refusal(retry_report)
            self._record_cache_hits(retry_report)
            fb_raw_reply = str(retry_report.get("summary") or "") if isinstance(retry_report, dict) else ""
            if retry_refusal:
                last_refusal = True
                append_gemlatch_log(
                    self.log_path,
                    {
                        "event": "page_translate_response",
                        "stage": "single_page_fallback",
                        "page": fpidx,
                        "attempt": attempt,
                        "elapsed_ms": fb_elapsed_ms,
                        "has_block": False,
                        "missing_count": missing_info["missing_count"],
                        "missing_ids": format_missing_ids(missing_info),
                        "refusal": True,
                        "chat_url": retry_report.get("chat_url") if isinstance(retry_report, dict) else None,
                        "reply_excerpt": fb_raw_reply[:600],
                        "raw_reply": fb_raw_reply,
                        "extracted_tsv": "",
                        "translations": [],
                        "extracted_terms": fb_terms,
                        **self._extract_reply_meta(retry_report),
                    },
                )
                continue
            retry_patch = parse_patch_text(retry_block) if retry_block else {"dedup": {}, "pages": {}}
            page_patch_map.update((retry_patch.get("pages") or {}).get(fpidx) or {})
            missing_info = find_missing_entries(page_batch, {"dedup": {}, "pages": {fpidx: page_patch_map}})
            append_gemlatch_log(
                self.log_path,
                {
                    "event": "page_translate_response",
                    "stage": "single_page_fallback",
                    "page": fpidx,
                    "attempt": attempt,
                    "elapsed_ms": fb_elapsed_ms,
                    "has_block": bool(retry_block),
                    "missing_count": missing_info["missing_count"],
                    "missing_ids": format_missing_ids(missing_info),
                    "refusal": False,
                    "chat_url": retry_report.get("chat_url") if isinstance(retry_report, dict) else None,
                    "reply_excerpt": fb_raw_reply[:600],
                    "raw_reply": fb_raw_reply,
                    "extracted_tsv": retry_block or "",
                    "translations": build_translation_pairs(f_sub, retry_patch),
                    "extracted_terms": fb_terms,
                    **self._extract_reply_meta(retry_report),
                },
            )
            if missing_info["missing_count"] == 0:
                return True, page_patch_map, last_refusal

        missing_info = find_missing_entries(page_batch, {"dedup": {}, "pages": {fpidx: page_patch_map}})
        return missing_info["missing_count"] == 0, page_patch_map, last_refusal

    def _translation_worker(self) -> None:
        self.send_count = 0
        self.active_chat_url: Optional[str] = None
        pages_per_batch = max(1, int(self.batch_pages))
        try:
            while not self.stop_event.is_set():
                pulled, queue_exhausted = pull_batch(
                    self.translate_queue, self.stop_event, pages_per_batch, self.effective_idle_flush_sec
                )
                if not pulled or self.stop_event.is_set():
                    break

                batch = TranslationBatch()
                self._prepare_batch(batch, pulled)
                if batch.active_pages:
                    self._send_batch(batch)
                    if self.stop_event.is_set():
                        break
                    self._retry_batch(batch)
                    if self.stop_event.is_set():
                        break
                    self._commit_batch(batch)
                if queue_exhausted:
                    break
        except BaseException as exc:
            append_gemlatch_log(
                self.log_path,
                {
                    "event": "pipeline_fatal_error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            self.fatal_error.append(exc)
            self.stop_event.set()
        finally:
            if self.save_glossary and self.session_glossary.count() > 0:
                default_name = self.save_glossary_name or str(self.project.get("name") or "session_glossary")
                try:
                    saved_p = self.session_glossary.save_to(default_name, repo_root=self.repo_root)
                    self.saved_glossary_path = str(saved_p)
                except Exception as gl_exc:
                    self.saved_glossary_path = ""
                    append_gemlatch_log(
                        self.log_path,
                        {
                            "event": "save_glossary_error",
                            "name": default_name,
                            "error": str(gl_exc),
                            "traceback": traceback.format_exc(),
                        },
                    )
            self.session_glossary.clear()
            if self.delete_old_chat and self.active_chat_url and self.transport.clean_up_chat:
                del_t0 = time.monotonic()
                deleted_final = _delete_cdp_gemini_chat(self.cdp_port, self.active_chat_url)
                append_gemlatch_log(
                    self.log_path,
                    {
                        "event": "final_chat_cleanup",
                        "chat_url": self.active_chat_url,
                        "deleted": deleted_final,
                        "elapsed_ms": round((time.monotonic() - del_t0) * 1000.0, 2),
                    },
                )
            self.render_queue.put(None)

    def _prepare_batch(self, batch: TranslationBatch, pulled: list[int]) -> None:
        for pidx in pulled:
            with self.project_lock:
                page = self.pages[pidx]
                has_json, regions = page_has_json_and_regions(page)
                if not has_json:
                    self.failed_pages.append(
                        {"page": pidx, "stage": "translate", "reason": "missing_translations_json"}
                    )
                    continue
                if not regions:
                    self.skip_inpaint_pages.add(pidx)
                    self.render_queue.put(pidx)
                    continue
                manifest = export_manifest(
                    self.project,
                    pages_spec=str(pidx),
                    untranslated_only=True,
                    dedup=False,
                    skip_punct=True,
                )
            page_entries = (manifest.get("entries") or {}).get("pages") or {}
            raw_rows = page_entries.get(str(pidx)) or []
            if not raw_rows:
                self.translated_pages += 1
                self.render_queue.put(pidx)
                continue
            # Reuse the manifest and regions read under the same lock.
            order = order_regions_for_reading(regions, image_path=page.get("image_path"))
            rank = {rid: pos for pos, rid in enumerate(order)}
            rows = [(int(row["id"]), str(row["text"])) for row in raw_rows]
            rows.sort(key=lambda item: rank.get(item[0], len(rank) + item[0]))
            counts = {int(row["id"]): max(1, int(row.get("lines") or 1)) for row in raw_rows}
            batch.active_pages.append(pidx)
            batch.uncached_pages_map[pidx] = rows
            batch.uncached_line_counts_map[pidx] = {rid: counts[rid] for rid, _ in rows}

    def _record_cache_hits(self, report):
        # Count only explicit translation-cache hits, never cached tokens or existing edits.
        hits = report.get("cache_hits") if isinstance(report, dict) else None
        if type(hits) is int and hits >= 0:
            self.cache_stats_available = True
            self.cache_hits += hits

    def _send_batch(self, batch: TranslationBatch) -> None:
        batch_refusal = False
        batch.batch_obj = build_batch_payload(
            batch.uncached_pages_map,
            page_line_counts=batch.uncached_line_counts_map,
            use_semantic_lb=self.use_semantic_lb,
        )

        self.send_count += 1
        real_send_count = self.send_count
        refresh_interval = max(0, int(self.prompt_refresh_every))
        continue_chat = (real_send_count > 1) if self.capabilities.supports_continue_chat else False
        include_guidelines = (not continue_chat) or (
            refresh_interval > 0 and (real_send_count - 1) % refresh_interval == 0
        )
        batch_texts = [str(t or "") for rows in batch.uncached_pages_map.values() for _rid, t in rows]
        batch_glossary = self.session_glossary.match_for_texts(batch_texts)
        api_extra_kwargs: dict[str, Any] = {}
        batch_ctx_pages: list[Any] = []
        batch_ctx_block = ""
        if self.transport.build_api_prompts is not None:
            include_guidelines = True
            if self.effective_ctx_size > 0:
                with self.project_lock:
                    ctx_turns = build_prev_context_turns(
                        self.project, min(batch.active_pages), context_size=self.effective_ctx_size
                    )
            else:
                ctx_turns = []
            batch_ctx_pages = [t.get("page") for t in ctx_turns if isinstance(t, dict)]
            sys_p, usr_p = self.transport.build_api_prompts(
                batch.batch_obj,
                target_lang=self.target_lang,
                prompt_instructions=self.prompt_instructions,
                glossary=batch_glossary,
                batch_index=batch.active_pages[0] + 1,
                total_batches=self.total_pages,
                is_retry=False,
                line_break_instructions=self.lb_instructions,
                multimodal=bool(self.multimodal),
                extract_glossary=self.use_extract_glossary,
            )
            task_text = usr_p
            api_extra_kwargs["_api_system_prompt"] = sys_p
            api_extra_kwargs["_api_user_prompt"] = usr_p
            api_extra_kwargs["_api_context_turns"] = ctx_turns or None
        else:
            task_text = _build_task_prompt(
                batch.batch_obj,
                target_lang=self.target_lang,
                prompt_instructions=self.prompt_instructions,
                glossary=batch_glossary,
                batch_index=batch.active_pages[0] + 1,
                total_batches=self.total_pages,
                is_retry=False,
                include_guidelines=include_guidelines,
                line_break_instructions=self.lb_instructions,
                multimodal=bool(self.multimodal),
                extract_glossary=self.use_extract_glossary,
            )
            if (not continue_chat) and min(batch.active_pages) > 0 and self.effective_ctx_size > 0:
                with self.project_lock:
                    ctx_turns = build_prev_context_turns(
                        self.project, min(batch.active_pages), context_size=self.effective_ctx_size
                    )
                batch_ctx_pages = [t.get("page") for t in ctx_turns if isinstance(t, dict)]
                batch_ctx_block = format_prev_context_block(ctx_turns)
                if batch_ctx_block:
                    task_text = f"{batch_ctx_block}\n\n{task_text}"
        with tempfile.TemporaryDirectory(prefix=f"mt_mm_b{batch.active_pages[0]}_") as mm_dir:
            attachments = (
                _prepare_batch_attachments(
                    self.project, batch.batch_obj, Path(mm_dir), max_size=self.multimodal_max_size
                )
                if self.multimodal
                else []
            )
            call_kwargs = self._request_options()
            call_kwargs.update(continue_chat=continue_chat, attach_files=attachments or None, **api_extra_kwargs)
            req_log_main: dict[str, Any] = {
                "event": "page_translate_request",
                "page": batch.active_pages[0],
                "pages": batch.active_pages,
                "attempt": 0,
                "region_count": len(batch.batch_obj["expected_page_regions"]),
                "continue_chat": bool(continue_chat),
                "include_guidelines": bool(include_guidelines),
                "prompt_chars": len(task_text),
                "prompt": task_text,
                "context_pages": batch_ctx_pages,
                "previous_context": batch_ctx_block,
                "matched_glossary": batch_glossary,
                "attachments": len(attachments),
            }
            if self.transport.build_api_prompts is not None:
                req_log_main["system_prompt"] = api_extra_kwargs.get("_api_system_prompt")
            append_gemlatch_log(self.log_path, req_log_main)
            tr_t0 = time.monotonic()
            try:
                report = self.transport.send(task_text, **call_kwargs)
                if isinstance(report, dict) and report.get("chat_url"):
                    self.active_chat_url = str(report["chat_url"])
            except GemlatchError as exc:
                tr_elapsed_ms = round((time.monotonic() - tr_t0) * 1000.0, 2)
                self._add_stage_ms("translate", tr_elapsed_ms)
                append_gemlatch_log(
                    self.log_path,
                    {
                        "event": "page_translate_error",
                        "page": batch.active_pages[0],
                        "pages": batch.active_pages,
                        "attempt": 0,
                        "exit_code": exc.exit_code,
                        "error": exc.error,
                        "message": str(exc)[:500],
                        "elapsed_ms": tr_elapsed_ms,
                        "details": exc.details,
                        "delete_old_chat_ok": (
                            exc.details.get("delete_old_chat_ok") if isinstance(exc.details, dict) else None
                        ),
                        "traceback": traceback.format_exc(),
                    },
                )
                if isinstance(exc.details, dict):
                    rep = exc.details.get("report")
                    if isinstance(rep, dict) and rep.get("chat_url"):
                        self.active_chat_url = str(rep["chat_url"])
                if exc.exit_code in _HARD_FATAL_EXIT_CODES or not self.skip_on_refusal:
                    self.fatal_error.append(exc)
                    self.stop_event.set()
                    return
                batch_refusal = (
                    batch_refusal or _is_moderation_refusal(str(exc)) or _is_moderation_refusal(exc.details)
                )
                report = {"summary": str(exc)}
            tr_elapsed_ms = round((time.monotonic() - tr_t0) * 1000.0, 2)
            self._add_stage_ms("translate", tr_elapsed_ms)

        main_terms: list[dict[str, Any]] = []
        if self.use_extract_glossary:
            main_terms = parse_new_terms_block(report)
            self.extracted_terms_count += self.session_glossary.merge_terms(main_terms)
        block = extract_translation_block(report)
        page_patch = parse_patch_text(block) if block else {"dedup": {}, "pages": {}}
        _merge_patch(batch.translation_patch, page_patch)
        batch.last_refusal = batch_refusal or ((not block) and _is_moderation_refusal(report))
        batch.last_tool_error = (not block) and _is_transient_tool_error(report)
        batch.missing_info = find_missing_entries(batch.batch_obj, batch.translation_patch)
        self._record_cache_hits(report)
        main_raw_reply = str(report.get("summary") or "") if isinstance(report, dict) else ""
        append_gemlatch_log(
            self.log_path,
            {
                "event": "page_translate_response",
                "page": batch.active_pages[0],
                "pages": batch.active_pages,
                "attempt": 0,
                "elapsed_ms": tr_elapsed_ms,
                "has_block": bool(block),
                "missing_count": batch.missing_info["missing_count"],
                "missing_ids": format_missing_ids(batch.missing_info),
                "refusal": batch.last_refusal,
                "tool_error": batch.last_tool_error,
                "chat_url": report.get("chat_url") if isinstance(report, dict) else None,
                "reply_excerpt": main_raw_reply[:600],
                "raw_reply": main_raw_reply,
                "extracted_tsv": block or "",
                "translations": build_translation_pairs(batch.batch_obj, page_patch),
                "extracted_terms": main_terms,
                **self._extract_reply_meta(report),
            },
        )

        batch.partition()

    def _retry_batch(self, batch: TranslationBatch) -> None:
        if (
            batch.fallback_pages
            and len(batch.active_pages) > 1
            and (batch.last_refusal or batch.last_tool_error)
            and not self.stop_event.is_set()
        ):
            br_stage = (
                "batch_tool_error_retry"
                if (batch.last_tool_error and not batch.last_refusal)
                else "batch_refusal_retry"
            )
            self.send_count += 1
            retry_batch_obj = batch.batch_obj
            retry_texts = [str(t or "") for rows in batch.uncached_pages_map.values() for _rid, t in rows]
            retry_batch_glossary = self.session_glossary.match_for_texts(retry_texts)
            batch_retry_kwargs = self._request_options()
            br_ctx_pages: list[Any] = []
            br_ctx_block = ""
            if self.transport.build_api_prompts is not None:
                if self.effective_ctx_size > 0:
                    with self.project_lock:
                        ctx_turns = build_prev_context_turns(
                            self.project, min(batch.active_pages), context_size=self.effective_ctx_size
                        )
                else:
                    ctx_turns = []
                br_ctx_pages = [t.get("page") for t in ctx_turns if isinstance(t, dict)]
                sys_p, usr_p = self.transport.build_api_prompts(
                    retry_batch_obj,
                    target_lang=self.target_lang,
                    prompt_instructions=self.prompt_instructions,
                    glossary=retry_batch_glossary,
                    batch_index=batch.active_pages[0] + 1,
                    total_batches=self.total_pages,
                    is_retry=True,
                    line_break_instructions=self.lb_instructions,
                    multimodal=False,
                    extract_glossary=self.use_extract_glossary,
                )
                batch_retry_task = usr_p
                batch_retry_kwargs["_api_system_prompt"] = sys_p
                batch_retry_kwargs["_api_user_prompt"] = usr_p
                batch_retry_kwargs["_api_context_turns"] = ctx_turns or None
            else:
                batch_retry_task = _build_task_prompt(
                    retry_batch_obj,
                    target_lang=self.target_lang,
                    prompt_instructions=self.prompt_instructions,
                    glossary=retry_batch_glossary,
                    batch_index=batch.active_pages[0] + 1,
                    total_batches=self.total_pages,
                    is_retry=True,
                    include_guidelines=True,
                    line_break_instructions=self.lb_instructions,
                    multimodal=False,
                    extract_glossary=self.use_extract_glossary,
                )
                if min(batch.active_pages) > 0 and self.effective_ctx_size > 0:
                    with self.project_lock:
                        ctx_turns = build_prev_context_turns(
                            self.project, min(batch.active_pages), context_size=self.effective_ctx_size
                        )
                    br_ctx_pages = [t.get("page") for t in ctx_turns if isinstance(t, dict)]
                    br_ctx_block = format_prev_context_block(ctx_turns)
                    if br_ctx_block:
                        batch_retry_task = f"{br_ctx_block}\n\n{batch_retry_task}"
            if self.transport.can_delete_chat and self.delete_old_chat and self.active_chat_url:
                batch_retry_kwargs["delete_old_chat_url"] = self.active_chat_url
            req_log_br: dict[str, Any] = {
                "event": "page_translate_request",
                "stage": br_stage,
                "page": batch.active_pages[0],
                "pages": batch.active_pages,
                "attempt": 1,
                "region_count": len(batch.batch_obj["expected_page_regions"]),
                "continue_chat": False,
                "include_guidelines": True,
                "prompt_chars": len(batch_retry_task),
                "prompt": batch_retry_task,
                "context_pages": br_ctx_pages,
                "previous_context": br_ctx_block,
                "matched_glossary": retry_batch_glossary,
                "delete_old_chat_url": batch_retry_kwargs.get("delete_old_chat_url"),
            }
            if self.transport.build_api_prompts is not None:
                req_log_br["system_prompt"] = batch_retry_kwargs.get("_api_system_prompt")
            append_gemlatch_log(self.log_path, req_log_br)
            retry_batch_refusal = False
            br_t0 = time.monotonic()
            try:
                br_report = self.transport.send(batch_retry_task, **batch_retry_kwargs)
                if isinstance(br_report, dict) and br_report.get("chat_url"):
                    self.active_chat_url = str(br_report["chat_url"])
            except GemlatchError as exc:
                br_elapsed_ms = round((time.monotonic() - br_t0) * 1000.0, 2)
                self._add_stage_ms("translate", br_elapsed_ms)
                append_gemlatch_log(
                    self.log_path,
                    {
                        "event": "page_translate_error",
                        "stage": br_stage,
                        "page": batch.active_pages[0],
                        "pages": batch.active_pages,
                        "attempt": 1,
                        "exit_code": exc.exit_code,
                        "error": exc.error,
                        "message": str(exc)[:500],
                        "elapsed_ms": br_elapsed_ms,
                        "details": exc.details,
                        "delete_old_chat_ok": (
                            exc.details.get("delete_old_chat_ok") if isinstance(exc.details, dict) else None
                        ),
                        "traceback": traceback.format_exc(),
                    },
                )
                if isinstance(exc.details, dict):
                    rep = exc.details.get("report")
                    if isinstance(rep, dict) and rep.get("chat_url"):
                        self.active_chat_url = str(rep["chat_url"])
                if exc.exit_code in _HARD_FATAL_EXIT_CODES or not self.skip_on_refusal:
                    self.fatal_error.append(exc)
                    self.stop_event.set()
                    return
                retry_batch_refusal = _is_moderation_refusal(str(exc)) or _is_moderation_refusal(exc.details)
                br_report = {"summary": str(exc)}
            br_elapsed_ms = round((time.monotonic() - br_t0) * 1000.0, 2)
            self._add_stage_ms("translate", br_elapsed_ms)
            br_terms: list[dict[str, Any]] = []
            if self.use_extract_glossary:
                br_terms = parse_new_terms_block(br_report)
                self.extracted_terms_count += self.session_glossary.merge_terms(br_terms)
            br_block = extract_translation_block(br_report)
            br_patch = parse_patch_text(br_block) if br_block else {"dedup": {}, "pages": {}}
            _merge_patch(batch.translation_patch, br_patch)
            batch.last_refusal = retry_batch_refusal or ((not br_block) and _is_moderation_refusal(br_report))
            batch.missing_info = find_missing_entries(batch.batch_obj, batch.translation_patch)
            self._record_cache_hits(br_report)
            br_raw_reply = str(br_report.get("summary") or "") if isinstance(br_report, dict) else ""
            append_gemlatch_log(
                self.log_path,
                {
                    "event": "page_translate_response",
                    "stage": br_stage,
                    "page": batch.active_pages[0],
                    "pages": batch.active_pages,
                    "attempt": 1,
                    "elapsed_ms": br_elapsed_ms,
                    "has_block": bool(br_block),
                    "missing_count": batch.missing_info["missing_count"],
                    "missing_ids": format_missing_ids(batch.missing_info),
                    "refusal": batch.last_refusal,
                    "chat_url": br_report.get("chat_url") if isinstance(br_report, dict) else None,
                    "reply_excerpt": br_raw_reply[:600],
                    "raw_reply": br_raw_reply,
                    "extracted_tsv": br_block or "",
                    "translations": build_translation_pairs(retry_batch_obj, br_patch),
                    "extracted_terms": br_terms,
                    **self._extract_reply_meta(br_report),
                },
            )
            batch.partition()

    def _commit_batch(self, batch: TranslationBatch) -> None:
        for pidx in batch.done_pages:
            combined_p = dict((batch.translation_patch.get("pages") or {}).get(pidx) or {})
            self._apply_page_patch(pidx, combined_p)
            self.translated_pages += 1
            self.render_queue.put(pidx)

        if batch.fallback_pages:
            if len(batch.active_pages) > 1:
                append_gemlatch_log(
                    self.log_path,
                    {
                        "event": "batch_fallback_to_single_page",
                        "batch_pages": batch.active_pages,
                        "fallback_pages": batch.fallback_pages,
                        "refusal": batch.last_refusal,
                    },
                )
                print(
                    f"[pipeline] batch {batch.active_pages} degraded to single-page retry for {batch.fallback_pages}",
                    file=sys.stderr,
                )
                for fpidx in batch.fallback_pages:
                    if self.stop_event.is_set():
                        break
                    existing_p: dict[int, Any] = {}
                    existing_p.update((batch.translation_patch.get("pages") or {}).get(fpidx) or {})
                    ok_page, final_p, page_refusal = self._translate_single_page_fallback(
                        fpidx,
                        batch.uncached_pages_map[fpidx],
                        batch.uncached_line_counts_map[fpidx],
                        existing_p,
                    )
                    if self.stop_event.is_set():
                        break
                    if any(final_p.values()):
                        self._apply_page_patch(fpidx, final_p)
                    if (
                        not ok_page
                        and self.skip_on_refusal
                        and not (batch.translation_patch.get("pages") or {}).get(fpidx)
                        and not any(str((v or {}).get("translation") or "").strip() for v in final_p.values())
                    ):
                        reason = (
                            "moderation_refusal"
                            if page_refusal or batch.last_refusal
                            else "no_translation_returned"
                        )
                        self.skipped_pages.append({"page": fpidx, "reason": reason})
                        print(
                            f"[pipeline] page {fpidx + 1}/{self.total_pages} skipped (refusal/no_translation)",
                            file=sys.stderr,
                        )
                        append_gemlatch_log(
                            self.log_path,
                            {"event": "page_skipped", "page": fpidx, "reason": reason},
                        )
                        continue
                    self.translated_pages += 1
                    self.render_queue.put(fpidx)
            else:
                self._retry_missing(batch)

    def _retry_missing(self, batch: TranslationBatch) -> None:
        fpidx = batch.fallback_pages[0]
        for retry_round in retry_attempts(self.max_retries):
            if not batch.missing_info["missing_count"] or self.stop_event.is_set():
                break
            subset_batch = _build_subset_batch(batch.batch_obj, batch.missing_info)
            subset_texts = [
                str(t or "") for rows in (subset_batch.get("pages") or {}).values() for _rid, t in rows
            ]
            retry_glossary = self.session_glossary.match_for_texts(subset_texts)
            retry_extra_kwargs: dict[str, Any] = {}
            r_ctx_pages: list[Any] = []
            r_ctx_block = ""
            if self.transport.build_api_prompts is not None:
                retry_sys_p, retry_usr_p = self.transport.build_api_prompts(
                    subset_batch,
                    target_lang=self.target_lang,
                    prompt_instructions=self.prompt_instructions,
                    glossary=retry_glossary,
                    batch_index=fpidx + 1,
                    total_batches=self.total_pages,
                    is_retry=True,
                    line_break_instructions=self.lb_instructions,
                    multimodal=False,
                    extract_glossary=self.use_extract_glossary,
                )
                retry_task = retry_usr_p
                retry_extra_kwargs["_api_system_prompt"] = retry_sys_p
                retry_extra_kwargs["_api_user_prompt"] = retry_usr_p
                if fpidx > 0 and self.effective_ctx_size > 0:
                    with self.project_lock:
                        r_ctx_turns = build_prev_context_turns(
                            self.project, fpidx, context_size=self.effective_ctx_size
                        )
                    r_ctx_pages = [t.get("page") for t in r_ctx_turns if isinstance(t, dict)]
                    retry_extra_kwargs["_api_context_turns"] = r_ctx_turns
            else:
                retry_task = _build_task_prompt(
                    subset_batch,
                    target_lang=self.target_lang,
                    prompt_instructions=self.prompt_instructions,
                    glossary=retry_glossary,
                    batch_index=fpidx + 1,
                    total_batches=self.total_pages,
                    is_retry=True,
                    include_guidelines=True,
                    line_break_instructions=self.lb_instructions,
                    multimodal=False,
                    extract_glossary=self.use_extract_glossary,
                )
                if fpidx > 0 and self.effective_ctx_size > 0:
                    with self.project_lock:
                        retry_ctx_turns = build_prev_context_turns(
                            self.project, fpidx, context_size=self.effective_ctx_size
                        )
                    r_ctx_pages = [t.get("page") for t in retry_ctx_turns if isinstance(t, dict)]
                    r_ctx_block = format_prev_context_block(retry_ctx_turns)
                    if r_ctx_block:
                        retry_task = f"{r_ctx_block}\n\n{retry_task}"
            self.send_count += 1
            retry_kwargs = self._request_options()
            retry_kwargs.update(**retry_extra_kwargs)
            if self.transport.can_delete_chat and self.delete_old_chat and self.active_chat_url:
                retry_kwargs["delete_old_chat_url"] = self.active_chat_url
            req_log_r: dict[str, Any] = {
                "event": "page_translate_request",
                "page": fpidx,
                "attempt": retry_round,
                "region_count": subset_batch.get("region_count", 0),
                "continue_chat": False,
                "include_guidelines": True,
                "prompt_chars": len(retry_task),
                "prompt": retry_task,
                "context_pages": r_ctx_pages,
                "previous_context": r_ctx_block,
                "matched_glossary": retry_glossary,
                "delete_old_chat_url": retry_kwargs.get("delete_old_chat_url"),
            }
            if self.transport.build_api_prompts is not None:
                req_log_r["system_prompt"] = retry_kwargs.get("_api_system_prompt")
            append_gemlatch_log(self.log_path, req_log_r)
            rr_t0 = time.monotonic()
            try:
                retry_report = self.transport.send(retry_task, **retry_kwargs)
                if isinstance(retry_report, dict) and retry_report.get("chat_url"):
                    self.active_chat_url = str(retry_report["chat_url"])
            except GemlatchError as exc:
                rr_elapsed_ms = round((time.monotonic() - rr_t0) * 1000.0, 2)
                self._add_stage_ms("translate", rr_elapsed_ms)
                append_gemlatch_log(
                    self.log_path,
                    {
                        "event": "page_translate_error",
                        "page": fpidx,
                        "attempt": retry_round,
                        "exit_code": exc.exit_code,
                        "error": exc.error,
                        "message": str(exc)[:500],
                        "elapsed_ms": rr_elapsed_ms,
                        "details": exc.details,
                        "delete_old_chat_ok": (
                            exc.details.get("delete_old_chat_ok") if isinstance(exc.details, dict) else None
                        ),
                        "traceback": traceback.format_exc(),
                    },
                )
                if isinstance(exc.details, dict):
                    rep = exc.details.get("report")
                    if isinstance(rep, dict) and rep.get("chat_url"):
                        self.active_chat_url = str(rep["chat_url"])
                if exc.exit_code in _HARD_FATAL_EXIT_CODES or not self.skip_on_refusal:
                    self.fatal_error.append(exc)
                    self.stop_event.set()
                    break
                batch.last_refusal = (
                    batch.last_refusal or _is_moderation_refusal(str(exc)) or _is_moderation_refusal(exc.details)
                )
                continue
            rr_elapsed_ms = round((time.monotonic() - rr_t0) * 1000.0, 2)
            self._add_stage_ms("translate", rr_elapsed_ms)
            rr_terms: list[dict[str, Any]] = []
            if self.use_extract_glossary:
                rr_terms = parse_new_terms_block(retry_report)
                self.extracted_terms_count += self.session_glossary.merge_terms(rr_terms)
            retry_block = extract_translation_block(retry_report)
            retry_refusal = (not retry_block) and _is_moderation_refusal(retry_report)
            self._record_cache_hits(retry_report)
            rr_raw_reply = str(retry_report.get("summary") or "") if isinstance(retry_report, dict) else ""
            if retry_refusal:
                batch.last_refusal = True
                append_gemlatch_log(
                    self.log_path,
                    {
                        "event": "page_translate_response",
                        "page": fpidx,
                        "attempt": retry_round,
                        "elapsed_ms": rr_elapsed_ms,
                        "has_block": False,
                        "missing_count": batch.missing_info["missing_count"],
                        "missing_ids": format_missing_ids(batch.missing_info),
                        "refusal": True,
                        "chat_url": (retry_report.get("chat_url") if isinstance(retry_report, dict) else None),
                        "reply_excerpt": rr_raw_reply[:600],
                        "raw_reply": rr_raw_reply,
                        "extracted_tsv": "",
                        "translations": [],
                        "extracted_terms": rr_terms,
                        **self._extract_reply_meta(retry_report),
                    },
                )
                continue
            retry_patch = parse_patch_text(retry_block) if retry_block else {"dedup": {}, "pages": {}}
            _merge_patch(batch.translation_patch, retry_patch)
            batch.missing_info = find_missing_entries(batch.batch_obj, batch.translation_patch)
            append_gemlatch_log(
                self.log_path,
                {
                    "event": "page_translate_response",
                    "page": fpidx,
                    "attempt": retry_round,
                    "elapsed_ms": rr_elapsed_ms,
                    "has_block": bool(retry_block),
                    "missing_count": batch.missing_info["missing_count"],
                    "missing_ids": format_missing_ids(batch.missing_info),
                    "refusal": False,
                    "chat_url": (retry_report.get("chat_url") if isinstance(retry_report, dict) else None),
                    "reply_excerpt": rr_raw_reply[:600],
                    "raw_reply": rr_raw_reply,
                    "extracted_tsv": retry_block or "",
                    "translations": build_translation_pairs(subset_batch, retry_patch),
                    "extracted_terms": rr_terms,
                    **self._extract_reply_meta(retry_report),
                },
            )

        if self.stop_event.is_set():
            return

        combined_p = dict((batch.translation_patch.get("pages") or {}).get(fpidx) or {})
        self._apply_page_patch(fpidx, combined_p)

        if (
            self.skip_on_refusal
            and batch.missing_info["missing_count"] == len(batch.uncached_pages_map[fpidx])
            and not (batch.translation_patch.get("pages") or {}).get(fpidx)
        ):
            reason = "moderation_refusal" if batch.last_refusal else "no_translation_returned"
            self.skipped_pages.append({"page": fpidx, "reason": reason})
            print(
                f"[pipeline] page {fpidx + 1}/{self.total_pages} skipped (refusal/no_translation)",
                file=sys.stderr,
            )
            append_gemlatch_log(
                self.log_path,
                {"event": "page_skipped", "page": fpidx, "reason": reason},
            )
            return
        self.translated_pages += 1
        self.render_queue.put(fpidx)

    def _do_render_page(self, worker: Any, pidx: int) -> None:
        with self.project_lock:
            img_path = str(self.pages[pidx]["image_path"])
            has_json, regions = page_has_json_and_regions(self.pages[pidx])
            skip_inp = pidx in self.skip_inpaint_pages
        if self.inpaint and has_json and regions and not skip_inp:
            inp_t0 = time.monotonic()
            inp_res = worker.run_stage(
                "inpaint",
                [img_path],
                config_overrides=self.merged_cfg,
                overwrite=self.overwrite,
                timeout_sec=self.timeout_sec,
            )
            inp_elapsed_ms = round((time.monotonic() - inp_t0) * 1000.0, 2)
            self._add_stage_ms("inpaint", inp_elapsed_ms)
            items = inp_res.get("items") or []
            item0 = items[0] if items and isinstance(items[0], dict) else {}
            if item0.get("inpainted_path"):
                with self.project_lock:
                    self.pages[pidx]["inpainted_path"] = item0["inpainted_path"]
            if not inp_res.get("ok"):
                reason = inp_res.get("error") or "inpaint_failed"
                with self.project_lock:
                    self.failed_pages.append({"page": pidx, "stage": "inpaint", "reason": reason})
                append_gemlatch_log(
                    self.log_path,
                    {
                        "event": "page_inpaint_failed",
                        "page": pidx,
                        "reason": reason,
                        "elapsed_ms": inp_elapsed_ms,
                        "mode": item0.get("mode"),
                        "inpainter": item0.get("inpainter"),
                        "solid_fill_pure_bubbles": item0.get("solid_fill_pure_bubbles"),
                    },
                )
            else:
                append_gemlatch_log(
                    self.log_path,
                    {
                        "event": "page_inpaint",
                        "page": pidx,
                        "elapsed_ms": inp_elapsed_ms,
                        "inpainted_path": item0.get("inpainted_path"),
                        "skipped": bool(item0.get("skipped", False)),
                        "mode": item0.get("mode"),
                        "mask_is_refined": item0.get("mask_is_refined"),
                        "inpainter": item0.get("inpainter"),
                        "solid_fill_pure_bubbles": item0.get("solid_fill_pure_bubbles"),
                    },
                )
        else:
            skip_reason = "disabled" if not self.inpaint else ("no_json" if not has_json else "no_regions")
            append_gemlatch_log(
                self.log_path,
                {"event": "page_inpaint_skipped", "page": pidx, "reason": skip_reason},
            )
        if self.no_render:
            return
        rnd_t0 = time.monotonic()
        rnd_res = worker.run_stage(
            "render",
            [img_path],
            config_overrides=self.merged_cfg,
            output_dir=self.output_dir,
            save_to_chinese_dir=self.effective_chinese,
            overwrite=self.overwrite,
            output_format=self.effective_format,
            timeout_sec=self.timeout_sec,
        )
        rnd_elapsed_ms = round((time.monotonic() - rnd_t0) * 1000.0, 2)
        self._add_stage_ms("render", rnd_elapsed_ms)
        items = rnd_res.get("items") or []
        rnd_item0 = items[0] if items and isinstance(items[0], dict) else {}
        out_p = rnd_item0.get("output_path")
        if not out_p:
            expected = expected_render_output_path(
                img_path, self.preset_cfg, self.output_dir, self.effective_chinese, self.effective_format
            )
            out_p = str(expected) if expected.is_file() else None
        render_failed = not rnd_res.get("ok") or rnd_item0.get("ok") is False
        if render_failed or not out_p or not Path(out_p).is_file():
            reason = (
                rnd_res.get("error")
                or rnd_item0.get("error")
                or ("render_failed" if render_failed else "missing_output")
            )
            with self.project_lock:
                self.failed_pages.append({"page": pidx, "stage": "render", "reason": reason})
            append_gemlatch_log(
                self.log_path,
                {
                    "event": "page_render_failed",
                    "page": pidx,
                    "reason": reason,
                    "elapsed_ms": rnd_elapsed_ms,
                    "renderer": rnd_item0.get("renderer"),
                    "layout_mode": rnd_item0.get("layout_mode"),
                    "font_family": rnd_item0.get("font_family"),
                },
            )
            return
        with self.project_lock:
            self.pages[pidx]["output_path"] = out_p
            if rnd_item0.get("skipped"):
                self.skipped_pages.append({"page": pidx, "stage": "render", "reason": "engine_skipped"})
                return
        self.rendered_paths.append(out_p)
        self.rendered_pages += 1
        print(f"[pipeline] page {pidx + 1}/{self.total_pages} rendered -> {out_p or 'ok'}", file=sys.stderr)
        append_gemlatch_log(
            self.log_path,
            {
                "event": "page_render",
                "page": pidx,
                "output_path": out_p,
                "elapsed_ms": rnd_elapsed_ms,
                "renderer": rnd_item0.get("renderer"),
                "layout_mode": rnd_item0.get("layout_mode"),
                "font_family": rnd_item0.get("font_family"),
            },
        )

    def _do_extract_page(self, worker: Any, pidx: int) -> None:
        with self.project_lock:
            img_path = str(self.pages[pidx]["image_path"])
        ext_t0 = time.monotonic()
        ext_res = worker.run_stage(
            "extract",
            [img_path],
            config_overrides=self.merged_cfg,
            overwrite=self.overwrite,
            timeout_sec=self.timeout_sec,
        )
        ext_elapsed_ms = round((time.monotonic() - ext_t0) * 1000.0, 2)
        self._add_stage_ms("extract", ext_elapsed_ms)
        items = ext_res.get("items") or []
        ext_item0 = items[0] if items and isinstance(items[0], dict) else {}
        with self.project_lock:
            if ext_item0.get("json_path"):
                self.pages[pidx]["json_path"] = ext_item0["json_path"]
            has_json, regs = page_has_json_and_regions(self.pages[pidx])
            if not ext_res.get("ok") or ext_item0.get("ok") is False or not has_json:
                reason = (
                    ext_res.get("error")
                    or ext_item0.get("error")
                    or ("extract_failed" if has_json else "missing_or_invalid_json")
                )
                self.failed_pages.append({"page": pidx, "stage": "extract", "reason": reason})
                append_gemlatch_log(
                    self.log_path,
                    {
                        "event": "page_extract_failed",
                        "page": pidx,
                        "reason": reason,
                        "elapsed_ms": ext_elapsed_ms,
                        "detector": ext_item0.get("detector"),
                        "ocr": ext_item0.get("ocr"),
                    },
                )
                return
            if not regs:
                self.skip_inpaint_pages.add(pidx)
            resolved_json_path = self.pages[pidx].get("json_path")
        self.extracted_pages += 1
        append_gemlatch_log(
            self.log_path,
            {
                "event": "page_extract",
                "page": pidx,
                "regions": len(regs),
                "regions_count": ext_item0.get("regions_count", len(regs)),
                "elapsed_ms": ext_elapsed_ms,
                "image_size": ext_item0.get("image_size"),
                "detector": ext_item0.get("detector"),
                "ocr": ext_item0.get("ocr"),
                "json_path": resolved_json_path,
            },
        )
        self.translate_queue.put(pidx)

    def _schedule(self) -> None:
        translator_thread = threading.Thread(target=self._translation_worker, daemon=True)
        translator_thread.start()

        extract_iter = iter(self.to_extract)
        translator_done = False

        try:
            with self.worker_cls() as worker:
                if hasattr(worker, "_log_file") and worker._log_file:
                    self.worker_log_file = str(worker._log_file)
                first_pidx = next(extract_iter, None)
                if first_pidx is not None and not self.stop_event.is_set():
                    self._do_extract_page(worker, first_pidx)

                while not translator_done:
                    if self.stop_event.is_set():
                        break
                    try:
                        r_item = self.render_queue.get(timeout=0.05)
                        if r_item is None:
                            translator_done = True
                            break
                        self._do_render_page(worker, r_item)
                        continue
                    except queue.Empty:
                        pass

                    next_pidx = next(extract_iter, None)
                    if next_pidx is not None:
                        self._do_extract_page(worker, next_pidx)
                    else:
                        self.translate_queue.put(None)
                        while not translator_done:
                            if self.stop_event.is_set():
                                break
                            r_item = self.render_queue.get()
                            if r_item is None:
                                translator_done = True
                                break
                            self._do_render_page(worker, r_item)
        finally:
            self.stop_event.set()
            self.translate_queue.put(None)

        translator_thread.join(timeout=5.0)

        if self.fatal_error:
            exc = self.fatal_error[0]
            if isinstance(exc, GemlatchError):
                raise exc
            raise RuntimeError(str(exc)) from exc

    def _summary(self) -> dict[str, Any]:
        qa_t0 = time.monotonic()
        with self.project_lock:
            refresh_project_pages(self.project)
            qa_report = audit_project_translations(
                self.project, target_lang=self.target_lang, page_indices=self.selected_indices
            )
        qa_elapsed_ms = round((time.monotonic() - qa_t0) * 1000.0, 2)
        self._add_stage_ms("qa", qa_elapsed_ms)

        append_gemlatch_log(
            self.log_path,
            {
                "event": "qa_audit",
                "ok": qa_report.get("ok"),
                "total_issues": qa_report.get("total_issues", 0),
                "empty_count": qa_report.get("empty_count", 0),
                "residual_kana_count": qa_report.get("residual_kana_count", 0),
                "elapsed_ms": qa_elapsed_ms,
                "issues": qa_report.get("issues") or [],
            },
        )

        total_elapsed_ms = round((time.monotonic() - self.session_t0) * 1000.0, 2)
        avg_page_ms = round(total_elapsed_ms / max(1, self.total_pages), 2)
        append_gemlatch_log(
            self.log_path,
            {
                "event": "session_end",
                "extracted_pages": self.extracted_pages,
                "translated_pages": self.translated_pages,
                "rendered_pages": self.rendered_pages,
                "cache_hits": self.cache_hits, "cache_stats_available": self.cache_stats_available,
                "skipped_pages": len(self.skipped_pages),
                "failed_pages": len(self.failed_pages),
                "extracted_terms_count": self.extracted_terms_count,
                "saved_glossary_path": self.saved_glossary_path,
                "worker_log_file": self.worker_log_file,
                "total_elapsed_ms": total_elapsed_ms,
                "stage_elapsed_ms": {k: round(v, 2) for k, v in self.stage_elapsed_ms.items()},
                "avg_page_ms": avg_page_ms,
            },
        )

        translate_stage_key = f"translate_{self.norm_via}"
        return {
            "ok": len(self.failed_pages) == 0,
            "via": self.norm_via,
            "engine": self.engine_backend.name,
            "concurrent": True,
            "extracted_pages": self.extracted_pages,
            "translated_pages": self.translated_pages,
            "rendered_pages": self.rendered_pages,
            "cache_hits": self.cache_hits, "cache_stats_available": self.cache_stats_available,
            "skipped_pages": self.skipped_pages,
            "failed_pages": self.failed_pages,
            "extracted_terms_count": self.extracted_terms_count,
            "saved_glossary_path": self.saved_glossary_path,
            "rendered_paths": self.rendered_paths,
            "log_file": str(self.log_path) if self.log_path else "",
            "readable_log_file": self.readable_log_file,
            "worker_log_file": self.worker_log_file,
            "qa_report": qa_report,
            "stages": {
                "extract": {
                    "ok": not any(f.get("stage") == "extract" for f in self.failed_pages),
                    "processed": self.extracted_pages,
                },
                translate_stage_key: {
                    "ok": not any(f.get("stage") == "translate" for f in self.failed_pages),
                    "translated_pages": self.translated_pages,
                    "cache_hits": self.cache_hits, "cache_stats_available": self.cache_stats_available,
                    "skipped_pages": self.skipped_pages,
                },
                "render": {
                    "ok": not any(f.get("stage") == "render" for f in self.failed_pages),
                    "processed": self.rendered_pages,
                    "outputs": self.rendered_paths,
                },
            },
        }


__all__ = ["run_concurrent_pipeline"]
