"""Export presets and high-level extract, inpaint, render, and pipeline orchestration."""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.core.gemlatch_translator import (
    GemlatchError,
    _HARD_FATAL_EXIT_CODES,
    _build_subset_batch,
    _build_task_prompt,
    _delete_cdp_gemini_chat,
    _invoke_gemlatch,
    _is_moderation_refusal,
    _is_transient_tool_error,
    _load_semantic_linebreak_config,
    _merge_patch,
    _prepare_batch_attachments,
    append_gemlatch_log,
    check_gemlatch_health,
    create_gemlatch_log_path,
    extract_translation_block,
    find_missing_entries,
    load_prompt_instructions,
    resolve_default_prompt_file,
    translate_via_gemlatch,
)
from cli_anything.manga_translator.core.glossary import (
    SessionGlossary,
    load_extract_glossary_default,
    parse_new_terms_block,
)
from cli_anything.manga_translator.core.manifest import (
    apply_translations,
    audit_project_translations,
    build_prev_context_turns,
    export_manifest,
    format_compact_tsv,
    format_prev_context_block,
    get_work_json_path,
    load_context_size_default,
    order_regions_for_reading,
    parse_patch_text,
)
from cli_anything.manga_translator.core.project import parse_pages_spec, refresh_project_pages
from cli_anything.manga_translator.core.run_logger import (
    build_config_snapshot,
    build_translation_pairs,
    format_missing_ids,
    get_readable_log_path,
)
from cli_anything.manga_translator.utils.manga_backend import (
    PersistentBackendWorker,
    deep_merge_dict,
    find_gemlatch_binary,
    find_repo_root,
    run_backend_stage,
)

EXPORT_PRESETS: dict[str, dict[str, Any]] = {
    "chinese_png": {
        "name": "chinese_png",
        "description": "Save rendered PNG files to <source_dir>/Chinese/.",
        "save_to_chinese_dir": True,
        "output_format": "png",
        "inpaint_only": False,
    },
    "chinese_original": {
        "name": "chinese_original",
        "description": "Save rendered images in original extension to <source_dir>/Chinese/.",
        "save_to_chinese_dir": True,
        "output_format": None,
        "inpaint_only": False,
    },
    "custom_png": {
        "name": "custom_png",
        "description": "Save rendered PNG files to an explicit --output-dir.",
        "save_to_chinese_dir": False,
        "output_format": "png",
        "inpaint_only": False,
    },
    "custom_webp": {
        "name": "custom_webp",
        "description": "Save rendered WebP files to an explicit --output-dir.",
        "save_to_chinese_dir": False,
        "output_format": "webp",
        "inpaint_only": False,
    },
    "inpaint_only": {
        "name": "inpaint_only",
        "description": "Erase text into manga_translator_work/inpainted/ without rendering text.",
        "save_to_chinese_dir": False,
        "output_format": None,
        "inpaint_only": True,
    },
}


def _select_image_paths(project: dict[str, Any], pages_spec: Optional[str]) -> tuple[list[int], list[str]]:
    pages = project.get("pages") or []
    indices = parse_pages_spec(pages_spec, len(pages))
    return indices, [str(pages[idx]["image_path"]) for idx in indices]


def _sync_stage_items_into_project(project: dict[str, Any], indices: list[int], report: dict[str, Any]) -> None:
    pages = project.get("pages") or []
    items = report.get("items") or []
    for pos, idx in enumerate(indices):
        if pos >= len(items) or not (0 <= idx < len(pages)):
            continue
        item = items[pos]
        if item.get("json_path"):
            pages[idx]["json_path"] = item["json_path"]
        if item.get("inpainted_path"):
            pages[idx]["inpainted_path"] = item["inpainted_path"]
        if item.get("output_path"):
            pages[idx]["output_path"] = item["output_path"]
    refresh_project_pages(project)


def run_extract(
    project: dict[str, Any],
    *,
    pages_spec: Optional[str] = None,
    config_overrides: Optional[dict[str, Any]] = None,
    overwrite: bool = True,
    timeout_sec: int = 3600,
) -> dict[str, Any]:
    """Run ``MangaTranslator`` template+save_text extraction for selected project pages."""
    indices, image_paths = _select_image_paths(project, pages_spec)
    merged_cfg = deep_merge_dict(project.get("config_overrides") or {}, config_overrides or {})
    report = run_backend_stage(
        "extract",
        image_paths,
        config_overrides=merged_cfg,
        overwrite=overwrite,
        timeout_sec=timeout_sec,
    )
    _sync_stage_items_into_project(project, indices, report)
    return report


def run_inpaint(
    project: dict[str, Any],
    *,
    pages_spec: Optional[str] = None,
    config_overrides: Optional[dict[str, Any]] = None,
    overwrite: bool = True,
    timeout_sec: int = 3600,
) -> dict[str, Any]:
    """Run fast mask-reuse inpainting (or full ``inpaint_only``) for selected pages."""
    indices, image_paths = _select_image_paths(project, pages_spec)
    merged_cfg = deep_merge_dict(project.get("config_overrides") or {}, config_overrides or {})
    report = run_backend_stage(
        "inpaint",
        image_paths,
        config_overrides=merged_cfg,
        overwrite=overwrite,
        timeout_sec=timeout_sec,
    )
    _sync_stage_items_into_project(project, indices, report)
    return report


def render(
    project: dict[str, Any],
    *,
    preset: str = "chinese_png",
    output_dir: Optional[str] = None,
    output_format: Optional[str] = None,
    save_to_chinese_dir: Optional[bool] = None,
    pages_spec: Optional[str] = None,
    config_overrides: Optional[dict[str, Any]] = None,
    overwrite: bool = True,
    timeout_sec: int = 3600,
) -> dict[str, Any]:
    """Render translated pages via ``load_text`` mode (or inpaint-only preset)."""
    if preset not in EXPORT_PRESETS:
        raise ValueError(
            f"Unknown export preset '{preset}'. Available: {', '.join(sorted(EXPORT_PRESETS))}"
        )
    preset_cfg = EXPORT_PRESETS[preset]
    if preset_cfg.get("inpaint_only"):
        return run_inpaint(
            project,
            pages_spec=pages_spec,
            config_overrides=config_overrides,
            overwrite=overwrite,
            timeout_sec=timeout_sec,
        )

    indices, image_paths = _select_image_paths(project, pages_spec)
    merged_cfg = deep_merge_dict(project.get("config_overrides") or {}, config_overrides or {})
    effective_chinese = save_to_chinese_dir if save_to_chinese_dir is not None else preset_cfg["save_to_chinese_dir"]
    if output_dir and save_to_chinese_dir is None:
        effective_chinese = False
    effective_format = output_format if output_format is not None else preset_cfg["output_format"]

    report = run_backend_stage(
        "render",
        image_paths,
        config_overrides=merged_cfg,
        output_dir=output_dir,
        save_to_chinese_dir=effective_chinese,
        overwrite=overwrite,
        output_format=effective_format,
        timeout_sec=timeout_sec,
    )
    _sync_stage_items_into_project(project, indices, report)
    return report


def _page_has_json_and_regions(page: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    image_path = str(page.get("image_path") or "")
    jp = Path(page["json_path"]) if page.get("json_path") else get_work_json_path(image_path)
    if not jp.is_file():
        return False, []
    try:
        root = json.loads(jp.read_text(encoding="utf-8"))
    except Exception:
        return False, []
    if not isinstance(root, dict) or not root:
        return False, []
    entry = root[next(iter(root.keys()))]
    if isinstance(entry, list):
        regions = entry
    elif isinstance(entry, dict):
        regions = entry.get("regions") or []
    else:
        regions = []
    if not isinstance(regions, list):
        regions = []
    return True, [r for r in regions if isinstance(r, dict)]


def _page_needs_translation(regions: list[dict[str, Any]]) -> bool:
    from cli_anything.manga_translator.core.manifest import is_punctuation_only

    for reg in regions:
        src = str(reg.get("text") or "").strip()
        if not src or is_punctuation_only(src):
            continue
        if not str(reg.get("translation") or "").strip():
            return True
    return False


def _expected_render_output_path(
    image_path: str,
    preset_cfg: dict[str, Any],
    output_dir: Optional[str],
    save_to_chinese_dir: Optional[bool],
    output_format: Optional[str],
) -> Path:
    img = Path(image_path).expanduser().resolve()
    ext = (output_format or preset_cfg.get("output_format") or img.suffix.lstrip(".") or "png").lstrip(".")
    eff_chinese = save_to_chinese_dir if save_to_chinese_dir is not None else bool(preset_cfg.get("save_to_chinese_dir"))
    if output_dir and save_to_chinese_dir is None:
        eff_chinese = False
    if output_dir:
        out_dir = Path(output_dir).expanduser().resolve()
    elif eff_chinese:
        out_dir = img.parent / "Chinese"
    else:
        out_dir = img.parent / "manga_translator_work" / "rendered"
    return out_dir / f"{img.stem}.{ext}"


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
) -> dict[str, Any]:
    """Run page-level concurrent Extract <-> Translate <-> Render pipeline."""
    norm_via = str(via or "gemlatch").strip().lower()
    if norm_via not in {"gemlatch", "cdp", "api"}:
        raise ValueError(f"Unsupported concurrent pipeline mode '{via}'. Expected gemlatch, cdp, or api.")

    api_settings: Any = None
    if norm_via == "api":
        from cli_anything.manga_translator.core.api_translator import (
            ApiTranslateError,
            build_api_prompts,
            call_api_translate,
            resolve_api_runtime_settings,
        )

        merged_api_overrides = deep_merge_dict(
            project.get("config_overrides") if isinstance(project.get("config_overrides"), dict) else {},
            config_overrides or {},
        )
        api_settings = resolve_api_runtime_settings(
            provider=api_provider,
            model=api_model,
            base_url=api_base,
            config_overrides=merged_api_overrides or None,
        )
        if api_call_fn is None and not api_settings.candidates:
            raise ApiTranslateError(
                f"No API key configured for provider '{api_settings.provider}'. "
                "Configure your API key in .env / config/config.json or pass --api-provider.",
                error="api_config_error",
                exit_code=2,
            )
        binary = ""
        _api_caller = api_call_fn or call_api_translate

        def _invoke_api_adapter(_bin: str, _task_text: str, **kwargs: Any) -> dict[str, Any]:
            sys_p = str(kwargs.pop("_api_system_prompt", "") or "")
            usr_p = str(kwargs.pop("_api_user_prompt", "") or _task_text)
            ctx_turns = kwargs.pop("_api_context_turns", None)
            attach = kwargs.get("attach_files")
            t_sec = int(kwargs.get("timeout_sec") or gemlatch_timeout_sec or 180)
            try:
                return _api_caller(
                    sys_p,
                    usr_p,
                    settings=api_settings,
                    attach_files=attach,
                    timeout_sec=t_sec,
                    context_turns=ctx_turns,
                )
            except ApiTranslateError as exc:
                is_fatal = exc.error in {"api_config_error", "api_auth_error"}
                raise GemlatchError(
                    str(exc),
                    exit_code=10 if is_fatal else (15 if exc.error == "api_rate_limited" else 2),
                    error=exc.error,
                    details={"refusal": exc.refusal, **exc.details},
                ) from exc

        invoke_fn = _invoke_api_adapter
    elif norm_via == "cdp":
        from cli_anything.manga_translator.core.web_cdp_translator import (
            WebCdpError,
            check_cdp_health,
            invoke_web_cdp,
        )

        if invoke_gemlatch_fn is None:
            cdp_health = check_cdp_health(cdp_port=cdp_port, cdp_url=cdp_url, site=cdp_site)
            if not cdp_health.get("ok"):
                raise GemlatchError(
                    f"CDP endpoint not reachable at {cdp_health.get('url')}. "
                    f"Start Chromium/Edge with --remote-debugging-port={cdp_port}.",
                    exit_code=12,
                    error="cdp_unreachable",
                    details=cdp_health,
                )
        binary = ""
        _cdp_caller = invoke_gemlatch_fn or invoke_web_cdp

        def _invoke_cdp_adapter(_bin: str, _task_text: str, **kwargs: Any) -> dict[str, Any]:
            try:
                return _cdp_caller(
                    _task_text,
                    cdp_port=int(kwargs.get("cdp_port") or cdp_port),
                    cdp_url=cdp_url,
                    cdp_site=cdp_site,
                    attach_files=kwargs.get("attach_files"),
                    timeout_sec=int(kwargs.get("timeout_sec") or gemlatch_timeout_sec or 240),
                    continue_chat=bool(kwargs.get("continue_chat", False)),
                    delete_old_chat_url=kwargs.get("delete_old_chat_url"),
                )
            except WebCdpError as exc:
                raise GemlatchError(
                    str(exc),
                    exit_code=exc.exit_code,
                    error=exc.error,
                    details=exc.details,
                ) from exc

        invoke_fn = _invoke_cdp_adapter
    else:
        health = check_gemlatch_health(port=port)
        if not health.get("ok"):
            raise GemlatchError(
                f"GemLatch gateway unavailable at http://127.0.0.1:{port}/health "
                f"({health.get('error')}: {health.get('detail', '')}).",
                exit_code=10,
                error="gateway_unreachable",
                details=health,
            )
        binary = find_gemlatch_binary(gemlatch_bin)
        invoke_fn = invoke_gemlatch_fn or _invoke_gemlatch
    worker_cls = worker_factory or PersistentBackendWorker

    if preset not in EXPORT_PRESETS:
        raise ValueError(
            f"Unknown export preset '{preset}'. Available: {', '.join(sorted(EXPORT_PRESETS))}"
        )
    preset_cfg = EXPORT_PRESETS[preset]
    effective_chinese = preset_cfg["save_to_chinese_dir"]
    if output_dir:
        effective_chinese = False
    effective_format = preset_cfg["output_format"]

    refresh_project_pages(project)
    pages = project.get("pages") or []
    selected_indices = parse_pages_spec(pages_spec, len(pages))
    total_pages = len(selected_indices)
    merged_cfg = deep_merge_dict(project.get("config_overrides") or {}, config_overrides or {})

    repo_root: Optional[Path] = None
    try:
        repo_root = find_repo_root()
    except Exception:
        repo_root = None
    prompt_instructions = load_prompt_instructions(prompt_file, repo_root=repo_root)
    resolved_prompt = resolve_default_prompt_file(prompt_file, repo_root=repo_root)
    cfg_lb_enabled, cfg_lb_prompt = _load_semantic_linebreak_config(repo_root)
    use_semantic_lb = cfg_lb_enabled if semantic_linebreak is None else bool(semantic_linebreak)
    lb_instructions = cfg_lb_prompt if use_semantic_lb else ""
    extra_glossary = project.get("glossary") if isinstance(project.get("glossary"), dict) else {}
    use_extract_glossary = (
        load_extract_glossary_default(repo_root) if extract_glossary is None else bool(extract_glossary)
    )
    session_glossary = SessionGlossary()
    session_glossary.load_initial(glossary_file, repo_root=repo_root, extra_flat=extra_glossary)
    session_t0 = time.monotonic()
    extracted_terms_count = 0
    saved_glossary_path = ""
    log_path = create_gemlatch_log_path("cli_pipeline", repo_root=repo_root)
    readable_log_file = str(get_readable_log_path(log_path)) if log_path else ""
    worker_log_file = ""
    append_gemlatch_log(
        log_path,
        {
            "event": "session_start",
            "via": norm_via,
            "concurrent": True,
            "total_pages": total_pages,
            "target_lang": target_lang,
            "prompt_file": resolved_prompt,
            "prompt_chars": len(prompt_instructions),
            "semantic_linebreak": use_semantic_lb,
            "multimodal": bool(multimodal),
            "delete_old_chat": bool(delete_old_chat),
            "max_retries": int(max_retries),
            "prompt_refresh_every": int(prompt_refresh_every),
            "preset": preset,
            "config_snapshot": build_config_snapshot(repo_root=repo_root, engine_config=merged_cfg or None),
        },
    )

    project_lock = threading.Lock()
    stop_event = threading.Event()
    fatal_error: list[BaseException] = []
    stage_elapsed_ms: dict[str, float] = {
        "extract": 0.0,
        "translate": 0.0,
        "inpaint": 0.0,
        "render": 0.0,
        "qa": 0.0,
    }

    def _add_stage_ms(stage_name: str, ms: float) -> None:
        with project_lock:
            stage_elapsed_ms[stage_name] = stage_elapsed_ms.get(stage_name, 0.0) + float(ms)

    def _extract_reply_meta(rep: Any) -> dict[str, Any]:
        if not isinstance(rep, dict):
            return {}
        out: dict[str, Any] = {}
        for k in ("provider", "model", "slot", "usage", "slot_attempts", "delete_old_chat_ok"):
            if k in rep and rep[k] is not None:
                out[k] = rep[k]
        return out

    effective_ctx_size = (
        load_context_size_default(repo_root) if context_size is None else max(0, int(context_size))
    )
    cache_hits = 0
    extracted_pages = 0
    translated_pages = 0
    rendered_pages = 0
    rendered_paths: list[str] = []
    skipped_pages: list[dict[str, Any]] = []
    failed_pages: list[dict[str, Any]] = []

    to_extract: list[int] = []
    translate_queue: queue.Queue[Optional[int]] = queue.Queue()
    render_queue: queue.Queue[Optional[int]] = queue.Queue()
    skip_inpaint_pages: set[int] = set()
    initial_page_states: dict[str, str] = {}

    for pidx in selected_indices:
        page = pages[pidx]
        has_json, regions = _page_has_json_and_regions(page)
        if not has_json:
            to_extract.append(pidx)
            initial_page_states[str(pidx)] = "extract"
        elif _page_needs_translation(regions):
            if not regions:
                skip_inpaint_pages.add(pidx)
            translate_queue.put(pidx)
            initial_page_states[str(pidx)] = "translate_only"
        else:
            if not regions:
                skip_inpaint_pages.add(pidx)
            out_path = _expected_render_output_path(
                str(page.get("image_path") or ""),
                preset_cfg,
                output_dir,
                effective_chinese,
                effective_format,
            )
            if (
                not no_render and (overwrite or not out_path.is_file())
            ) or (inpaint and regions and not page.get("inpainted_path")):
                render_queue.put(pidx)
                initial_page_states[str(pidx)] = "render_only"
            else:
                initial_page_states[str(pidx)] = "skip"

    append_gemlatch_log(
        log_path,
        {
            "event": "initial_scan",
            "total_pages": total_pages,
            "to_extract": list(to_extract),
            "page_states": initial_page_states,
        },
    )

    def _apply_page_patch(pidx: int, page_patch_map: dict[int, Any]) -> None:
        merged_p: dict[str, Any] = {"dedup": {}, "pages": {pidx: page_patch_map}}
        with project_lock:
            if page_patch_map:
                apply_translations(project, merged_p, keep_original_txt=False, postprocess=True)

    def _translate_single_page_fallback(
        fpidx: int,
        orig_rows: list[tuple[int, str]],
        orig_line_counts: dict[int, int],
        existing_page_patch: dict[int, Any],
        active_chat_url_ref: list[Optional[str]],
        real_send_count_ref: list[int],
    ) -> tuple[bool, dict[int, Any], bool]:
        """Retry one page individually with fresh chat + guidelines up to max_retries times."""
        nonlocal extracted_terms_count
        page_patch_map: dict[int, Any] = dict(existing_page_patch)
        page_batch = {
            "dedup_entries": {},
            "pages": {fpidx: orig_rows},
            "dedup_line_counts": None,
            "page_line_counts": {fpidx: orig_line_counts} if use_semantic_lb else None,
            "expected_dedup_ids": [],
            "expected_page_regions": [[fpidx, rid] for rid, _ in orig_rows],
            "region_count": len(orig_rows),
            "tsv": format_compact_tsv(
                {},
                {fpidx: orig_rows},
                page_line_counts={fpidx: orig_line_counts} if use_semantic_lb else None,
            ),
        }
        attempts = max(1, int(max_retries))
        last_refusal = False
        for attempt in range(1, attempts + 1):
            if stop_event.is_set():
                return False, page_patch_map, last_refusal
            missing_info = find_missing_entries(page_batch, {"dedup": {}, "pages": {fpidx: page_patch_map}})
            if missing_info["missing_count"] == 0:
                return True, page_patch_map, last_refusal
            f_sub = _build_subset_batch(page_batch, missing_info) if attempt > 1 else page_batch
            retry_glossary = session_glossary.match_for_texts([t for _rid, t in orig_rows])
            retry_kwargs: dict[str, Any] = {
                "port": port,
                "cdp_port": cdp_port,
                "timeout_sec": gemlatch_timeout_sec,
                "continue_chat": False,
                "mention": mention,
                "web_model": web_model,
                "ui_mode": ui_mode,
                "attach_files": None,
            }
            ctx_pages_fb: list[Any] = []
            ctx_block_fb = ""
            if norm_via == "api":
                if effective_ctx_size > 0:
                    with project_lock:
                        ctx_turns = build_prev_context_turns(project, fpidx, context_size=effective_ctx_size)
                else:
                    ctx_turns = []
                ctx_pages_fb = [t.get("page") for t in ctx_turns if isinstance(t, dict)]
                sys_p, usr_p = build_api_prompts(
                    f_sub,
                    target_lang=target_lang,
                    prompt_instructions=prompt_instructions,
                    glossary=retry_glossary,
                    batch_index=fpidx + 1,
                    total_batches=total_pages,
                    is_retry=True,
                    line_break_instructions=lb_instructions,
                    multimodal=False,
                    extract_glossary=use_extract_glossary,
                )
                retry_task = usr_p
                retry_kwargs["_api_system_prompt"] = sys_p
                retry_kwargs["_api_user_prompt"] = usr_p
                retry_kwargs["_api_context_turns"] = ctx_turns or None
            else:
                retry_task = _build_task_prompt(
                    f_sub,
                    target_lang=target_lang,
                    prompt_instructions=prompt_instructions,
                    glossary=retry_glossary,
                    batch_index=fpidx + 1,
                    total_batches=total_pages,
                    is_retry=True,
                    include_guidelines=True,
                    line_break_instructions=lb_instructions,
                    multimodal=False,
                    extract_glossary=use_extract_glossary,
                )
                if fpidx > 0 and effective_ctx_size > 0:
                    with project_lock:
                        ctx_turns = build_prev_context_turns(project, fpidx, context_size=effective_ctx_size)
                    ctx_pages_fb = [t.get("page") for t in ctx_turns if isinstance(t, dict)]
                    ctx_block_fb = format_prev_context_block(ctx_turns)
                    if ctx_block_fb:
                        retry_task = f"{ctx_block_fb}\n\n{retry_task}"
            real_send_count_ref[0] += 1
            old_url = active_chat_url_ref[0]
            if (invoke_fn is _invoke_gemlatch or norm_via == "cdp") and delete_old_chat and old_url:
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
            if norm_via == "api":
                req_log_fb["system_prompt"] = retry_kwargs.get("_api_system_prompt")
            append_gemlatch_log(log_path, req_log_fb)
            fb_t0 = time.monotonic()
            try:
                retry_report = invoke_fn(binary, retry_task, **retry_kwargs)
                if isinstance(retry_report, dict) and retry_report.get("chat_url"):
                    active_chat_url_ref[0] = str(retry_report["chat_url"])
            except GemlatchError as exc:
                fb_elapsed_ms = round((time.monotonic() - fb_t0) * 1000.0, 2)
                _add_stage_ms("translate", fb_elapsed_ms)
                append_gemlatch_log(
                    log_path,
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
                        "delete_old_chat_ok": exc.details.get("delete_old_chat_ok") if isinstance(exc.details, dict) else None,
                        "traceback": traceback.format_exc(),
                    },
                )
                if isinstance(exc.details, dict):
                    rep = exc.details.get("report")
                    if isinstance(rep, dict) and rep.get("chat_url"):
                        active_chat_url_ref[0] = str(rep["chat_url"])
                if exc.exit_code in _HARD_FATAL_EXIT_CODES or not skip_on_refusal:
                    fatal_error.append(exc)
                    stop_event.set()
                    return False, page_patch_map, last_refusal
                last_refusal = last_refusal or _is_moderation_refusal(str(exc)) or _is_moderation_refusal(exc.details)
                continue
            fb_elapsed_ms = round((time.monotonic() - fb_t0) * 1000.0, 2)
            _add_stage_ms("translate", fb_elapsed_ms)
            fb_terms: list[dict[str, Any]] = []
            if use_extract_glossary:
                fb_terms = parse_new_terms_block(retry_report)
                extracted_terms_count += session_glossary.merge_terms(fb_terms)
            retry_block = extract_translation_block(retry_report)
            retry_refusal = (not retry_block) and _is_moderation_refusal(retry_report)
            fb_raw_reply = str(retry_report.get("summary") or "") if isinstance(retry_report, dict) else ""
            if retry_refusal:
                last_refusal = True
                append_gemlatch_log(
                    log_path,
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
                        **_extract_reply_meta(retry_report),
                    },
                )
                continue
            retry_patch = parse_patch_text(retry_block) if retry_block else {"dedup": {}, "pages": {}}
            page_patch_map.update((retry_patch.get("pages") or {}).get(fpidx) or {})
            missing_info = find_missing_entries(page_batch, {"dedup": {}, "pages": {fpidx: page_patch_map}})
            append_gemlatch_log(
                log_path,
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
                    **_extract_reply_meta(retry_report),
                },
            )
            if missing_info["missing_count"] == 0:
                return True, page_patch_map, last_refusal

        missing_info = find_missing_entries(page_batch, {"dedup": {}, "pages": {fpidx: page_patch_map}})
        return missing_info["missing_count"] == 0, page_patch_map, last_refusal

    def _gemlatch_worker() -> None:
        nonlocal cache_hits, translated_pages, extracted_terms_count, saved_glossary_path
        real_send_count_ref = [0]
        active_chat_url_ref: list[Optional[str]] = [None]
        pages_per_batch = max(1, int(batch_pages))
        try:
            while not stop_event.is_set():
                first_item = translate_queue.get()
                if first_item is None:
                    break
                pulled: list[int] = [first_item]
                queue_exhausted = False
                idle_since = time.monotonic()
                idle_flush_sec = 1.5
                while len(pulled) < pages_per_batch and not stop_event.is_set():
                    try:
                        nxt = translate_queue.get(timeout=0.05)
                    except queue.Empty:
                        if time.monotonic() - idle_since >= idle_flush_sec:
                            break
                        continue
                    idle_since = time.monotonic()
                    if nxt is None:
                        queue_exhausted = True
                        break
                    pulled.append(nxt)

                if stop_event.is_set():
                    break

                # Separate non-translatable pages first so they don't consume batch slots.
                candidate_pages: list[int] = []
                for pidx in pulled:
                    with project_lock:
                        page = pages[pidx]
                        has_json, regions = _page_has_json_and_regions(page)
                        if not has_json:
                            failed_pages.append({"page": pidx, "reason": "missing_translations_json"})
                            continue
                        if not regions:
                            skip_inpaint_pages.add(pidx)
                            render_queue.put(pidx)
                            continue
                        manifest = export_manifest(
                            project,
                            pages_spec=str(pidx),
                            untranslated_only=True,
                            dedup=False,
                            skip_punct=True,
                        )
                    page_entries = (manifest.get("entries") or {}).get("pages") or {}
                    raw_rows = page_entries.get(str(pidx)) or []
                    if not raw_rows:
                        translated_pages += 1
                        render_queue.put(pidx)
                        continue
                    candidate_pages.append(pidx)

                if not candidate_pages:
                    if queue_exhausted:
                        break
                    continue

                # Incremental cache filtering per page.
                page_rows_map: dict[int, list[tuple[int, str]]] = {}
                page_line_counts_map: dict[int, dict[int, int]] = {}
                cached_patches_map: dict[int, dict[int, Any]] = {}
                uncached_pages_map: dict[int, list[tuple[int, str]]] = {}
                uncached_line_counts_map: dict[int, dict[int, int]] = {}
                active_pages: list[int] = []

                for pidx in candidate_pages:
                    with project_lock:
                        manifest = export_manifest(
                            project,
                            pages_spec=str(pidx),
                            untranslated_only=True,
                            dedup=False,
                            skip_punct=True,
                        )
                    raw_rows = ((manifest.get("entries") or {}).get("pages") or {}).get(str(pidx)) or []
                    rows_tuples = [(int(r["id"]), str(r["text"])) for r in raw_rows]
                    lc_map = {int(r["id"]): max(1, int(r.get("lines") or 1)) for r in raw_rows}
                    page_rows_map[pidx] = rows_tuples
                    page_line_counts_map[pidx] = lc_map

                    p_cached: dict[int, Any] = {}
                    p_uncached: list[tuple[int, str]] = []
                    p_ulc: dict[int, int] = {}
                    for rid, src in rows_tuples:
                        p_uncached.append((rid, src))
                        p_ulc[rid] = lc_map[rid]
                    if p_uncached:
                        with project_lock:
                            _hj, _regs = _page_has_json_and_regions(pages[pidx])
                        if _hj and _regs:
                            order = order_regions_for_reading(
                                _regs,
                                image_path=pages[pidx].get("image_path"),
                            )
                            rank = {rid: pos for pos, rid in enumerate(order)}
                            p_uncached.sort(key=lambda item: rank.get(item[0], len(rank) + item[0]))
                            p_ulc = {rid: p_ulc[rid] for rid, _s in p_uncached}
                    cached_patches_map[pidx] = p_cached
                    if not p_uncached:
                        _apply_page_patch(pidx, p_cached)
                        translated_pages += 1
                        render_queue.put(pidx)
                    else:
                        active_pages.append(pidx)
                        uncached_pages_map[pidx] = p_uncached
                        uncached_line_counts_map[pidx] = p_ulc

                if not active_pages:
                    if queue_exhausted:
                        break
                    continue

                gemlatch_patch: dict[str, Any] = {"dedup": {}, "pages": {}}
                batch_refusal = False
                expected_page_regions = [
                    [pidx, rid]
                    for pidx in active_pages
                    for rid, _ in uncached_pages_map[pidx]
                ]
                batch_obj = {
                    "dedup_entries": {},
                    "pages": uncached_pages_map,
                    "dedup_line_counts": None,
                    "page_line_counts": uncached_line_counts_map if use_semantic_lb else None,
                    "expected_dedup_ids": [],
                    "expected_page_regions": expected_page_regions,
                    "region_count": len(expected_page_regions),
                    "tsv": format_compact_tsv(
                        {},
                        uncached_pages_map,
                        page_line_counts=uncached_line_counts_map if use_semantic_lb else None,
                    ),
                }

                real_send_count_ref[0] += 1
                real_send_count = real_send_count_ref[0]
                refresh_interval = max(0, int(prompt_refresh_every))
                continue_chat = (real_send_count > 1) if norm_via == "gemlatch" else False
                include_guidelines = (
                    (not continue_chat)
                    or (refresh_interval > 0 and (real_send_count - 1) % refresh_interval == 0)
                )
                batch_texts = [
                    str(t or "")
                    for rows in uncached_pages_map.values()
                    for _rid, t in rows
                ]
                batch_glossary = session_glossary.match_for_texts(batch_texts)
                api_extra_kwargs: dict[str, Any] = {}
                batch_ctx_pages: list[Any] = []
                batch_ctx_block = ""
                if norm_via == "api":
                    include_guidelines = True
                    if effective_ctx_size > 0:
                        with project_lock:
                            ctx_turns = build_prev_context_turns(project, min(active_pages), context_size=effective_ctx_size)
                    else:
                        ctx_turns = []
                    batch_ctx_pages = [t.get("page") for t in ctx_turns if isinstance(t, dict)]
                    sys_p, usr_p = build_api_prompts(
                        batch_obj,
                        target_lang=target_lang,
                        prompt_instructions=prompt_instructions,
                        glossary=batch_glossary,
                        batch_index=active_pages[0] + 1,
                        total_batches=total_pages,
                        is_retry=False,
                        line_break_instructions=lb_instructions,
                        multimodal=bool(multimodal),
                        extract_glossary=use_extract_glossary,
                    )
                    task_text = usr_p
                    api_extra_kwargs["_api_system_prompt"] = sys_p
                    api_extra_kwargs["_api_user_prompt"] = usr_p
                    api_extra_kwargs["_api_context_turns"] = ctx_turns or None
                else:
                    task_text = _build_task_prompt(
                        batch_obj,
                        target_lang=target_lang,
                        prompt_instructions=prompt_instructions,
                        glossary=batch_glossary,
                        batch_index=active_pages[0] + 1,
                        total_batches=total_pages,
                        is_retry=False,
                        include_guidelines=include_guidelines,
                        line_break_instructions=lb_instructions,
                        multimodal=bool(multimodal),
                        extract_glossary=use_extract_glossary,
                    )
                    if (not continue_chat) and min(active_pages) > 0 and effective_ctx_size > 0:
                        with project_lock:
                            ctx_turns = build_prev_context_turns(project, min(active_pages), context_size=effective_ctx_size)
                        batch_ctx_pages = [t.get("page") for t in ctx_turns if isinstance(t, dict)]
                        batch_ctx_block = format_prev_context_block(ctx_turns)
                        if batch_ctx_block:
                            task_text = f"{batch_ctx_block}\n\n{task_text}"
                with tempfile.TemporaryDirectory(prefix=f"mt_mm_b{active_pages[0]}_") as mm_dir:
                    attachments = (
                        _prepare_batch_attachments(
                            project, batch_obj, Path(mm_dir), max_size=multimodal_max_size
                        )
                        if multimodal
                        else []
                    )
                    call_kwargs: dict[str, Any] = {
                        "port": port,
                        "cdp_port": cdp_port,
                        "timeout_sec": gemlatch_timeout_sec,
                        "continue_chat": continue_chat,
                        "mention": mention,
                        "web_model": web_model,
                        "ui_mode": ui_mode,
                        "attach_files": attachments or None,
                        **api_extra_kwargs,
                    }
                    req_log_main: dict[str, Any] = {
                        "event": "page_translate_request",
                        "page": active_pages[0],
                        "pages": active_pages,
                        "attempt": 0,
                        "region_count": len(expected_page_regions),
                        "continue_chat": bool(continue_chat),
                        "include_guidelines": bool(include_guidelines),
                        "prompt_chars": len(task_text),
                        "prompt": task_text,
                        "context_pages": batch_ctx_pages,
                        "previous_context": batch_ctx_block,
                        "matched_glossary": batch_glossary,
                        "attachments": len(attachments),
                    }
                    if norm_via == "api":
                        req_log_main["system_prompt"] = api_extra_kwargs.get("_api_system_prompt")
                    append_gemlatch_log(log_path, req_log_main)
                    tr_t0 = time.monotonic()
                    try:
                        report = invoke_fn(binary, task_text, **call_kwargs)
                        if isinstance(report, dict) and report.get("chat_url"):
                            active_chat_url_ref[0] = str(report["chat_url"])
                    except GemlatchError as exc:
                        tr_elapsed_ms = round((time.monotonic() - tr_t0) * 1000.0, 2)
                        _add_stage_ms("translate", tr_elapsed_ms)
                        append_gemlatch_log(
                            log_path,
                            {
                                "event": "page_translate_error",
                                "page": active_pages[0],
                                "pages": active_pages,
                                "attempt": 0,
                                "exit_code": exc.exit_code,
                                "error": exc.error,
                                "message": str(exc)[:500],
                                "elapsed_ms": tr_elapsed_ms,
                                "details": exc.details,
                                "delete_old_chat_ok": exc.details.get("delete_old_chat_ok") if isinstance(exc.details, dict) else None,
                                "traceback": traceback.format_exc(),
                            },
                        )
                        if isinstance(exc.details, dict):
                            rep = exc.details.get("report")
                            if isinstance(rep, dict) and rep.get("chat_url"):
                                active_chat_url_ref[0] = str(rep["chat_url"])
                        if exc.exit_code in _HARD_FATAL_EXIT_CODES or not skip_on_refusal:
                            fatal_error.append(exc)
                            stop_event.set()
                            break
                        batch_refusal = batch_refusal or _is_moderation_refusal(str(exc)) or _is_moderation_refusal(exc.details)
                        report = {"summary": str(exc)}
                    tr_elapsed_ms = round((time.monotonic() - tr_t0) * 1000.0, 2)
                    _add_stage_ms("translate", tr_elapsed_ms)

                main_terms: list[dict[str, Any]] = []
                if use_extract_glossary:
                    main_terms = parse_new_terms_block(report)
                    extracted_terms_count += session_glossary.merge_terms(main_terms)
                block = extract_translation_block(report)
                page_patch = parse_patch_text(block) if block else {"dedup": {}, "pages": {}}
                _merge_patch(gemlatch_patch, page_patch)
                last_refusal = batch_refusal or ((not block) and _is_moderation_refusal(report))
                last_tool_error = (not block) and _is_transient_tool_error(report)
                missing_info = find_missing_entries(batch_obj, gemlatch_patch)
                main_raw_reply = str(report.get("summary") or "") if isinstance(report, dict) else ""
                append_gemlatch_log(
                    log_path,
                    {
                        "event": "page_translate_response",
                        "page": active_pages[0],
                        "pages": active_pages,
                        "attempt": 0,
                        "elapsed_ms": tr_elapsed_ms,
                        "has_block": bool(block),
                        "missing_count": missing_info["missing_count"],
                        "missing_ids": format_missing_ids(missing_info),
                        "refusal": last_refusal,
                        "tool_error": last_tool_error,
                        "chat_url": report.get("chat_url") if isinstance(report, dict) else None,
                        "reply_excerpt": main_raw_reply[:600],
                        "raw_reply": main_raw_reply,
                        "extracted_tsv": block or "",
                        "translations": build_translation_pairs(batch_obj, page_patch),
                        "extracted_terms": main_terms,
                        **_extract_reply_meta(report),
                    },
                )

                # Identify pages already 100% translated vs pages needing fallback/retry.
                missing_by_page: dict[int, list[int]] = {p: [] for p in active_pages}
                for pair in missing_info.get("missing_regions") or []:
                    missing_by_page.setdefault(int(pair[0]), []).append(int(pair[1]))

                done_pages = [p for p in active_pages if not missing_by_page.get(p)]
                fallback_pages = [p for p in active_pages if missing_by_page.get(p)]

                # On first batch-level refusal OR transient MCP/tool error (e.g. DEADLINE_EXCEEDED,
                # maximum number of tool calls, get_pending_task) for a multi-page batch, open a
                # fresh chat with full guidelines + previous pages context and retry the WHOLE batch
                # once before degrading to single-page retries.
                if (
                    fallback_pages
                    and len(active_pages) > 1
                    and (last_refusal or last_tool_error)
                    and not stop_event.is_set()
                ):
                    br_stage = (
                        "batch_tool_error_retry"
                        if (last_tool_error and not last_refusal)
                        else "batch_refusal_retry"
                    )
                    real_send_count_ref[0] += 1
                    retry_batch_obj = batch_obj
                    retry_texts = [
                        str(t or "")
                        for rows in uncached_pages_map.values()
                        for _rid, t in rows
                    ]
                    retry_batch_glossary = session_glossary.match_for_texts(retry_texts)
                    batch_retry_kwargs: dict[str, Any] = {
                        "port": port,
                        "cdp_port": cdp_port,
                        "timeout_sec": gemlatch_timeout_sec,
                        "continue_chat": False,
                        "mention": mention,
                        "web_model": web_model,
                        "ui_mode": ui_mode,
                        "attach_files": None,
                    }
                    br_ctx_pages: list[Any] = []
                    br_ctx_block = ""
                    if norm_via == "api":
                        if effective_ctx_size > 0:
                            with project_lock:
                                ctx_turns = build_prev_context_turns(project, min(active_pages), context_size=effective_ctx_size)
                        else:
                            ctx_turns = []
                        br_ctx_pages = [t.get("page") for t in ctx_turns if isinstance(t, dict)]
                        sys_p, usr_p = build_api_prompts(
                            retry_batch_obj,
                            target_lang=target_lang,
                            prompt_instructions=prompt_instructions,
                            glossary=retry_batch_glossary,
                            batch_index=active_pages[0] + 1,
                            total_batches=total_pages,
                            is_retry=True,
                            line_break_instructions=lb_instructions,
                            multimodal=False,
                            extract_glossary=use_extract_glossary,
                        )
                        batch_retry_task = usr_p
                        batch_retry_kwargs["_api_system_prompt"] = sys_p
                        batch_retry_kwargs["_api_user_prompt"] = usr_p
                        batch_retry_kwargs["_api_context_turns"] = ctx_turns or None
                    else:
                        batch_retry_task = _build_task_prompt(
                            retry_batch_obj,
                            target_lang=target_lang,
                            prompt_instructions=prompt_instructions,
                            glossary=retry_batch_glossary,
                            batch_index=active_pages[0] + 1,
                            total_batches=total_pages,
                            is_retry=True,
                            include_guidelines=True,
                            line_break_instructions=lb_instructions,
                            multimodal=False,
                            extract_glossary=use_extract_glossary,
                        )
                        if min(active_pages) > 0 and effective_ctx_size > 0:
                            with project_lock:
                                ctx_turns = build_prev_context_turns(
                                    project, min(active_pages), context_size=effective_ctx_size
                                )
                            br_ctx_pages = [t.get("page") for t in ctx_turns if isinstance(t, dict)]
                            br_ctx_block = format_prev_context_block(ctx_turns)
                            if br_ctx_block:
                                batch_retry_task = f"{br_ctx_block}\n\n{batch_retry_task}"
                    if (invoke_fn is _invoke_gemlatch or norm_via == "cdp") and delete_old_chat and active_chat_url_ref[0]:
                        batch_retry_kwargs["delete_old_chat_url"] = active_chat_url_ref[0]
                    req_log_br: dict[str, Any] = {
                        "event": "page_translate_request",
                        "stage": br_stage,
                        "page": active_pages[0],
                        "pages": active_pages,
                        "attempt": 1,
                        "region_count": len(expected_page_regions),
                        "continue_chat": False,
                        "include_guidelines": True,
                        "prompt_chars": len(batch_retry_task),
                        "prompt": batch_retry_task,
                        "context_pages": br_ctx_pages,
                        "previous_context": br_ctx_block,
                        "matched_glossary": retry_batch_glossary,
                        "delete_old_chat_url": batch_retry_kwargs.get("delete_old_chat_url"),
                    }
                    if norm_via == "api":
                        req_log_br["system_prompt"] = batch_retry_kwargs.get("_api_system_prompt")
                    append_gemlatch_log(log_path, req_log_br)
                    retry_batch_refusal = False
                    br_t0 = time.monotonic()
                    try:
                        br_report = invoke_fn(binary, batch_retry_task, **batch_retry_kwargs)
                        if isinstance(br_report, dict) and br_report.get("chat_url"):
                            active_chat_url_ref[0] = str(br_report["chat_url"])
                    except GemlatchError as exc:
                        br_elapsed_ms = round((time.monotonic() - br_t0) * 1000.0, 2)
                        _add_stage_ms("translate", br_elapsed_ms)
                        append_gemlatch_log(
                            log_path,
                            {
                                "event": "page_translate_error",
                                "stage": br_stage,
                                "page": active_pages[0],
                                "pages": active_pages,
                                "attempt": 1,
                                "exit_code": exc.exit_code,
                                "error": exc.error,
                                "message": str(exc)[:500],
                                "elapsed_ms": br_elapsed_ms,
                                "details": exc.details,
                                "delete_old_chat_ok": exc.details.get("delete_old_chat_ok") if isinstance(exc.details, dict) else None,
                                "traceback": traceback.format_exc(),
                            },
                        )
                        if isinstance(exc.details, dict):
                            rep = exc.details.get("report")
                            if isinstance(rep, dict) and rep.get("chat_url"):
                                active_chat_url_ref[0] = str(rep["chat_url"])
                        if exc.exit_code in _HARD_FATAL_EXIT_CODES or not skip_on_refusal:
                            fatal_error.append(exc)
                            stop_event.set()
                            break
                        retry_batch_refusal = _is_moderation_refusal(str(exc)) or _is_moderation_refusal(exc.details)
                        br_report = {"summary": str(exc)}
                    br_elapsed_ms = round((time.monotonic() - br_t0) * 1000.0, 2)
                    _add_stage_ms("translate", br_elapsed_ms)
                    br_terms: list[dict[str, Any]] = []
                    if use_extract_glossary:
                        br_terms = parse_new_terms_block(br_report)
                        extracted_terms_count += session_glossary.merge_terms(br_terms)
                    br_block = extract_translation_block(br_report)
                    br_patch = parse_patch_text(br_block) if br_block else {"dedup": {}, "pages": {}}
                    _merge_patch(gemlatch_patch, br_patch)
                    last_refusal = retry_batch_refusal or ((not br_block) and _is_moderation_refusal(br_report))
                    missing_info = find_missing_entries(batch_obj, gemlatch_patch)
                    br_raw_reply = str(br_report.get("summary") or "") if isinstance(br_report, dict) else ""
                    append_gemlatch_log(
                        log_path,
                        {
                            "event": "page_translate_response",
                            "stage": br_stage,
                            "page": active_pages[0],
                            "pages": active_pages,
                            "attempt": 1,
                            "elapsed_ms": br_elapsed_ms,
                            "has_block": bool(br_block),
                            "missing_count": missing_info["missing_count"],
                            "missing_ids": format_missing_ids(missing_info),
                            "refusal": last_refusal,
                            "chat_url": br_report.get("chat_url") if isinstance(br_report, dict) else None,
                            "reply_excerpt": br_raw_reply[:600],
                            "raw_reply": br_raw_reply,
                            "extracted_tsv": br_block or "",
                            "translations": build_translation_pairs(retry_batch_obj, br_patch),
                            "extracted_terms": br_terms,
                            **_extract_reply_meta(br_report),
                        },
                    )
                    missing_by_page = {p: [] for p in active_pages}
                    for pair in missing_info.get("missing_regions") or []:
                        missing_by_page.setdefault(int(pair[0]), []).append(int(pair[1]))
                    done_pages = [p for p in active_pages if not missing_by_page.get(p)]
                    fallback_pages = [p for p in active_pages if missing_by_page.get(p)]

                for pidx in done_pages:
                    combined_p = dict(cached_patches_map.get(pidx) or {})
                    combined_p.update((gemlatch_patch.get("pages") or {}).get(pidx) or {})
                    _apply_page_patch(pidx, combined_p)
                    translated_pages += 1
                    render_queue.put(pidx)

                if fallback_pages:
                    if len(active_pages) > 1:
                        append_gemlatch_log(
                            log_path,
                            {
                                "event": "batch_fallback_to_single_page",
                                "batch_pages": active_pages,
                                "fallback_pages": fallback_pages,
                                "refusal": last_refusal,
                            },
                        )
                        print(
                            f"[pipeline] batch {active_pages} degraded to single-page retry for {fallback_pages}",
                            file=sys.stderr,
                        )
                        for fpidx in fallback_pages:
                            if stop_event.is_set():
                                break
                            existing_p: dict[int, Any] = {}
                            existing_p.update(cached_patches_map.get(fpidx) or {})
                            existing_p.update((gemlatch_patch.get("pages") or {}).get(fpidx) or {})
                            ok_page, final_p, page_refusal = _translate_single_page_fallback(
                                fpidx,
                                uncached_pages_map[fpidx],
                                uncached_line_counts_map[fpidx],
                                existing_p,
                                active_chat_url_ref,
                                real_send_count_ref,
                            )
                            if stop_event.is_set():
                                break
                            if any(final_p.values()):
                                _apply_page_patch(fpidx, final_p)
                            if not ok_page and skip_on_refusal and not (gemlatch_patch.get("pages") or {}).get(fpidx) and not any(
                                str((v or {}).get("translation") or "").strip() for v in final_p.values()
                            ):
                                reason = "moderation_refusal" if page_refusal or last_refusal else "no_translation_returned"
                                skipped_pages.append({"page": fpidx, "reason": reason})
                                print(
                                    f"[pipeline] page {fpidx + 1}/{total_pages} skipped (refusal/no_translation)",
                                    file=sys.stderr,
                                )
                                append_gemlatch_log(
                                    log_path,
                                    {"event": "page_skipped", "page": fpidx, "reason": reason},
                                )
                                continue
                            translated_pages += 1
                            render_queue.put(fpidx)
                    else:
                        fpidx = fallback_pages[0]
                        retry_round = 0
                        while missing_info["missing_count"] > 0 and retry_round < max(0, int(max_retries)):
                            retry_round += 1
                            subset_batch = _build_subset_batch(batch_obj, missing_info)
                            subset_texts = [
                                str(t or "")
                                for rows in (subset_batch.get("pages") or {}).values()
                                for _rid, t in rows
                            ]
                            retry_glossary = session_glossary.match_for_texts(subset_texts)
                            retry_extra_kwargs: dict[str, Any] = {}
                            r_ctx_pages: list[Any] = []
                            r_ctx_block = ""
                            if norm_via == "api":
                                retry_sys_p, retry_usr_p = build_api_prompts(
                                    subset_batch,
                                    target_lang=target_lang,
                                    prompt_instructions=prompt_instructions,
                                    glossary=retry_glossary,
                                    batch_index=fpidx + 1,
                                    total_batches=total_pages,
                                    is_retry=True,
                                    line_break_instructions=lb_instructions,
                                    multimodal=False,
                                    extract_glossary=use_extract_glossary,
                                )
                                retry_task = retry_usr_p
                                retry_extra_kwargs["_api_system_prompt"] = retry_sys_p
                                retry_extra_kwargs["_api_user_prompt"] = retry_usr_p
                                if fpidx > 0 and effective_ctx_size > 0:
                                    with project_lock:
                                        r_ctx_turns = build_prev_context_turns(
                                            project, fpidx, context_size=effective_ctx_size
                                        )
                                    r_ctx_pages = [t.get("page") for t in r_ctx_turns if isinstance(t, dict)]
                                    retry_extra_kwargs["_api_context_turns"] = r_ctx_turns
                            else:
                                retry_task = _build_task_prompt(
                                    subset_batch,
                                    target_lang=target_lang,
                                    prompt_instructions=prompt_instructions,
                                    glossary=retry_glossary,
                                    batch_index=fpidx + 1,
                                    total_batches=total_pages,
                                    is_retry=True,
                                    include_guidelines=True,
                                    line_break_instructions=lb_instructions,
                                    multimodal=False,
                                    extract_glossary=use_extract_glossary,
                                )
                                if fpidx > 0 and effective_ctx_size > 0:
                                    with project_lock:
                                        retry_ctx_turns = build_prev_context_turns(
                                            project, fpidx, context_size=effective_ctx_size
                                        )
                                    r_ctx_pages = [t.get("page") for t in retry_ctx_turns if isinstance(t, dict)]
                                    r_ctx_block = format_prev_context_block(retry_ctx_turns)
                                    if r_ctx_block:
                                        retry_task = f"{r_ctx_block}\n\n{retry_task}"
                            real_send_count_ref[0] += 1
                            retry_kwargs = {
                                "port": port,
                                "cdp_port": cdp_port,
                                "timeout_sec": gemlatch_timeout_sec,
                                "continue_chat": False,
                                "mention": mention,
                                "web_model": web_model,
                                "ui_mode": ui_mode,
                                "attach_files": None,
                                **retry_extra_kwargs,
                            }
                            if (invoke_fn is _invoke_gemlatch or norm_via == "cdp") and delete_old_chat and active_chat_url_ref[0]:
                                retry_kwargs["delete_old_chat_url"] = active_chat_url_ref[0]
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
                            if norm_via == "api":
                                req_log_r["system_prompt"] = retry_kwargs.get("_api_system_prompt")
                            append_gemlatch_log(log_path, req_log_r)
                            rr_t0 = time.monotonic()
                            try:
                                retry_report = invoke_fn(binary, retry_task, **retry_kwargs)
                                if isinstance(retry_report, dict) and retry_report.get("chat_url"):
                                    active_chat_url_ref[0] = str(retry_report["chat_url"])
                            except GemlatchError as exc:
                                rr_elapsed_ms = round((time.monotonic() - rr_t0) * 1000.0, 2)
                                _add_stage_ms("translate", rr_elapsed_ms)
                                append_gemlatch_log(
                                    log_path,
                                    {
                                        "event": "page_translate_error",
                                        "page": fpidx,
                                        "attempt": retry_round,
                                        "exit_code": exc.exit_code,
                                        "error": exc.error,
                                        "message": str(exc)[:500],
                                        "elapsed_ms": rr_elapsed_ms,
                                        "details": exc.details,
                                        "delete_old_chat_ok": exc.details.get("delete_old_chat_ok") if isinstance(exc.details, dict) else None,
                                        "traceback": traceback.format_exc(),
                                    },
                                )
                                if isinstance(exc.details, dict):
                                    rep = exc.details.get("report")
                                    if isinstance(rep, dict) and rep.get("chat_url"):
                                        active_chat_url_ref[0] = str(rep["chat_url"])
                                if exc.exit_code in _HARD_FATAL_EXIT_CODES or not skip_on_refusal:
                                    fatal_error.append(exc)
                                    stop_event.set()
                                    break
                                last_refusal = last_refusal or _is_moderation_refusal(str(exc)) or _is_moderation_refusal(exc.details)
                                continue
                            rr_elapsed_ms = round((time.monotonic() - rr_t0) * 1000.0, 2)
                            _add_stage_ms("translate", rr_elapsed_ms)
                            rr_terms: list[dict[str, Any]] = []
                            if use_extract_glossary:
                                rr_terms = parse_new_terms_block(retry_report)
                                extracted_terms_count += session_glossary.merge_terms(rr_terms)
                            retry_block = extract_translation_block(retry_report)
                            retry_refusal = (not retry_block) and _is_moderation_refusal(retry_report)
                            rr_raw_reply = str(retry_report.get("summary") or "") if isinstance(retry_report, dict) else ""
                            if retry_refusal:
                                last_refusal = True
                                append_gemlatch_log(
                                    log_path,
                                    {
                                        "event": "page_translate_response",
                                        "page": fpidx,
                                        "attempt": retry_round,
                                        "elapsed_ms": rr_elapsed_ms,
                                        "has_block": False,
                                        "missing_count": missing_info["missing_count"],
                                        "missing_ids": format_missing_ids(missing_info),
                                        "refusal": True,
                                        "chat_url": retry_report.get("chat_url") if isinstance(retry_report, dict) else None,
                                        "reply_excerpt": rr_raw_reply[:600],
                                        "raw_reply": rr_raw_reply,
                                        "extracted_tsv": "",
                                        "translations": [],
                                        "extracted_terms": rr_terms,
                                        **_extract_reply_meta(retry_report),
                                    },
                                )
                                continue
                            retry_patch = parse_patch_text(retry_block) if retry_block else {"dedup": {}, "pages": {}}
                            _merge_patch(gemlatch_patch, retry_patch)
                            missing_info = find_missing_entries(batch_obj, gemlatch_patch)
                            append_gemlatch_log(
                                log_path,
                                {
                                    "event": "page_translate_response",
                                    "page": fpidx,
                                    "attempt": retry_round,
                                    "elapsed_ms": rr_elapsed_ms,
                                    "has_block": bool(retry_block),
                                    "missing_count": missing_info["missing_count"],
                                    "missing_ids": format_missing_ids(missing_info),
                                    "refusal": False,
                                    "chat_url": retry_report.get("chat_url") if isinstance(retry_report, dict) else None,
                                    "reply_excerpt": rr_raw_reply[:600],
                                    "raw_reply": rr_raw_reply,
                                    "extracted_tsv": retry_block or "",
                                    "translations": build_translation_pairs(subset_batch, retry_patch),
                                    "extracted_terms": rr_terms,
                                    **_extract_reply_meta(retry_report),
                                },
                            )

                        if stop_event.is_set():
                            break

                        combined_p = dict(cached_patches_map.get(fpidx) or {})
                        combined_p.update((gemlatch_patch.get("pages") or {}).get(fpidx) or {})
                        _apply_page_patch(fpidx, combined_p)

                        if (
                            skip_on_refusal
                            and missing_info["missing_count"] == len(uncached_pages_map[fpidx])
                            and not (gemlatch_patch.get("pages") or {}).get(fpidx)
                        ):
                            reason = "moderation_refusal" if last_refusal else "no_translation_returned"
                            skipped_pages.append({"page": fpidx, "reason": reason})
                            print(
                                f"[pipeline] page {fpidx + 1}/{total_pages} skipped (refusal/no_translation)",
                                file=sys.stderr,
                            )
                            append_gemlatch_log(
                                log_path,
                                {"event": "page_skipped", "page": fpidx, "reason": reason},
                            )
                            continue
                        translated_pages += 1
                        render_queue.put(fpidx)

                if queue_exhausted:
                    break
        except BaseException as exc:
            append_gemlatch_log(
                log_path,
                {
                    "event": "pipeline_fatal_error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            fatal_error.append(exc)
            stop_event.set()
        finally:
            if save_glossary and session_glossary.count() > 0:
                default_name = save_glossary_name or str(project.get("name") or "session_glossary")
                try:
                    saved_p = session_glossary.save_to(default_name, repo_root=repo_root)
                    saved_glossary_path = str(saved_p)
                except Exception as gl_exc:
                    saved_glossary_path = ""
                    append_gemlatch_log(
                        log_path,
                        {
                            "event": "save_glossary_error",
                            "name": default_name,
                            "error": str(gl_exc),
                            "traceback": traceback.format_exc(),
                        },
                    )
            session_glossary.clear()
            if delete_old_chat and active_chat_url_ref[0] and invoke_fn is _invoke_gemlatch:
                del_t0 = time.monotonic()
                deleted_final = _delete_cdp_gemini_chat(cdp_port, active_chat_url_ref[0])
                append_gemlatch_log(
                    log_path,
                    {
                        "event": "final_chat_cleanup",
                        "chat_url": active_chat_url_ref[0],
                        "deleted": deleted_final,
                        "elapsed_ms": round((time.monotonic() - del_t0) * 1000.0, 2),
                    },
                )
            render_queue.put(None)

    def _do_render_page(worker: Any, pidx: int) -> None:
        nonlocal rendered_pages
        with project_lock:
            img_path = str(pages[pidx]["image_path"])
            has_json, regions = _page_has_json_and_regions(pages[pidx])
            skip_inp = pidx in skip_inpaint_pages
        inpaint_failed = False
        if inpaint and has_json and regions and not skip_inp:
            inp_t0 = time.monotonic()
            inp_res = worker.run_stage(
                "inpaint",
                [img_path],
                config_overrides=merged_cfg,
                overwrite=overwrite,
                timeout_sec=timeout_sec,
            )
            inp_elapsed_ms = round((time.monotonic() - inp_t0) * 1000.0, 2)
            _add_stage_ms("inpaint", inp_elapsed_ms)
            items = inp_res.get("items") or []
            item0 = items[0] if items and isinstance(items[0], dict) else {}
            if item0.get("inpainted_path"):
                with project_lock:
                    pages[pidx]["inpainted_path"] = item0["inpainted_path"]
            if not inp_res.get("ok"):
                inpaint_failed = True
                reason = inp_res.get("error") or "inpaint_failed"
                with project_lock:
                    failed_pages.append({"page": pidx, "stage": "inpaint", "reason": reason})
                append_gemlatch_log(
                    log_path,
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
                    log_path,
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
            skip_reason = "disabled" if not inpaint else ("no_json" if not has_json else "no_regions")
            append_gemlatch_log(
                log_path,
                {"event": "page_inpaint_skipped", "page": pidx, "reason": skip_reason},
            )
        if no_render:
            return
        rnd_t0 = time.monotonic()
        rnd_res = worker.run_stage(
            "render",
            [img_path],
            config_overrides=merged_cfg,
            output_dir=output_dir,
            save_to_chinese_dir=effective_chinese,
            overwrite=overwrite,
            output_format=effective_format,
            timeout_sec=timeout_sec,
        )
        rnd_elapsed_ms = round((time.monotonic() - rnd_t0) * 1000.0, 2)
        _add_stage_ms("render", rnd_elapsed_ms)
        items = rnd_res.get("items") or []
        rnd_item0 = items[0] if items and isinstance(items[0], dict) else {}
        out_p = rnd_item0.get("output_path")
        if not out_p:
            expected = _expected_render_output_path(
                img_path, preset_cfg, output_dir, effective_chinese, effective_format
            )
            out_p = str(expected) if expected.is_file() else None
        if not rnd_res.get("ok") and out_p is None:
            reason = rnd_res.get("error") or "render_failed"
            if not inpaint_failed:
                with project_lock:
                    failed_pages.append({"page": pidx, "stage": "render", "reason": reason})
            append_gemlatch_log(
                log_path,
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
        if out_p:
            with project_lock:
                pages[pidx]["output_path"] = out_p
            rendered_paths.append(out_p)
        rendered_pages += 1
        print(f"[pipeline] page {pidx + 1}/{total_pages} rendered -> {out_p or 'ok'}", file=sys.stderr)
        append_gemlatch_log(
            log_path,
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

    def _do_extract_page(worker: Any, pidx: int) -> None:
        nonlocal extracted_pages
        with project_lock:
            img_path = str(pages[pidx]["image_path"])
        ext_t0 = time.monotonic()
        ext_res = worker.run_stage(
            "extract",
            [img_path],
            config_overrides=merged_cfg,
            overwrite=overwrite,
            timeout_sec=timeout_sec,
        )
        ext_elapsed_ms = round((time.monotonic() - ext_t0) * 1000.0, 2)
        _add_stage_ms("extract", ext_elapsed_ms)
        items = ext_res.get("items") or []
        ext_item0 = items[0] if items and isinstance(items[0], dict) else {}
        with project_lock:
            if ext_item0.get("json_path"):
                pages[pidx]["json_path"] = ext_item0["json_path"]
            has_json, regs = _page_has_json_and_regions(pages[pidx])
            if not ext_res.get("ok") and not has_json:
                reason = ext_res.get("error") or "extract_failed"
                failed_pages.append({"page": pidx, "stage": "extract", "reason": reason})
                append_gemlatch_log(
                    log_path,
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
                skip_inpaint_pages.add(pidx)
            resolved_json_path = pages[pidx].get("json_path")
        extracted_pages += 1
        append_gemlatch_log(
            log_path,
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
        translate_queue.put(pidx)

    translator_thread = threading.Thread(target=_gemlatch_worker, daemon=True)
    translator_thread.start()

    extract_iter = iter(to_extract)
    translator_done = False

    try:
        with worker_cls() as worker:
            if hasattr(worker, "_log_file") and worker._log_file:
                worker_log_file = str(worker._log_file)
            # First-frame zero-latency start: extract page 0 immediately so GemLatch starts right away.
            first_pidx = next(extract_iter, None)
            if first_pidx is not None and not stop_event.is_set():
                _do_extract_page(worker, first_pidx)

            while not translator_done:
                if stop_event.is_set():
                    break
                try:
                    r_item = render_queue.get(timeout=0.05)
                    if r_item is None:
                        translator_done = True
                        break
                    _do_render_page(worker, r_item)
                    continue
                except queue.Empty:
                    pass

                next_pidx = next(extract_iter, None)
                if next_pidx is not None:
                    _do_extract_page(worker, next_pidx)
                else:
                    # Signal translator no more pages will be extracted.
                    translate_queue.put(None)
                    while not translator_done:
                        if stop_event.is_set():
                            break
                        r_item = render_queue.get()
                        if r_item is None:
                            translator_done = True
                            break
                        _do_render_page(worker, r_item)
    finally:
        stop_event.set()
        translate_queue.put(None)

    translator_thread.join(timeout=5.0)

    if fatal_error:
        exc = fatal_error[0]
        if isinstance(exc, GemlatchError):
            raise exc
        raise RuntimeError(str(exc)) from exc

    qa_t0 = time.monotonic()
    with project_lock:
        refresh_project_pages(project)
        qa_report = audit_project_translations(project, target_lang=target_lang, page_indices=selected_indices)
    qa_elapsed_ms = round((time.monotonic() - qa_t0) * 1000.0, 2)
    _add_stage_ms("qa", qa_elapsed_ms)

    append_gemlatch_log(
        log_path,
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

    total_elapsed_ms = round((time.monotonic() - session_t0) * 1000.0, 2)
    avg_page_ms = round(total_elapsed_ms / max(1, total_pages), 2)
    append_gemlatch_log(
        log_path,
        {
            "event": "session_end",
            "extracted_pages": extracted_pages,
            "translated_pages": translated_pages,
            "rendered_pages": rendered_pages,
            "cache_hits": cache_hits,
            "skipped_pages": len(skipped_pages),
            "failed_pages": len(failed_pages),
            "extracted_terms_count": extracted_terms_count,
            "saved_glossary_path": saved_glossary_path,
            "worker_log_file": worker_log_file,
            "total_elapsed_ms": total_elapsed_ms,
            "stage_elapsed_ms": {k: round(v, 2) for k, v in stage_elapsed_ms.items()},
            "avg_page_ms": avg_page_ms,
        },
    )

    translate_stage_key = "translate_api" if norm_via == "api" else "translate_gemlatch"
    return {
        "ok": len(failed_pages) == 0,
        "via": norm_via,
        "concurrent": True,
        "extracted_pages": extracted_pages,
        "translated_pages": translated_pages,
        "rendered_pages": rendered_pages,
        "cache_hits": cache_hits,
        "skipped_pages": skipped_pages,
        "failed_pages": failed_pages,
        "extracted_terms_count": extracted_terms_count,
        "saved_glossary_path": saved_glossary_path,
        "rendered_paths": rendered_paths,
        "log_file": str(log_path) if log_path else "",
        "readable_log_file": readable_log_file,
        "worker_log_file": worker_log_file,
        "qa_report": qa_report,
        "stages": {
            "extract": {"ok": True, "processed": extracted_pages},
            translate_stage_key: {
                "ok": True,
                "translated_pages": translated_pages,
                "cache_hits": cache_hits,
                "skipped_pages": skipped_pages,
            },
            "render": {"ok": True, "processed": rendered_pages, "outputs": rendered_paths},
        },
    }


def run_pipeline(
    project: dict[str, Any],
    *,
    via: str = "gemlatch",
    target_lang: str = "CHS",
    prompt_file: Optional[str] = None,
    translate_cmd: Optional[str] = None,
    batch_regions: int = 150,
    preset: str = "chinese_png",
    output_dir: Optional[str] = None,
    inpaint: bool = False,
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
    concurrent: bool = True,
    daemon_idle_timeout: int = 600,
    api_provider: Optional[str] = None,
    api_model: Optional[str] = None,
    api_base: Optional[str] = None,
    context_size: Optional[int] = None,
    config_overrides: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Execute end-to-end extraction, translation, optional inpainting, and rendering."""
    mode = str(via or "gemlatch").strip().lower()
    if mode not in {"gemlatch", "cdp", "agent", "api", "cmd", "builtin"}:
        raise ValueError(
            f"Unsupported pipeline translation mode '{via}'. Expected gemlatch, cdp, agent, api, cmd, or builtin."
        )

    effective_project = project
    if config_overrides:
        effective_project = dict(project)
        effective_project["config_overrides"] = deep_merge_dict(
            project.get("config_overrides") or {},
            config_overrides,
        )

    if mode == "agent":
        from cli_anything.manga_translator.core.agent_translator import start_agent_session

        return start_agent_session(
            effective_project,
            target_lang=target_lang,
            prompt_file=prompt_file,
            batch_pages=batch_pages,
            preset=preset,
            output_dir=output_dir,
            inpaint=inpaint,
            no_render=no_render,
            pages_spec=pages_spec,
            timeout_sec=timeout_sec,
            overwrite=overwrite,
            semantic_linebreak=semantic_linebreak,
            multimodal=multimodal,
            multimodal_max_size=multimodal_max_size,
            glossary_file=glossary_file,
            extract_glossary=extract_glossary,
            save_glossary=save_glossary,
            save_glossary_name=save_glossary_name,
            concurrent=concurrent,
            daemon_idle_timeout=daemon_idle_timeout,
            context_size=context_size,
        )

    if mode in {"gemlatch", "cdp", "api"} and concurrent:
        return run_concurrent_pipeline(
            effective_project,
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
            via=mode,
            api_provider=api_provider,
            api_model=api_model,
            api_base=api_base,
            context_size=context_size,
            config_overrides=config_overrides,
        )

    serial_t0 = time.monotonic()
    summary: dict[str, Any] = {"ok": True, "via": mode, "stages": {}}

    if mode == "builtin":
        indices, image_paths = _select_image_paths(effective_project, pages_spec)
        if no_render:
            ext_res = run_extract(effective_project, pages_spec=pages_spec, config_overrides=config_overrides, overwrite=overwrite, timeout_sec=timeout_sec)
            summary["stages"]["extract"] = ext_res
            if inpaint:
                inp_res = run_inpaint(effective_project, pages_spec=pages_spec, config_overrides=config_overrides, overwrite=overwrite, timeout_sec=timeout_sec)
                summary["stages"]["inpaint"] = inp_res
                summary["ok"] = bool(ext_res.get("ok")) and bool(inp_res.get("ok"))
            else:
                summary["ok"] = bool(ext_res.get("ok"))
            return summary
        if inpaint:
            inp_res = run_inpaint(effective_project, pages_spec=pages_spec, overwrite=overwrite, timeout_sec=timeout_sec)
            summary["stages"]["inpaint"] = inp_res
        preset_cfg = EXPORT_PRESETS.get(preset, EXPORT_PRESETS["chinese_png"])
        effective_chinese = False if output_dir else preset_cfg["save_to_chinese_dir"]
        overrides = deep_merge_dict(
            effective_project.get("config_overrides") or {},
            {"translator": {"target_lang": target_lang}},
        )
        bt_res = run_backend_stage(
            "translate_builtin",
            image_paths,
            config_overrides=overrides,
            output_dir=output_dir,
            save_to_chinese_dir=effective_chinese,
            overwrite=overwrite,
            output_format=preset_cfg["output_format"],
            timeout_sec=timeout_sec,
        )
        _sync_stage_items_into_project(project, indices, bt_res)
        summary["stages"]["translate_builtin"] = bt_res
        summary["ok"] = bool(bt_res.get("ok"))
        return summary

    ext_t0 = time.monotonic()
    ext_res = run_extract(effective_project, pages_spec=pages_spec, overwrite=overwrite, timeout_sec=timeout_sec)
    ext_elapsed_ms = round((time.monotonic() - ext_t0) * 1000.0, 2)
    summary["stages"]["extract"] = ext_res
    if not ext_res.get("ok"):
        summary["ok"] = False
        return summary

    serial_include_lb = bool(semantic_linebreak)
    manifest = export_manifest(
        project,
        pages_spec=pages_spec,
        untranslated_only=True,
        dedup=True,
        skip_punct=True,
        include_line_counts=serial_include_lb,
    )
    summary["stages"]["export_manifest"] = {
        "total_candidates": manifest["total_candidates"],
        "dedup_count": manifest["dedup_count"],
        "punct_skipped": manifest["punct_skipped"],
    }

    cmd_elapsed_ms: Optional[float] = None
    if mode == "cmd":
        if not translate_cmd:
            first_page_dir = Path(project["pages"][0]["image_path"]).parent if project.get("pages") else Path.cwd()
            tsv_path = first_page_dir / "manga_translator_work" / "cli_manifest.tsv"
            tsv_path.parent.mkdir(parents=True, exist_ok=True)
            tsv_path.write_text(manifest["tsv"], encoding="utf-8")
            summary["stages"]["cmd_handoff"] = {
                "tsv_path": str(tsv_path),
                "next_step": f"Translate {tsv_path} and apply with: text apply <translated.tsv>",
            }
            summary["tsv"] = manifest["tsv"]
            return summary

        cmd_t0 = time.monotonic()
        if manifest["tsv"].strip():
            try:
                proc = subprocess.run(
                    translate_cmd,
                    input=manifest["tsv"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    shell=True,
                    timeout=timeout_sec,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                summary["ok"] = False
                summary["stages"]["translate_cmd"] = {
                    "ok": False,
                    "command": translate_cmd,
                    "error": str(exc),
                }
                return summary
            cmd_elapsed_ms = round((time.monotonic() - cmd_t0) * 1000.0, 2)
            if proc.returncode != 0:
                summary["ok"] = False
                summary["stages"]["translate_cmd"] = {
                    "ok": False,
                    "command": translate_cmd,
                    "returncode": proc.returncode,
                    "stderr": proc.stderr.strip()[:1000],
                }
                return summary
            cmd_patch = parse_patch_text(proc.stdout)
            summary["stages"]["translate_cmd"] = {
                "ok": True,
                "command": translate_cmd,
                "dedup_entries": len(cmd_patch["dedup"]),
                "pages": len(cmd_patch["pages"]),
            }
        else:
            cmd_elapsed_ms = round((time.monotonic() - cmd_t0) * 1000.0, 2)
            cmd_patch = {"dedup": {}, "pages": {}}
            summary["stages"]["translate_cmd"] = {
                "ok": True,
                "command": translate_cmd,
                "skipped_empty": True,
            }

        apply_res = apply_translations(project, cmd_patch, keep_original_txt=False)
        summary["stages"]["apply"] = apply_res
    elif mode == "api":
        from cli_anything.manga_translator.core.api_translator import translate_via_api

        trans_res = translate_via_api(
            project,
            manifest,
            target_lang=target_lang,
            prompt_file=prompt_file,
            batch_regions=batch_regions,
            batch_pages=batch_pages,
            max_retries=max_retries,
            timeout_sec=gemlatch_timeout_sec,
            skip_on_refusal=skip_on_refusal,
            semantic_linebreak=semantic_linebreak,
            multimodal=multimodal,
            multimodal_max_size=multimodal_max_size,
            glossary_file=glossary_file,
            extract_glossary=extract_glossary,
            save_glossary=save_glossary,
            save_glossary_name=save_glossary_name,
            api_provider=api_provider,
            api_model=api_model,
            api_base=api_base,
            context_size=context_size,
        )
        summary["stages"]["translate_api"] = {
            "provider": trans_res["provider"],
            "model": trans_res["model"],
            "batches": trans_res["batches"],
            "translated_dedup": trans_res["translated_dedup"],
            "translated_regions": trans_res["translated_regions"],
            "missing": trans_res["missing"],
            "skipped_batches": trans_res.get("skipped_batches", []),
            "extracted_terms_count": trans_res.get("extracted_terms_count", 0),
            "saved_glossary_path": trans_res.get("saved_glossary_path", ""),
            "log_file": trans_res.get("log_file", ""),
        }
        summary["log_file"] = trans_res.get("log_file", "")

        apply_res = apply_translations(project, trans_res["patch"], keep_original_txt=False, postprocess=True)
        summary["stages"]["apply"] = apply_res
    elif mode == "cdp":
        from cli_anything.manga_translator.core.web_cdp_translator import (
            WebCdpError,
            check_cdp_health,
            invoke_web_cdp,
        )

        cdp_health = check_cdp_health(cdp_port=cdp_port, cdp_url=cdp_url, site=cdp_site)
        if not cdp_health.get("ok"):
            raise GemlatchError(
                f"CDP endpoint not reachable at {cdp_health.get('url')}. "
                f"Start Chromium/Edge with --remote-debugging-port={cdp_port}.",
                exit_code=12,
                error="cdp_unreachable",
                details=cdp_health,
            )

        repo_root: Optional[Path] = None
        try:
            repo_root = find_repo_root()
        except Exception:
            repo_root = None
        prompt_instructions = load_prompt_instructions(prompt_file, repo_root=repo_root)
        cfg_lb_enabled, cfg_lb_prompt = _load_semantic_linebreak_config(repo_root)
        use_semantic_lb = cfg_lb_enabled if semantic_linebreak is None else bool(semantic_linebreak)
        lb_instructions = cfg_lb_prompt if use_semantic_lb else ""
        extra_glossary = project.get("glossary") if isinstance(project.get("glossary"), dict) else {}
        use_extract_glossary = (
            load_extract_glossary_default(repo_root) if extract_glossary is None else bool(extract_glossary)
        )
        session_glossary = SessionGlossary()
        session_glossary.load_initial(glossary_file, repo_root=repo_root, extra_flat=extra_glossary)

        merged_patch: dict[str, Any] = {"dedup": {}, "pages": {}}
        skipped_batches: list[dict[str, Any]] = []
        cdp_t0 = time.monotonic()
        active_chat_url: Optional[str] = None
        batches_run = 0
        tsv_text = str(manifest.get("tsv") or "")
        if tsv_text.strip():
            batches_run = 1
            raw_pages = manifest.get("pages")
            pages_map: dict[int, list[tuple[int, str]]] = {}
            if isinstance(raw_pages, dict):
                for pidx, rows in raw_pages.items():
                    pages_map[int(pidx)] = [(int(r[0]), str(r[1])) for r in rows]
            elif isinstance(raw_pages, list):
                for p_entry in raw_pages:
                    if isinstance(p_entry, dict) and "page_index" in p_entry:
                        pidx = int(p_entry["page_index"])
                        rows = p_entry.get("regions") or []
                        pages_map[pidx] = [
                            (int(r["region_id"]), str(r.get("text", "")))
                            if isinstance(r, dict)
                            else (int(r[0]), str(r[1]))
                            for r in rows
                        ]
            batch_obj = {
                "dedup_entries": dict(manifest.get("dedup_entries") or {}),
                "pages": pages_map,
                "dedup_line_counts": manifest.get("dedup_line_counts") if use_semantic_lb else None,
                "page_line_counts": manifest.get("page_line_counts") if use_semantic_lb else None,
                "expected_dedup_ids": list(manifest.get("expected_dedup_ids") or []),
                "expected_page_regions": list(manifest.get("expected_page_regions") or []),
                "region_count": int(manifest.get("total_candidates") or 0),
                "tsv": tsv_text,
            }
            batch_glossary = session_glossary.match_for_texts([tsv_text])
            task_text = _build_task_prompt(
                batch_obj,
                target_lang=target_lang,
                prompt_instructions=prompt_instructions,
                glossary=batch_glossary,
                batch_index=1,
                total_batches=1,
                is_retry=False,
                include_guidelines=True,
                line_break_instructions=lb_instructions,
                extract_glossary=use_extract_glossary,
            )
            last_err: Optional[BaseException] = None
            for attempt in range(max(1, int(max_retries))):
                try:
                    reply = invoke_web_cdp(
                        task_text,
                        cdp_port=cdp_port,
                        cdp_url=cdp_url,
                        cdp_site=cdp_site,
                        timeout_sec=int(gemlatch_timeout_sec or 240),
                        continue_chat=False,
                        delete_old_chat_url=active_chat_url if delete_old_chat else None,
                    )
                    active_chat_url = str(reply.get("chat_url") or active_chat_url or "") or None
                    summary_txt = str(reply.get("summary") or "")
                    if _is_moderation_refusal(summary_txt) and skip_on_refusal:
                        skipped_batches.append({"batch": 0, "reason": "moderation_refusal"})
                        last_err = None
                        break
                    block = extract_translation_block(summary_txt)
                    parsed = parse_patch_text(block)
                    _merge_patch(merged_patch, parsed)
                    last_err = None
                    break
                except WebCdpError as exc:
                    last_err = exc
                    if exc.exit_code in _HARD_FATAL_EXIT_CODES:
                        raise GemlatchError(
                            str(exc),
                            exit_code=exc.exit_code,
                            error=exc.error,
                            details=exc.details,
                        ) from exc
            if last_err is not None:
                if isinstance(last_err, WebCdpError):
                    raise GemlatchError(
                        str(last_err),
                        exit_code=last_err.exit_code,
                        error=last_err.error,
                        details=last_err.details,
                    ) from last_err
                raise last_err

        missing_info = find_missing_entries(manifest, merged_patch)
        summary["stages"]["translate_cdp"] = {
            "concurrent": False,
            "cdp_site": cdp_site,
            "batches": batches_run,
            "translated_dedup": len(merged_patch["dedup"]),
            "translated_regions": sum(len(v) for v in merged_patch["pages"].values()),
            "missing": missing_info,
            "skipped_batches": skipped_batches,
            "elapsed_ms": round((time.monotonic() - cdp_t0) * 1000.0, 2),
        }
        apply_res = apply_translations(project, merged_patch, keep_original_txt=False, postprocess=True)
        summary["stages"]["apply"] = apply_res
    else:
        trans_res = translate_via_gemlatch(
            project,
            manifest,
            target_lang=target_lang,
            prompt_file=prompt_file,
            batch_regions=batch_regions,
            cdp_port=cdp_port,
            port=port,
            mention=mention,
            web_model=web_model,
            ui_mode=ui_mode,
            timeout_sec=gemlatch_timeout_sec,
            max_retries=max_retries,
            gemlatch_bin=gemlatch_bin,
            prompt_refresh_every=prompt_refresh_every,
            semantic_linebreak=semantic_linebreak,
            multimodal=multimodal,
            skip_on_refusal=skip_on_refusal,
            multimodal_max_size=multimodal_max_size,
            delete_old_chat=delete_old_chat,
            batch_pages=batch_pages,
            glossary_file=glossary_file,
            extract_glossary=extract_glossary,
            save_glossary=save_glossary,
            save_glossary_name=save_glossary_name,
            context_size=context_size,
        )
        summary["stages"]["translate_gemlatch"] = {
            "batches": trans_res["batches"],
            "translated_dedup": trans_res["translated_dedup"],
            "translated_regions": trans_res["translated_regions"],
            "missing": trans_res["missing"],
            "skipped_batches": trans_res.get("skipped_batches", []),
            "extracted_terms_count": trans_res.get("extracted_terms_count", 0),
            "saved_glossary_path": trans_res.get("saved_glossary_path", ""),
            "log_file": trans_res.get("log_file", ""),
        }
        summary["log_file"] = trans_res.get("log_file", "")

        apply_res = apply_translations(project, trans_res["patch"], keep_original_txt=False)
        summary["stages"]["apply"] = apply_res

    qa_page_indices = parse_pages_spec(pages_spec, len(project.get("pages") or [])) if pages_spec else None
    qa_t0 = time.monotonic()
    qa_report = audit_project_translations(project, target_lang=target_lang, page_indices=qa_page_indices)
    qa_elapsed_ms = round((time.monotonic() - qa_t0) * 1000.0, 2)
    summary["qa_report"] = qa_report
    log_file_str = summary.get("log_file") or ""
    if not log_file_str:
        serial_log_path = create_gemlatch_log_path("cli_pipeline")
        if serial_log_path is not None:
            log_file_str = str(serial_log_path)
            summary["log_file"] = log_file_str
    serial_log_p = Path(log_file_str) if log_file_str else None
    summary["readable_log_file"] = str(get_readable_log_path(serial_log_p)) if serial_log_p else ""

    if serial_log_p is not None:
        append_gemlatch_log(
            serial_log_p,
            {
                "event": "serial_extract",
                "ok": bool(ext_res.get("ok")),
                "processed": ext_res.get("processed", 0),
                "failed": ext_res.get("failed", 0),
                "elapsed_ms": ext_elapsed_ms,
                "worker_log_file": ext_res.get("log_file", ""),
            },
        )
        if mode == "cmd" and "translate_cmd" in summary["stages"]:
            append_gemlatch_log(
                serial_log_p,
                {
                    "event": "serial_translate_cmd",
                    **summary["stages"]["translate_cmd"],
                    "elapsed_ms": cmd_elapsed_ms,
                },
            )
        append_gemlatch_log(
            serial_log_p,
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

    if inpaint:
        inp_t0 = time.monotonic()
        inp_res = run_inpaint(effective_project, pages_spec=pages_spec, overwrite=overwrite, timeout_sec=timeout_sec)
        inp_elapsed_ms = round((time.monotonic() - inp_t0) * 1000.0, 2)
        summary["stages"]["inpaint"] = inp_res
        if serial_log_p is not None:
            append_gemlatch_log(
                serial_log_p,
                {
                    "event": "serial_inpaint",
                    "ok": bool(inp_res.get("ok")),
                    "processed": inp_res.get("processed", 0),
                    "failed": inp_res.get("failed", 0),
                    "elapsed_ms": inp_elapsed_ms,
                    "worker_log_file": inp_res.get("log_file", ""),
                },
            )
        if not inp_res.get("ok"):
            summary["ok"] = False
            if serial_log_p is not None:
                append_gemlatch_log(
                    serial_log_p,
                    {
                        "event": "serial_pipeline_end",
                        "ok": False,
                        "via": mode,
                        "total_elapsed_ms": round((time.monotonic() - serial_t0) * 1000.0, 2),
                    },
                )
            return summary

    if not no_render:
        rnd_t0 = time.monotonic()
        rnd_res = render(
            effective_project,
            preset=preset,
            output_dir=output_dir,
            pages_spec=pages_spec,
            overwrite=overwrite,
            timeout_sec=timeout_sec,
        )
        rnd_elapsed_ms = round((time.monotonic() - rnd_t0) * 1000.0, 2)
        summary["stages"]["render"] = rnd_res
        summary["ok"] = bool(rnd_res.get("ok"))
        if serial_log_p is not None:
            append_gemlatch_log(
                serial_log_p,
                {
                    "event": "serial_render",
                    "ok": bool(rnd_res.get("ok")),
                    "processed": rnd_res.get("processed", 0),
                    "failed": rnd_res.get("failed", 0),
                    "elapsed_ms": rnd_elapsed_ms,
                    "worker_log_file": rnd_res.get("log_file", ""),
                },
            )

    if serial_log_p is not None:
        append_gemlatch_log(
            serial_log_p,
            {
                "event": "serial_pipeline_end",
                "ok": bool(summary.get("ok")),
                "via": mode,
                "total_elapsed_ms": round((time.monotonic() - serial_t0) * 1000.0, 2),
            },
        )

    return summary
