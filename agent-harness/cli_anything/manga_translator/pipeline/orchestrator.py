"""Engine-agnostic high-level extract, inpaint, render, and pipeline orchestrator."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.contracts.models import TextBlock
from .strategy import EngineStrategy, select_strategy, uses_project_artifacts
from cli_anything.manga_translator.contracts.presets import EXPORT_PRESETS
from cli_anything.manga_translator.contracts.protocols import EngineBackend
from cli_anything.manga_translator.core.manifest import (
    apply_translations,
    export_manifest,
    format_compact_tsv,
    is_punctuation_only,
    parse_patch_text,
)
from cli_anything.manga_translator.core.project import parse_pages_spec
from cli_anything.manga_translator.infra.paths import deep_merge_dict
from cli_anything.manga_translator.infra.run_logger import get_readable_log_path
from cli_anything.manga_translator.pipeline.batch_executor import (
    _make_cdp_invoke_adapter,
    build_batch_payload,
    validate_render_paths,
    resolve_engine_backend,
    select_image_paths,
    sync_stage_items_into_project,
)
from cli_anything.manga_translator.translators.registry import supports_concurrent
from cli_anything.manga_translator.pipeline.concurrent_runner import run_concurrent_pipeline
from cli_anything.manga_translator.pipeline.qa_audit import audit_project_translations
from cli_anything.manga_translator.translators.cmd import run_utf8_command
from cli_anything.manga_translator.translators.gemlatch import (
    GemlatchError,
    _build_task_prompt,
    append_gemlatch_log,
    create_gemlatch_log_path,
    extract_translation_block,
    load_prompt_instructions,
    translate_via_gemlatch,
)
from cli_anything.manga_translator.translators.registry import get_translator


def run_extract(
    project: dict[str, Any],
    *,
    pages_spec: Optional[str] = None,
    config_overrides: Optional[dict[str, Any]] = None,
    overwrite: bool = True,
    timeout_sec: int = 3600,
    engine: str = "mtu",
) -> dict[str, Any]:
    """Run vision/OCR extraction for selected project pages via the registered engine."""
    engine_backend = resolve_engine_backend(engine)
    indices, image_paths = select_image_paths(project, pages_spec)
    merged_cfg = deep_merge_dict(project.get("config_overrides") or {}, config_overrides or {})
    report = engine_backend.run_stage(
        "extract",
        image_paths,
        config_overrides=merged_cfg,
        overwrite=overwrite,
        timeout_sec=timeout_sec,
    )
    sync_stage_items_into_project(project, indices, report)
    return report


def run_inpaint(
    project: dict[str, Any],
    *,
    pages_spec: Optional[str] = None,
    config_overrides: Optional[dict[str, Any]] = None,
    overwrite: bool = True,
    timeout_sec: int = 3600,
    engine: str = "mtu",
) -> dict[str, Any]:
    """Run inpainting for selected pages via the registered engine."""
    engine_backend = resolve_engine_backend(engine)
    indices, image_paths = select_image_paths(project, pages_spec)
    merged_cfg = deep_merge_dict(project.get("config_overrides") or {}, config_overrides or {})
    report = engine_backend.run_stage(
        "inpaint",
        image_paths,
        config_overrides=merged_cfg,
        overwrite=overwrite,
        timeout_sec=timeout_sec,
    )
    sync_stage_items_into_project(project, indices, report)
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
    engine: str = "mtu",
) -> dict[str, Any]:
    """Render translated pages via the registered engine (or inpaint-only preset)."""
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
            engine=engine,
        )

    engine_backend = resolve_engine_backend(engine)
    indices, image_paths = select_image_paths(project, pages_spec)
    merged_cfg = deep_merge_dict(project.get("config_overrides") or {}, config_overrides or {})
    effective_chinese = save_to_chinese_dir if save_to_chinese_dir is not None else preset_cfg["save_to_chinese_dir"]
    if output_dir and save_to_chinese_dir is None:
        effective_chinese = False
    effective_format = output_format if output_format is not None else preset_cfg["output_format"]

    validate_render_paths(image_paths, output_dir, effective_format)
    report = engine_backend.run_stage(
        "render",
        image_paths,
        config_overrides=merged_cfg,
        output_dir=output_dir,
        save_to_chinese_dir=effective_chinese,
        overwrite=overwrite,
        output_format=effective_format,
        timeout_sec=timeout_sec,
    )
    sync_stage_items_into_project(project, indices, report)
    return report


def _extract_blocks_from_session(eng_session: Any, img_path: str, ext_res: Any) -> list[Any]:
    """Collect neutral ``TextBlock`` or region-dict items from a generic ``EngineSession``."""
    if hasattr(eng_session, "read_page_blocks"):
        return list(eng_session.read_page_blocks(img_path) or [])
    if isinstance(ext_res, dict):
        if isinstance(ext_res.get("blocks"), list):
            return list(ext_res["blocks"])
        if isinstance(ext_res.get("regions"), list):
            return list(ext_res["regions"])
    return []


def _block_text_and_translation(blk: Any) -> tuple[str, str]:
    if isinstance(blk, TextBlock):
        return str(blk.text or ""), str(blk.translation or "")
    if isinstance(blk, dict):
        return str(blk.get("text") or ""), str(blk.get("translation") or "")
    return str(getattr(blk, "text", "") or ""), str(getattr(blk, "translation", "") or "")


def _set_block_translation(blk: Any, translation: str) -> None:
    if isinstance(blk, dict):
        blk["translation"] = translation
    else:
        setattr(blk, "translation", translation)


def _run_generic_engine_pipeline(
    project: dict[str, Any],
    *,
    engine_backend: EngineBackend,
    batch_pages: int = 5,
    max_retries: int = 3,
    mode: str,
    target_lang: str,
    prompt_file: Optional[str],
    translate_cmd: Optional[str],
    preset: str,
    output_dir: Optional[str],
    inpaint: bool,
    no_render: bool,
    pages_spec: Optional[str],
    cdp_port: int,
    cdp_site: str,
    cdp_url: Optional[str],
    port: int,
    mention: str,
    web_model: Optional[str],
    ui_mode: Optional[str],
    gemlatch_bin: Optional[str],
    timeout_sec: int,
    gemlatch_timeout_sec: int,
    overwrite: bool,
    api_provider: Optional[str],
    api_model: Optional[str],
    api_base: Optional[str],
    export_mtu: bool = False,
    koharu_mode: str = "bridge",
    koharu_bridge_port: int = 18787,
    multimodal: bool = False,
    koharu_bin: Optional[str] = None,
    koharu_auto_launch: bool = True,
    daemon_idle_timeout: int = 600,
    config_overrides: Optional[dict[str, Any]],
    koharu_mcp_url: Optional[str] = None,
) -> dict[str, Any]:
    """Execute the engine-agnostic ``EngineSession`` + ``TranslatorBackend`` pipeline."""
    strategy = select_strategy(engine_backend, mode, koharu_mode)
    is_builtin_dispatch = strategy is EngineStrategy.BUILTIN
    is_agent_bridge_dispatch = strategy is EngineStrategy.AGENT_BRIDGE
    is_image_roundtrip_dispatch = strategy is EngineStrategy.IMAGE_ROUNDTRIP
    if getattr(engine_backend.capabilities(), "supports_image_roundtrip", False) and not is_image_roundtrip_dispatch:
        raise ValueError(
            f"Unsupported translation mode '{mode}' for engine '{engine_backend.name}'. "
            "Roundtrip engine only supports --via cdp or --via manual."
        )
    if not is_builtin_dispatch and not is_agent_bridge_dispatch and not is_image_roundtrip_dispatch and mode == "agent":
        raise ValueError(
            f"Translation mode 'agent' (--self-translate) is not supported with engine '{engine_backend.name}' "
            "in `pipeline run`. Use `--engine mtu`, run `extract run` / `text export` / `text import` / `render run`, "
            "or run with `--via cdp|gemlatch|api|cmd`."
        )
    if not is_builtin_dispatch and not is_agent_bridge_dispatch and not is_image_roundtrip_dispatch and mode not in {"cmd", "cdp", "gemlatch", "api"}:
        raise ValueError(
            f"Unsupported translation mode '{mode}' for engine '{engine_backend.name}'. "
            "Expected cmd, cdp, gemlatch, or api."
        )
    if preset not in EXPORT_PRESETS:
        raise ValueError(
            f"Unknown export preset '{preset}'. Available: {', '.join(sorted(EXPORT_PRESETS))}"
        )

    preset_cfg = EXPORT_PRESETS[preset]
    effective_chinese = False if output_dir else bool(preset_cfg["save_to_chinese_dir"])
    effective_format = preset_cfg["output_format"]
    indices, image_paths = select_image_paths(project, pages_spec)
    merged_cfg = deep_merge_dict(project.get("config_overrides") or {}, config_overrides or {})

    if is_image_roundtrip_dispatch:
        custom_prompt: Optional[str] = None
        if prompt_file:
            p_file = Path(prompt_file).expanduser()
            if p_file.is_file():
                custom_prompt = p_file.read_text(encoding="utf-8").strip() or None
        detector_val = str(
            (merged_cfg.get("roundtrip_detector") if isinstance(merged_cfg, dict) else None)
            or getattr(engine_backend, "detector", "auto")
            or "auto"
        )
        image_translate_fn = None
        if mode == "cdp":
            from cli_anything.manga_translator.translators.cdp.protocol import invoke_web_cdp_image

            eff_site = "gemini" if not cdp_site or cdp_site == "auto" else cdp_site

            def _cdp_img_cb(
                guide_png: Path,
                prompt_text: str,
                returned_png: Path,
                *,
                timeout_sec: int = 300,
            ) -> dict[str, Any]:
                return invoke_web_cdp_image(
                    guide_png,
                    prompt_text,
                    returned_png,
                    cdp_port=cdp_port,
                    cdp_url=cdp_url,
                    cdp_site=eff_site,
                    timeout_sec=timeout_sec,
                )

            image_translate_fn = _cdp_img_cb

        rt_summary = engine_backend.run_image_roundtrip_pipeline(
            image_paths,
            via=mode,
            image_translate_fn=image_translate_fn,
            output_dir=output_dir,
            save_to_chinese_dir=effective_chinese,
            output_format=effective_format or "png",
            detector=detector_val,
            prompt=custom_prompt,
            max_retries=max_retries,
            timeout_sec=timeout_sec,
            overwrite=overwrite,
            koharu_mcp_url=koharu_mcp_url,
            work_dir=project.get("work_dir"),
        )
        if isinstance(rt_summary, dict):
            rt_summary.setdefault("via", mode)
        return rt_summary

    if is_builtin_dispatch:
        builtin_summary = engine_backend.run_builtin_pipeline(
            image_paths,
            **({"export_mtu": True} if export_mtu else {}),
            inpaint=inpaint,
            no_render=no_render,
            output_dir=output_dir,
            save_to_chinese_dir=effective_chinese,
            output_format=effective_format or "png",
            timeout_sec=timeout_sec,
            auto_launch=koharu_auto_launch,
            koharu_bin=koharu_bin,
        )
        if isinstance(builtin_summary, dict):
            builtin_summary.setdefault("via", "builtin")
        return builtin_summary

    if is_agent_bridge_dispatch:
        agent_summary = engine_backend.start_agent_bridge_session(
            project,
            image_paths=image_paths,
            target_lang=target_lang,
            inpaint=inpaint,
            no_render=no_render,
            output_dir=output_dir,
            save_to_chinese_dir=effective_chinese,
            output_format=effective_format or "png",
            bridge_port=koharu_bridge_port,
            timeout_sec=timeout_sec,
            daemon_idle_timeout=daemon_idle_timeout,
            prompt_file=prompt_file,
            multimodal=multimodal,
            auto_launch=koharu_auto_launch,
            koharu_bin=koharu_bin,
        )
        if isinstance(agent_summary, dict):
            agent_summary.setdefault("via", "agent")
        return agent_summary

    summary: dict[str, Any] = {
        "ok": True,
        "via": mode,
        "engine": engine_backend.name,
        "stages": {},
    }

    if strategy is EngineStrategy.BRIDGE:
        if mode == "cmd":
            if not translate_cmd:
                raise ValueError("translate_cmd is required for bridge mode with --via cmd.")
            translator = get_translator("cmd", command=translate_cmd, shell=True)
            eff_timeout = int(timeout_sec or 600)
        elif mode == "cdp":
            translator = get_translator(
                "cdp",
                cdp_port=cdp_port,
                cdp_url=cdp_url,
                cdp_site=cdp_site,
            )
            eff_timeout = min(int(gemlatch_timeout_sec or 180), 180)
        elif mode == "gemlatch":
            translator = get_translator(
                "gemlatch",
                port=port,
                cdp_port=cdp_port,
                mention=mention,
                web_model=web_model,
                ui_mode=ui_mode,
                gemlatch_bin=gemlatch_bin,
            )
            eff_timeout = int(gemlatch_timeout_sec or 600)
        else:
            translator = get_translator(
                "api",
                provider=api_provider,
                model=api_model,
                base_url=api_base,
                config_overrides=merged_cfg or None,
            )
            eff_timeout = int(gemlatch_timeout_sec or 180)

        supports_continue = bool(
            translator.capabilities().supports_continue_chat
            if hasattr(translator, "capabilities")
            else False
        )

        def _bridge_translate_fn(
            prompt: str,
            attachments: Optional[list[str]],
            continue_chat: bool,
        ) -> Any:
            if hasattr(translator, "translate_batch"):
                return translator.translate_batch(
                    prompt,
                    attachments=attachments,
                    continue_chat=continue_chat,
                    timeout_sec=eff_timeout,
                )
            return translator.send_batch(
                prompt,
                attachments=attachments,
                continue_chat=continue_chat,
                timeout_sec=eff_timeout,
            )

        bridge_summary = engine_backend.run_bridge_pipeline(
            image_paths,
            **({"export_mtu": True} if export_mtu else {}),
            translate_fn=_bridge_translate_fn,
            supports_continue_chat=supports_continue,
            multimodal=multimodal,
            inpaint=inpaint,
            no_render=no_render,
            output_dir=output_dir,
            save_to_chinese_dir=effective_chinese,
            output_format=effective_format or "png",
            bridge_port=koharu_bridge_port,
            timeout_sec=timeout_sec,
            log_path=create_gemlatch_log_path(prefix="koharu_bridge"),
            target_lang=target_lang,
            auto_launch=koharu_auto_launch,
            koharu_bin=koharu_bin,
        )
        if isinstance(bridge_summary, dict):
            bridge_summary.setdefault("via", mode)
        return bridge_summary

    with engine_backend.open_session(config_overrides=merged_cfg, timeout_sec=timeout_sec) as eng_session:
        # 1. Extract pages and collect TextBlock rows
        extract_items: list[dict[str, Any]] = []
        extract_failed = 0
        page_blocks: dict[int, list[Any]] = {}
        page_rows: dict[int, list[tuple[int, str]]] = {}

        for pidx, img_path in zip(indices, image_paths):
            ext_res = eng_session.extract_page(
                img_path,
                overwrite=overwrite,
                config_overrides=merged_cfg,
            )
            ok_page = True if not isinstance(ext_res, dict) else bool(ext_res.get("ok", True))
            extract_items.append(ext_res if isinstance(ext_res, dict) else {"ok": ok_page, "image_path": img_path})
            if not ok_page:
                extract_failed += 1
                continue
            blocks = _extract_blocks_from_session(eng_session, img_path, ext_res)
            page_blocks[pidx] = blocks
            rows: list[tuple[int, str]] = []
            for rid, blk in enumerate(blocks):
                src_text, existing_tr = _block_text_and_translation(blk)
                src_clean = src_text.strip()
                if not src_clean or is_punctuation_only(src_clean):
                    continue
                if existing_tr.strip():
                    continue
                rows.append((rid, src_clean))
            if rows:
                page_rows[pidx] = rows

        summary["stages"]["extract"] = {
            "ok": extract_failed == 0,
            "processed": len(indices) - extract_failed,
            "failed": extract_failed,
            "items": extract_items,
        }
        if extract_failed > 0:
            summary["ok"] = False
            return summary

        # 2. Construct TSV from collected TextBlocks
        tsv_text = format_compact_tsv({}, page_rows)
        total_candidates = sum(len(rows) for rows in page_rows.values())
        summary["stages"]["export_manifest"] = {
            "total_candidates": total_candidates,
            "dedup_count": 0,
            "punct_skipped": 0,
        }

        # 3. Translate via TranslatorBackend.send_batch
        if mode == "cmd" and not translate_cmd:
            summary["stages"]["cmd_handoff"] = {
                "next_step": "Provide translate_cmd to execute command translation.",
            }
            summary["tsv"] = tsv_text
            return summary

        patch: dict[str, Any] = {"dedup": {}, "pages": {}}
        if tsv_text.strip() and mode == "cdp":
            from .external_cdp import translate_pages

            translator = get_translator("cdp", cdp_port=cdp_port, cdp_url=cdp_url, cdp_site=cdp_site)
            patch, summary["stages"]["translate_cdp"] = translate_pages(
                translator, page_rows, batch_pages=batch_pages, max_retries=max_retries,
                target_lang=target_lang, prompt_file=prompt_file, timeout=int(gemlatch_timeout_sec or 240),
            )
        elif tsv_text.strip():
            if mode == "cmd":
                translator = get_translator("cmd", command=translate_cmd, shell=True)
                reply = translator.send_batch(tsv_text, timeout_sec=timeout_sec)
                patch_raw = reply.text
                stage_key = "translate_cmd"
            else:
                batch_obj = build_batch_payload(page_rows)
                prompt_instructions = load_prompt_instructions(prompt_file)
                prompt_text = _build_task_prompt(
                    batch_obj,
                    target_lang=target_lang,
                    prompt_instructions=prompt_instructions,
                    glossary=None,
                    batch_index=1,
                    total_batches=1,
                    is_retry=False,
                    include_guidelines=True,
                )
                if mode == "gemlatch":
                    translator = get_translator(
                        "gemlatch",
                        port=port,
                        cdp_port=cdp_port,
                        mention=mention,
                        web_model=web_model,
                        ui_mode=ui_mode,
                        gemlatch_bin=gemlatch_bin,
                    )
                    reply = translator.send_batch(prompt_text, timeout_sec=int(gemlatch_timeout_sec or 600))
                    stage_key = "translate_gemlatch"
                else:
                    translator = get_translator(
                        "api",
                        provider=api_provider,
                        model=api_model,
                        base_url=api_base,
                        config_overrides=merged_cfg or None,
                    )
                    reply = translator.send_batch(prompt_text, timeout_sec=int(gemlatch_timeout_sec or 180))
                    stage_key = "translate_api"
                patch_raw = extract_translation_block({"summary": reply.text}) or reply.text

            patch = parse_patch_text(patch_raw)
            summary["stages"][stage_key] = {
                "ok": True,
                "provider": reply.provider or mode,
                "pages": len(patch.get("pages") or {}),
                "dedup_entries": len(patch.get("dedup") or {}),
                "elapsed_ms": reply.elapsed_ms,
            }
        else:
            stage_key = f"translate_{mode}"
            summary["stages"][stage_key] = {"ok": True, "skipped_empty": True}

        clean_inpainted_map: dict[str, Path] = {}
        clean_inpaint_tmp_dir: Optional[Path] = None
        inpaint_done = False

        def _run_inpaint_stage() -> bool:
            inp_items: list[dict[str, Any]] = []
            inp_failed = 0
            for _pidx, img_path in zip(indices, image_paths):
                inp_res = eng_session.inpaint_page(
                    img_path,
                    overwrite=overwrite,
                    config_overrides=merged_cfg,
                )
                ok_inp = True if not isinstance(inp_res, dict) else bool(inp_res.get("ok", True))
                inp_items.append(inp_res if isinstance(inp_res, dict) else {"ok": ok_inp, "image_path": img_path})
                if not ok_inp:
                    inp_failed += 1
            summary["stages"]["inpaint"] = {
                "ok": inp_failed == 0,
                "processed": len(indices) - inp_failed,
                "failed": inp_failed,
                "items": inp_items,
            }
            if inp_failed > 0:
                summary["ok"] = False
                return False
            return True

        try:
            # When exporting editable MTU artifacts with inpainting, run inpaint and capture
            # clean inpainted backgrounds BEFORE apply_translations writes text layers.
            if export_mtu and inpaint and hasattr(eng_session, "export_clean_inpainted_page"):
                if not _run_inpaint_stage():
                    return summary
                inpaint_done = True
                clean_inpaint_tmp_dir = Path(tempfile.mkdtemp(prefix="koharu_clean_inpaint_"))
                for _pidx, img_path in zip(indices, image_paths):
                    clean_path = eng_session.export_clean_inpainted_page(img_path, clean_inpaint_tmp_dir)
                    if clean_path is not None:
                        clean_inpainted_map[str(Path(img_path).expanduser().resolve())] = Path(clean_path)

            # 4. Apply translations back through engine session (without touching MTU JSON)
            applied_regions = 0
            patch_pages = patch.get("pages") or {}
            for pidx, blocks in page_blocks.items():
                page_map = patch_pages.get(pidx) or {}
                for rid, val in page_map.items():
                    if not (0 <= int(rid) < len(blocks)):
                        continue
                    tr_text = (
                        str(val.get("translation") or "") if isinstance(val, dict) else str(val or "")
                    )
                    _set_block_translation(blocks[int(rid)], tr_text)
                    applied_regions += 1

            if hasattr(eng_session, "apply_translations"):
                apply_res = eng_session.apply_translations(project, patch)
            elif hasattr(eng_session, "write_page_blocks"):
                for pidx, img_path in zip(indices, image_paths):
                    eng_session.write_page_blocks(img_path, page_blocks.get(pidx, []))
                apply_res = {"ok": True, "applied_regions": applied_regions}
            else:
                apply_res = {"ok": True, "applied_regions": applied_regions}
            summary["stages"]["apply"] = apply_res

            if export_mtu and apply_res.get("ok", True):
                if hasattr(eng_session, "export_mtu_pages"):
                    mtu_res = eng_session.export_mtu_pages(
                        [(path, page_blocks[idx]) for idx, path in zip(indices, image_paths)],
                        clean_inpainted_map=clean_inpainted_map or None,
                        rendered_output_dir=output_dir,
                        target_lang=target_lang,
                    )
                else:
                    mtu_res = {
                        "ok": False,
                        "written": [],
                        "preserved": [],
                        "inpainted_written": [],
                        "inpainted_preserved": [],
                        "failed_pages": [{"image_path": "", "error": "Engine session does not support MTU export"}],
                    }
                summary["stages"]["export_mtu"] = mtu_res
                if isinstance(mtu_res, dict) and mtu_res.get("ok") is False:
                    summary["ok"] = False

            # 5. Optional inpaint stage
            if inpaint and not inpaint_done:
                if not _run_inpaint_stage():
                    return summary
        finally:
            if clean_inpaint_tmp_dir is not None:
                shutil.rmtree(clean_inpaint_tmp_dir, ignore_errors=True)

        # 6. Optional render stage
        if not no_render:
            rnd_items: list[dict[str, Any]] = []
            rnd_failed = 0
            for _pidx, img_path in zip(indices, image_paths):
                rnd_res = eng_session.render_page(
                    img_path,
                    output_dir=output_dir,
                    save_to_chinese_dir=effective_chinese,
                    output_format=effective_format,
                    overwrite=overwrite,
                    config_overrides=merged_cfg,
                )
                ok_rnd = True if not isinstance(rnd_res, dict) else bool(rnd_res.get("ok", True))
                rnd_items.append(rnd_res if isinstance(rnd_res, dict) else {"ok": ok_rnd, "image_path": img_path})
                if not ok_rnd:
                    rnd_failed += 1
            summary["stages"]["render"] = {
                "ok": rnd_failed == 0,
                "processed": len(indices) - rnd_failed,
                "failed": rnd_failed,
                "items": rnd_items,
            }
            if rnd_failed > 0:
                summary["ok"] = False

    return summary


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
    engine: str = "mtu",
    idle_flush_sec: Optional[float] = None,
    koharu_mcp_url: Optional[str] = None,
    koharu_bin: Optional[str] = None,
    koharu_auto_launch: bool = True,
    export_mtu: bool = False,
    koharu_mode: str = "bridge",
    koharu_bridge_port: int = 18787,
) -> dict[str, Any]:
    """Execute end-to-end extraction, translation, optional inpainting, and rendering."""
    engine_backend = resolve_engine_backend(engine)
    engine_key = str(engine or "mtu").strip().lower()
    if engine_key != "mtu" and (koharu_mcp_url or koharu_bin or not koharu_auto_launch):
        try:
            _ek: dict[str, Any] = {"auto_launch": bool(koharu_auto_launch)}
            if koharu_mcp_url:
                _ek["mcp_url"] = koharu_mcp_url
            if koharu_bin:
                _ek["koharu_bin"] = koharu_bin
            try:
                engine_backend = resolve_engine_backend(engine, **_ek)
            except TypeError:
                if koharu_mcp_url:
                    engine_backend = resolve_engine_backend(engine, mcp_url=koharu_mcp_url)
        except TypeError:
            pass

    mode = str(via or "gemlatch").strip().lower()
    if export_mtu and (engine_key != "koharu" or mode == "agent" or (mode == "cmd" and not translate_cmd and koharu_mode == "external")):
        raise ValueError("--export-mtu requires a synchronous Koharu translation run.")
    project_pipeline = uses_project_artifacts(engine_backend, engine_key)
    concurrent_transport = concurrent and project_pipeline and supports_concurrent(mode)
    if not concurrent_transport and mode not in {"gemlatch", "cdp", "agent", "api", "cmd", "builtin", "manual"}:
        raise ValueError(
            f"Unsupported pipeline translation mode '{via}'. Expected gemlatch, cdp, agent, api, cmd, or builtin."
        )

    if output_dir and not no_render and preset in EXPORT_PRESETS:
        _, paths = select_image_paths(project, pages_spec)
        validate_render_paths(paths, output_dir, EXPORT_PRESETS[preset]["output_format"])

    effective_project = project
    if config_overrides:
        effective_project = dict(project)
        effective_project["config_overrides"] = deep_merge_dict(
            project.get("config_overrides") or {},
            config_overrides,
        )

    if not project_pipeline:
        return _run_generic_engine_pipeline(
            effective_project,
            engine_backend=engine_backend,
            batch_pages=batch_pages,
            max_retries=max_retries,
            export_mtu=export_mtu,
            koharu_mode=koharu_mode,
            koharu_bridge_port=koharu_bridge_port,
            koharu_bin=koharu_bin,
            koharu_auto_launch=koharu_auto_launch,
            koharu_mcp_url=koharu_mcp_url,
            daemon_idle_timeout=daemon_idle_timeout,
            multimodal=multimodal,
            mode=mode,
            target_lang=target_lang,
            prompt_file=prompt_file,
            translate_cmd=translate_cmd,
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
            timeout_sec=timeout_sec,
            gemlatch_timeout_sec=gemlatch_timeout_sec,
            overwrite=overwrite,
            api_provider=api_provider,
            api_model=api_model,
            api_base=api_base,
            config_overrides=config_overrides,
        )

    if mode == "agent":
        from cli_anything.manga_translator.translators.agent.translator import start_agent_session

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

    if concurrent_transport:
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
            engine=engine,
            idle_flush_sec=idle_flush_sec,
        )

    serial_t0 = time.monotonic()
    summary: dict[str, Any] = {"ok": True, "via": mode, "stages": {}}

    if mode == "builtin":
        indices, image_paths = select_image_paths(effective_project, pages_spec)
        if no_render:
            ext_res = run_extract(
                effective_project,
                pages_spec=pages_spec,
                config_overrides=config_overrides,
                overwrite=overwrite,
                timeout_sec=timeout_sec,
                engine=engine,
            )
            summary["stages"]["extract"] = ext_res
            if inpaint:
                inp_res = run_inpaint(
                    effective_project,
                    pages_spec=pages_spec,
                    config_overrides=config_overrides,
                    overwrite=overwrite,
                    timeout_sec=timeout_sec,
                    engine=engine,
                )
                summary["stages"]["inpaint"] = inp_res
                summary["ok"] = bool(ext_res.get("ok")) and bool(inp_res.get("ok"))
            else:
                summary["ok"] = bool(ext_res.get("ok"))
            return summary
        if inpaint:
            inp_res = run_inpaint(
                effective_project,
                pages_spec=pages_spec,
                overwrite=overwrite,
                timeout_sec=timeout_sec,
                engine=engine,
            )
            summary["stages"]["inpaint"] = inp_res
        preset_cfg = EXPORT_PRESETS.get(preset, EXPORT_PRESETS["chinese_png"])
        effective_chinese = False if output_dir else preset_cfg["save_to_chinese_dir"]
        overrides = deep_merge_dict(
            effective_project.get("config_overrides") or {},
            {"translator": {"target_lang": target_lang}},
        )
        bt_res = engine_backend.run_stage(
            "translate_builtin",
            image_paths,
            config_overrides=overrides,
            output_dir=output_dir,
            save_to_chinese_dir=effective_chinese,
            overwrite=overwrite,
            output_format=preset_cfg["output_format"],
            timeout_sec=timeout_sec,
        )
        sync_stage_items_into_project(project, indices, bt_res)
        summary["stages"]["translate_builtin"] = bt_res
        summary["ok"] = bool(bt_res.get("ok"))
        return summary

    ext_t0 = time.monotonic()
    ext_res = run_extract(
        effective_project,
        pages_spec=pages_spec,
        overwrite=overwrite,
        timeout_sec=timeout_sec,
    )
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

    def translate_cmd_stage():
        nonlocal cmd_elapsed_ms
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
                proc = run_utf8_command(
                    translate_cmd, manifest["tsv"],
                    shell=True,
                    timeout=timeout_sec,
                    check=False,
                )
            except (OSError, UnicodeDecodeError, subprocess.SubprocessError) as exc:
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

    def record_translation(trans_res: dict[str, Any], **details: Any) -> None:
        summary["stages"][f"translate_{mode}"] = {
            **details,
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

        options = {"postprocess": True} if mode in {"api", "cdp"} else {}
        summary["stages"]["apply"] = apply_translations(
            project, trans_res["patch"], keep_original_txt=False, **options
        )

    def translate_api():
        from cli_anything.manga_translator.translators.api import translate_via_api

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
        record_translation(trans_res, provider=trans_res["provider"], model=trans_res["model"])

    def translate_gemlatch(**overrides: Any) -> None:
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
            timeout_sec=overrides.pop("timeout_sec", gemlatch_timeout_sec),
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
            **overrides,
        )
        record_translation(trans_res)

    def translate_cdp():
        from cli_anything.manga_translator.translators.cdp.protocol import (
            check_cdp_health,
        )

        cdp_health = check_cdp_health(cdp_port=cdp_port, cdp_url=cdp_url, site=cdp_site)
        if not cdp_health.get("ok"):
            err_code = str(cdp_health.get("error") or "cdp_unreachable")
            err_exit = int(cdp_health.get("exit_code") or 12)
            msg = (
                f"{cdp_health.get('detail')}"
                if err_code == "cdp_remote_forbidden" and cdp_health.get("detail")
                else (
                    f"CDP endpoint not reachable at {cdp_health.get('url')}. "
                    f"Start Chromium/Edge with --remote-debugging-port={cdp_port}."
                )
            )
            raise GemlatchError(
                msg,
                exit_code=err_exit,
                error=err_code,
                details=cdp_health,
            )

        _invoke_cdp_adapter = _make_cdp_invoke_adapter(
            cdp_port=cdp_port,
            cdp_url=cdp_url,
            cdp_site=cdp_site,
            default_timeout_sec=gemlatch_timeout_sec or 240,
        )

        translate_gemlatch(
            timeout_sec=int(gemlatch_timeout_sec or 240), invoke_fn=_invoke_cdp_adapter, skip_gateway_check=True
        )
        summary["stages"]["translate_cdp"].update(concurrent=False, cdp_site=cdp_site)

    handlers = {"cmd": translate_cmd_stage, "api": translate_api, "cdp": translate_cdp, "gemlatch": translate_gemlatch}
    early_result = handlers[mode]()
    if early_result is not None:
        return early_result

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
        inp_res = run_inpaint(
            effective_project,
            pages_spec=pages_spec,
            overwrite=overwrite,
            timeout_sec=timeout_sec,
        )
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


__all__ = [
    "render",
    "run_extract",
    "run_inpaint",
    "run_pipeline",
]
