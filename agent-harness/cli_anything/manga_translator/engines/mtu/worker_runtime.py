# -*- coding: utf-8 -*-
"""Isolated GPU worker runtime for MangaTranslator (persistent JSONL & single-shot stage modes).

All heavy vision/ML dependencies (``torch``, ``cv2``, ``numpy``, ``PIL``,
``manga_translator``) are imported lazily inside runtime functions so this
module remains safe to import in lightweight CLI processes.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import glob as _glob
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Optional

_REAL_STDOUT = sys.stdout
_JSON_PREFIX = "__MT_WORKER_JSON__:"

_WORKFLOW_FLAGS = (
    "load_text",
    "translate_json_only",
    "template",
    "generate_and_export",
    "colorize_only",
    "upscale_only",
    "inpaint_only",
    "replace_translation",
    "export_from_local_json",
)

_TRANSLATOR_SYNC_FLAGS = _WORKFLOW_FLAGS + (
    "save_text",
    "no_save_mask",
    "batch_concurrent",
    "overwrite",
)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base or {})
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _clear_workflow_flags(cli_cfg: dict[str, Any]) -> None:
    for flag in _WORKFLOW_FLAGS:
        cli_cfg[flag] = False


def _load_config_dict(repo_root: Path, overrides: dict[str, Any]) -> dict[str, Any]:
    config_path = repo_root / "config" / "config.json"
    if not config_path.is_file():
        config_path = repo_root / "config" / "config-example.json"
    base_cfg: dict[str, Any] = {}
    if config_path.is_file():
        with open(config_path, "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, dict):
            base_cfg = loaded
    merged = _deep_merge(base_cfg, overrides)
    explicit_verbose = (
        isinstance(overrides, dict)
        and isinstance(overrides.get("cli"), dict)
        and "verbose" in overrides["cli"]
    )
    if not explicit_verbose:
        merged.setdefault("cli", {})
        if isinstance(merged["cli"], dict):
            merged["cli"]["verbose"] = False
    return merged


def _build_translator_config(cfg_dict: dict[str, Any]) -> Any:
    from manga_translator.config import Config

    allowed_keys = {
        "render",
        "upscale",
        "translator",
        "detector",
        "colorizer",
        "inpainter",
        "ocr",
        "cli",
        "force_simple_sort",
        "kernel_size",
        "mask_dilation_offset",
        "use_custom_api_params",
    }
    filtered = {k: v for k, v in cfg_dict.items() if k in allowed_keys}
    return Config.model_validate(filtered)


def _decode_mask_from_json(json_path: Path) -> Any:
    import base64
    import cv2
    import numpy as np

    with open(json_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not data:
        return None
    entry = next(iter(data.values()))
    if not isinstance(entry, dict):
        return None
    mask_raw_data = entry.get("mask_raw")
    if isinstance(mask_raw_data, str) and mask_raw_data:
        img_bytes = base64.b64decode(mask_raw_data)
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if isinstance(mask_raw_data, list) and mask_raw_data:
        return np.array(mask_raw_data, dtype=np.uint8)
    return None


def _raw_mask_sidecar_path(img_path: str) -> Path:
    p = Path(img_path).resolve()
    return p.parent / "manga_translator_work" / "masks" / f"{p.stem}_mask_raw.png"


def _save_raw_mask_sidecar(img_path: str, mask_raw: Any) -> None:
    if mask_raw is None:
        return
    try:
        import cv2
        import numpy as np

        arr = np.asarray(mask_raw, dtype=np.uint8)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        out_path = _raw_mask_sidecar_path(img_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", arr)
        if ok:
            out_path.write_bytes(buf.tobytes())
    except Exception:
        pass


def _load_or_build_raw_mask(img_path: str, img_rgb: Any, loaded_regions: Any, loaded_mask: Any) -> Any:
    import cv2
    import numpy as np

    sidecar = _raw_mask_sidecar_path(img_path)
    if sidecar.is_file():
        try:
            arr = np.frombuffer(sidecar.read_bytes(), dtype=np.uint8)
            raw = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if raw is not None and raw.size > 0:
                return raw
        except Exception:
            pass
    # Fallback for older projects without _mask_raw.png: draw tight region polygons
    # instead of passing the 20px-dilated refined mask as mask_raw.
    try:
        h, w = img_rgb.shape[:2]
        poly_mask = np.zeros((h, w), dtype=np.uint8)
        polygons = []
        for reg in (loaded_regions or []):
            lines = getattr(reg, "lines", None)
            if lines is not None:
                for poly in lines:
                    polygons.append(np.asarray(poly, dtype=np.int32).reshape((-1, 1, 2)))
        if polygons:
            cv2.fillPoly(poly_mask, polygons, 255)
            return poly_mask
    except Exception:
        pass
    return loaded_mask


def _has_original_txt(image_path: str) -> list[str]:
    p = Path(image_path)
    originals_dir = p.parent / "manga_translator_work" / "originals"
    if not originals_dir.is_dir():
        return []
    return [str(hit) for hit in sorted(originals_dir.glob(f"{_glob.escape(p.stem)}_original.*")) if hit.is_file()]


def _configure_stderr_logging() -> None:
    sys.stdout = sys.stderr
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.INFO)
    logging.getLogger("manga_translator").setLevel(logging.INFO)


def _configure_file_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_handle = open(log_file, "a", encoding="utf-8", buffering=1)
    sys.stdout = log_handle
    sys.stderr = log_handle
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    handler = logging.StreamHandler(log_handle)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.INFO)
    logging.getLogger("manga_translator").setLevel(logging.INFO)


def _emit_json(payload: dict[str, Any]) -> None:
    line = json.dumps(payload, ensure_ascii=False)
    _REAL_STDOUT.write(f"{_JSON_PREFIX}{line}\n")
    _REAL_STDOUT.flush()


def _configure_engine(
    repo_root: Path,
    stage: str,
    config_overrides: dict[str, Any],
    *,
    overwrite: bool = True,
    output_format: Optional[str] = None,
    translator: Any = None,
    current_sig: Optional[str] = None,
) -> tuple[Any, str, Any, dict[str, Any]]:
    """Build stage config and instantiate/reuse a ``MangaTranslator`` engine."""
    from manga_translator.manga_translator import MangaTranslator

    cfg_dict = _load_config_dict(repo_root, config_overrides)
    cli_cfg = cfg_dict.setdefault("cli", {})
    _clear_workflow_flags(cli_cfg)
    cli_cfg["overwrite"] = overwrite
    if output_format:
        cli_cfg["format"] = str(output_format).lstrip(".")

    if stage == "extract":
        cli_cfg["template"] = True
        cli_cfg["save_text"] = True
        cli_cfg["no_save_mask"] = False
        cli_cfg["batch_concurrent"] = False
    elif stage == "inpaint":
        cli_cfg["inpaint_only"] = True
        cli_cfg["save_text"] = True
        cli_cfg["batch_concurrent"] = False
    elif stage == "render":
        cli_cfg["load_text"] = True
        cli_cfg["save_text"] = True
        cli_cfg["batch_concurrent"] = False
    elif stage == "translate_builtin":
        cli_cfg["save_text"] = True

    config = _build_translator_config(cfg_dict)
    translator_params = dict(cli_cfg)
    translator_params.update(cfg_dict)
    if stage == "extract":
        translator_params["template"] = True
        translator_params["save_text"] = True
        translator_params["no_save_mask"] = False
    elif stage == "inpaint":
        translator_params["inpaint_only"] = True
        translator_params["save_text"] = True
    elif stage == "render":
        translator_params["load_text"] = True
        translator_params["save_text"] = True
    elif stage == "translate_builtin":
        translator_params["save_text"] = True

    font_family = (cfg_dict.get("render") or {}).get("font_family")
    if font_family:
        translator_params["font_family"] = font_family

    sig = json.dumps(
        {
            "detector": (cfg_dict.get("detector") or {}),
            "ocr": (cfg_dict.get("ocr") or {}),
            "inpainter": (cfg_dict.get("inpainter") or {}),
            "upscale": (cfg_dict.get("upscale") or {}),
            "font_family": font_family,
        },
        sort_keys=True,
        default=str,
    )
    if translator is None or sig != current_sig:
        translator = MangaTranslator(params=translator_params)
        current_sig = sig
    else:
        translator.params = translator_params

    for flag in _TRANSLATOR_SYNC_FLAGS:
        if flag in cli_cfg:
            setattr(translator, flag, bool(cli_cfg[flag]))
    if "format" in cli_cfg:
        translator.format = cli_cfg.get("format")

    return translator, current_sig, config, cli_cfg


async def _execute_stage_async(
    translator: Any,
    config: Any,
    cli_cfg: dict[str, Any],
    *,
    repo_root: Path,
    stage: str,
    image_paths: list[str],
    output_dir: Optional[str] = None,
    save_to_chinese_dir: Optional[bool] = None,
    overwrite: bool = True,
    logger: Optional[logging.Logger] = None,
) -> dict[str, Any]:
    """Execute one stage request (fast-inpaint path + translate_batch path)."""
    from manga_translator.utils import Context, load_image, open_pil_image
    from manga_translator.utils.path_manager import (
        find_inpainted_path,
        find_json_path,
        get_inpainted_path,
    )

    effective_chinese = save_to_chinese_dir
    if output_dir and save_to_chinese_dir is None:
        effective_chinese = False
    effective_chinese = bool(effective_chinese)

    default_output_folder = str(Path(output_dir).resolve()) if output_dir else str(repo_root / "result")
    Path(default_output_folder).mkdir(parents=True, exist_ok=True)
    input_folders = {str(Path(p).resolve().parent) for p in image_paths}
    save_info = {
        "output_folder": default_output_folder,
        "input_folders": input_folders,
        "format": cli_cfg.get("format"),
        "overwrite": overwrite,
        "save_to_source_dir": bool(cli_cfg.get("save_to_source_dir", False)),
        "save_to_chinese_dir": effective_chinese,
    }

    if stage == "render" and logger is not None:
        for img_path in image_paths:
            stale = _has_original_txt(img_path)
            if stale:
                logger.warning(
                    "original.txt still exists before render for %s: %s",
                    img_path,
                    stale,
                )

    items_by_path: dict[str, dict[str, Any]] = {}
    succeeded = 0
    skipped = 0
    failed = 0
    fast_paths: list[str] = []
    batch_paths: list[str] = []

    if stage == "inpaint":
        for img_path in image_paths:
            j_path = find_json_path(img_path)
            if j_path and Path(j_path).is_file():
                try:
                    decoded = _decode_mask_from_json(Path(j_path))
                except Exception:
                    decoded = None
                if decoded is not None:
                    fast_paths.append(img_path)
                    continue
            batch_paths.append(img_path)
    else:
        batch_paths = list(image_paths)

    for img_path in fast_paths:
        t_item = time.perf_counter()
        j_path = find_json_path(img_path)
        target_inpainted = get_inpainted_path(img_path, create_dir=True)
        if not overwrite and os.path.exists(target_inpainted):
            skipped += 1
            items_by_path[img_path] = {
                "image_path": img_path,
                "json_path": j_path,
                "inpainted_path": target_inpainted,
                "output_path": None,
                "ok": True,
                "skipped": True,
                "error": None,
                "mode": "fast",
                "elapsed_ms": round((time.perf_counter() - t_item) * 1000.0, 2),
            }
            continue
        try:
            loaded_regions, loaded_mask, mask_is_refined, _sfs, _str, _fails = (
                translator._load_text_and_regions_from_file(img_path, config)
            )
            if loaded_mask is None:
                batch_paths.append(img_path)
                continue
            pil_img = open_pil_image(img_path, eager=True)
            try:
                img_rgb, _ = load_image(pil_img)
            finally:
                pil_img.close()
            ctx = Context()
            ctx.image_name = img_path
            ctx.img_rgb = img_rgb
            ctx.text_regions = loaded_regions or []
            ctx.bubble_mask = None
            if mask_is_refined:
                ctx.mask = loaded_mask
                ctx.mask_raw = _load_or_build_raw_mask(img_path, img_rgb, ctx.text_regions, loaded_mask)
            else:
                ctx.mask_raw = loaded_mask
                if bool(getattr(config.ocr, "limit_mask_dilation_to_bubble_mask", False)) or bool(
                    getattr(config.ocr, "use_model_bubble_repair_intersection", False)
                ):
                    translator._prime_bubble_detection_cache(config, ctx)
                ctx.mask = await translator._run_mask_refinement(config, ctx)
            inpainted_img = await translator._run_inpainting(config, ctx)
            saved_path = translator._save_inpainted_image(img_path, inpainted_img)
            item_meta = {
                "mode": "fast",
                "mask_is_refined": bool(mask_is_refined),
                "inpainter": str(getattr(getattr(config, "inpainter", None), "inpainter", "")),
                "solid_fill_pure_bubbles": bool(
                    getattr(getattr(config, "inpainter", None), "solid_fill_pure_bubbles", False)
                ),
                "elapsed_ms": round((time.perf_counter() - t_item) * 1000.0, 2),
            }
            if saved_path:
                succeeded += 1
                items_by_path[img_path] = {
                    "image_path": img_path,
                    "json_path": j_path,
                    "inpainted_path": saved_path,
                    "output_path": None,
                    "ok": True,
                    "error": None,
                    **item_meta,
                }
            else:
                failed += 1
                items_by_path[img_path] = {
                    "image_path": img_path,
                    "json_path": j_path,
                    "inpainted_path": None,
                    "output_path": None,
                    "ok": False,
                    "error": "Failed to save inpainted image",
                    **item_meta,
                }
        except Exception as exc:
            if logger is not None:
                logger.exception("Fast inpaint failed for %s", img_path)
            traceback.print_exc(file=sys.stderr)
            failed += 1
            items_by_path[img_path] = {
                "image_path": img_path,
                "json_path": j_path,
                "inpainted_path": None,
                "output_path": None,
                "ok": False,
                "error": str(exc),
                "mode": "fast",
                "elapsed_ms": round((time.perf_counter() - t_item) * 1000.0, 2),
            }

    if batch_paths:
        t_batch = time.perf_counter()
        try:
            images_with_configs = [(p, config) for p in batch_paths]
            contexts = await translator.translate_batch(images_with_configs, save_info=save_info)
            batch_elapsed_ms = round((time.perf_counter() - t_batch) * 1000.0, 2)
            per_item_ms = round(batch_elapsed_ms / max(1, len(batch_paths)), 2)
            for idx, img_path in enumerate(batch_paths):
                ctx = contexts[idx] if idx < len(contexts) else None
                j_path = find_json_path(img_path)
                inp_path = find_inpainted_path(img_path)
                out_path = None
                ctx_ok = False
                ctx_skipped = False
                err_msg = None
                extra_meta: dict[str, Any] = {"elapsed_ms": per_item_ms}
                if stage == "extract":
                    extra_meta["detector"] = str(getattr(getattr(config, "detector", None), "detector", ""))
                    extra_meta["ocr"] = str(getattr(getattr(config, "ocr", None), "ocr", ""))
                elif stage == "inpaint":
                    extra_meta["mode"] = "batch"
                    extra_meta["inpainter"] = str(getattr(getattr(config, "inpainter", None), "inpainter", ""))
                    extra_meta["solid_fill_pure_bubbles"] = bool(
                        getattr(getattr(config, "inpainter", None), "solid_fill_pure_bubbles", False)
                    )
                elif stage in {"render", "translate_builtin"}:
                    extra_meta["renderer"] = str(getattr(getattr(config, "render", None), "renderer", ""))
                    extra_meta["layout_mode"] = str(getattr(getattr(config, "render", None), "layout_mode", ""))
                    extra_meta["font_family"] = str(getattr(getattr(config, "render", None), "font_family", "") or "")
                if ctx is not None:
                    if stage == "extract":
                        tr_list = getattr(ctx, "text_regions", None)
                        if tr_list is not None:
                            extra_meta["regions_count"] = len(tr_list)
                        img_rgb = getattr(ctx, "img_rgb", None)
                        if img_rgb is not None and hasattr(img_rgb, "shape") and len(img_rgb.shape) >= 2:
                            extra_meta["image_size"] = [int(img_rgb.shape[1]), int(img_rgb.shape[0])]
                    if stage == "extract" and getattr(ctx, "mask_raw", None) is not None:
                        _save_raw_mask_sidecar(img_path, getattr(ctx, "mask_raw", None))
                    out_path = getattr(ctx, "output_path", None)
                    ctx_skipped = bool(getattr(ctx, "skipped", False))
                    err_val = getattr(ctx, "translation_error", None) or getattr(ctx, "error", None)
                    err_msg = str(err_val) if err_val else None
                    ctx_ok = (
                        bool(getattr(ctx, "success", False))
                        or ctx_skipped
                        or (stage == "extract" and bool(j_path))
                        or (stage == "inpaint" and bool(inp_path))
                        or (stage in {"render", "translate_builtin"} and bool(out_path))
                    )
                    if err_msg and not ctx_skipped:
                        ctx_ok = False
                else:
                    err_msg = "translate_batch returned no context"

                if ctx_skipped:
                    skipped += 1
                elif ctx_ok:
                    succeeded += 1
                else:
                    failed += 1
                items_by_path[img_path] = {
                    "image_path": img_path,
                    "json_path": j_path,
                    "inpainted_path": inp_path,
                    "output_path": out_path,
                    "ok": bool(ctx_ok),
                    "skipped": ctx_skipped,
                    "error": err_msg,
                    **extra_meta,
                }
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            for img_path in batch_paths:
                failed += 1
                items_by_path[img_path] = {
                    "image_path": img_path,
                    "json_path": find_json_path(img_path),
                    "inpainted_path": find_inpainted_path(img_path),
                    "output_path": None,
                    "ok": False,
                    "error": str(exc),
                    "elapsed_ms": round((time.perf_counter() - t_batch) * 1000.0, 2),
                }

    ordered_items = [items_by_path[p] for p in image_paths if p in items_by_path]
    return {
        "ok": failed == 0,
        "stage": stage,
        "processed": len(ordered_items),
        "succeeded": succeeded,
        "skipped": skipped,
        "failed": failed,
        "items": ordered_items,
    }


def run_persistent_worker(repo_root: Path) -> None:
    """Serve JSONL stage requests over stdin/stdout reusing one GPU engine instance."""
    _configure_stderr_logging()
    resolved_root = Path(repo_root).resolve()
    if str(resolved_root) not in sys.path:
        sys.path.insert(0, str(resolved_root))

    translator = None
    current_sig: Optional[str] = None
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    logger = logging.getLogger("cli_anything.backend")

    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except Exception as exc:
                _emit_json({"ok": False, "error": f"Invalid JSON request: {exc}", "items": []})
                continue

            if req.get("cmd") == "shutdown":
                _emit_json({"ok": True, "cmd": "shutdown"})
                break

            stage = req.get("stage", "extract")
            image_paths = list(req.get("image_paths") or [])
            config_overrides = req.get("config_overrides") or {}
            output_dir = req.get("output_dir")
            save_to_chinese_dir = req.get("save_to_chinese_dir")
            overwrite = bool(req.get("overwrite", True))
            output_format = req.get("output_format")

            try:
                translator, current_sig, config, cli_cfg = _configure_engine(
                    resolved_root,
                    stage,
                    config_overrides,
                    overwrite=overwrite,
                    output_format=output_format,
                    translator=translator,
                    current_sig=current_sig,
                )
                result = loop.run_until_complete(
                    _execute_stage_async(
                        translator,
                        config,
                        cli_cfg,
                        repo_root=resolved_root,
                        stage=stage,
                        image_paths=image_paths,
                        output_dir=output_dir,
                        save_to_chinese_dir=save_to_chinese_dir,
                        overwrite=overwrite,
                        logger=logger,
                    )
                )
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                result = {
                    "ok": False,
                    "stage": stage,
                    "processed": 0,
                    "succeeded": 0,
                    "skipped": 0,
                    "failed": len(image_paths),
                    "error": str(exc),
                    "items": [],
                }
            _emit_json(result)
    finally:
        try:
            loop.close()
        except Exception:
            pass


async def _run_stage_payload(payload: dict[str, Any]) -> dict[str, Any]:
    repo_root = Path(payload["repo_root"]).resolve()
    stage = payload["stage"]
    image_paths = list(payload.get("image_paths") or [])
    config_overrides = payload.get("config_overrides") or {}
    output_dir = payload.get("output_dir")
    save_to_chinese_dir = payload.get("save_to_chinese_dir")
    overwrite = bool(payload.get("overwrite", True))
    output_format = payload.get("output_format")
    log_file = Path(payload["log_file"])

    _configure_file_logging(log_file)
    logger = logging.getLogger("cli_anything.backend")
    logger.info("Starting backend stage=%s images=%d", stage, len(image_paths))

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    translator, _sig, config, cli_cfg = _configure_engine(
        repo_root,
        stage,
        config_overrides,
        overwrite=overwrite,
        output_format=output_format,
    )
    result = await _execute_stage_async(
        translator,
        config,
        cli_cfg,
        repo_root=repo_root,
        stage=stage,
        image_paths=image_paths,
        output_dir=output_dir,
        save_to_chinese_dir=save_to_chinese_dir,
        overwrite=overwrite,
        logger=logger,
    )
    result["log_file"] = str(log_file)
    return result


def run_stage_cli(payload_path: Path, result_path: Path) -> None:
    """Execute one isolated batch stage from a JSON payload file."""
    with open(payload_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    try:
        result = asyncio.run(_run_stage_payload(payload))
    except Exception as exc:
        log_file = Path(payload.get("log_file", result_path.with_suffix(".log")))
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as handle:
            handle.write("\n" + traceback.format_exc() + "\n")
        result = {
            "ok": False,
            "stage": payload.get("stage", ""),
            "processed": 0,
            "succeeded": 0,
            "skipped": 0,
            "failed": len(payload.get("image_paths") or []),
            "log_file": str(log_file),
            "error": str(exc),
            "items": [],
        }
    with open(result_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="MTU isolated GPU worker runtime")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--persistent",
        action="store_true",
        help="Run in persistent JSONL stdin/stdout worker mode.",
    )
    mode.add_argument(
        "--stage",
        action="store_true",
        help="Run a single batch stage from --payload and write --result.",
    )
    parser.add_argument("--repo-root", default=None, help="Repository root for --persistent mode.")
    parser.add_argument("--payload", default=None, help="JSON payload path for --stage mode.")
    parser.add_argument("--result", default=None, help="JSON result output path for --stage mode.")
    parser.add_argument("positional", nargs="*", help="Optional positional arguments.")
    args = parser.parse_args(argv)

    if args.persistent:
        root_arg = args.repo_root or (args.positional[0] if args.positional else None)
        if not root_arg:
            parser.error("--persistent requires --repo-root <path> or a positional repo_root")
        run_persistent_worker(Path(root_arg))
        return

    payload_arg = args.payload or (args.positional[0] if len(args.positional) >= 1 else None)
    result_arg = args.result or (args.positional[1] if len(args.positional) >= 2 else None)
    if not payload_arg or not result_arg:
        parser.error("--stage requires --payload <path> and --result <path>")
    run_stage_cli(Path(payload_arg), Path(result_arg))


if __name__ == "__main__":
    main()
