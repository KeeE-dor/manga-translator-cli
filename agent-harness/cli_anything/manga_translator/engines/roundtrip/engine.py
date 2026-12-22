"""RoundtripEngine implementing EngineBackend for white-guide Gemini image roundtrip."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Callable, Optional

from cli_anything.manga_translator.contracts.models import EngineCapabilities, HealthStatus
from cli_anything.manga_translator.engines.roundtrip.composite import (
    align_returned_image,
    composite_direct_patches,
    match_returned_files,
)
from cli_anything.manga_translator.engines.roundtrip.guide import (
    build_guide_image,
    detect_regions_auto,
)

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})


def _load_rgb(path: Path) -> Any:
    import numpy as np
    from PIL import Image

    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _save_rgb(rgb: Any, out_path: Path, fmt: str = "png") -> Path:
    from PIL import Image

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    pil_fmt = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG", "webp": "WEBP"}.get(
        str(fmt or "png").strip().lower(),
        "PNG",
    )
    img = Image.fromarray(rgb, mode="RGB")
    save_kwargs: dict[str, Any] = {}
    if pil_fmt in {"JPEG", "WEBP"}:
        save_kwargs["quality"] = 95
    img.save(tmp_path, format=pil_fmt, **save_kwargs)
    tmp_path.replace(out_path)
    return out_path


def _resolve_work_dir(image_paths: list[str | Path], work_dir: Optional[str | Path]) -> Path:
    if work_dir is not None:
        return Path(work_dir).expanduser().resolve()
    if image_paths:
        return Path(image_paths[0]).expanduser().resolve().parent / "manga_translator_work"
    return Path.cwd() / "manga_translator_work"


class _RoundtripSession:
    """Minimal EngineSession stub for protocol compliance."""

    def __init__(self, engine: "RoundtripEngine") -> None:
        self._engine = engine

    def __enter__(self) -> "_RoundtripSession":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False

    def close(self) -> None:
        return None

    def extract_page(
        self,
        image_path: str,
        *,
        overwrite: bool = True,
        config_overrides: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        return self._engine.export_guides([image_path])

    def inpaint_page(
        self,
        image_path: str,
        *,
        overwrite: bool = True,
        config_overrides: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        raise NotImplementedError("RoundtripEngine does not run a separate inpaint stage.")

    def render_page(
        self,
        image_path: str,
        *,
        output_dir: Optional[str] = None,
        save_to_chinese_dir: bool = True,
        output_format: Optional[str] = None,
        overwrite: bool = True,
        config_overrides: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        raise NotImplementedError("Use roundtrip apply or run_image_roundtrip_pipeline for rendering.")


class RoundtripEngine:
    """Pluggable image-roundtrip engine (white guide -> Gemini Web -> SIFT align & direct composite)."""

    name: str = "roundtrip"
    CAPABILITIES: EngineCapabilities = EngineCapabilities(
        name="roundtrip",
        supports_extract=True,
        supports_inpaint=False,
        supports_render=True,
        supports_image_roundtrip=True,
        output_formats=("png", "jpg", "jpeg", "webp"),
    )

    def __init__(
        self,
        *,
        detector: str = "auto",
        koharu_mcp_url: Optional[str] = None,
        **_kwargs: Any,
    ) -> None:
        self.detector = str(detector or "auto").strip().lower()
        self.koharu_mcp_url = koharu_mcp_url

    def capabilities(self) -> EngineCapabilities:
        return self.CAPABILITIES

    def health_check(self) -> HealthStatus:
        missing = [
            pkg
            for pkg in ("cv2", "numpy", "PIL")
            if importlib.util.find_spec(pkg) is None
        ]
        if missing:
            return HealthStatus(
                ok=False,
                backend=self.name,
                detail=f"Missing required dependencies for roundtrip engine: {', '.join(missing)}",
                error="missing_dependencies",
                exit_code=1,
                extra={"missing": missing},
            )
        return HealthStatus(
            ok=True,
            backend=self.name,
            detail="cv2, numpy, and PIL are available for roundtrip engine.",
            extra={"detector": self.detector},
        )

    def run_stage(
        self,
        stage: str,
        image_paths: list[str],
        *,
        config_overrides: Optional[dict[str, Any]] = None,
        output_dir: Optional[str] = None,
        save_to_chinese_dir: bool = True,
        output_format: Optional[str] = None,
        overwrite: bool = True,
        timeout_sec: int = 3600,
    ) -> dict[str, Any]:
        if str(stage).strip().lower() == "extract":
            return self.export_guides(image_paths)
        raise NotImplementedError(
            f"RoundtripEngine does not support standalone stage '{stage}'. "
            "Use `pipeline run --engine roundtrip --via cdp|manual` or `roundtrip export|apply`."
        )

    def open_session(
        self,
        *,
        config_overrides: Optional[dict[str, Any]] = None,
        timeout_sec: int = 3600,
    ) -> _RoundtripSession:
        return _RoundtripSession(self)

    def export_guides(
        self,
        image_paths: list[str | Path],
        work_dir: Optional[str | Path] = None,
        *,
        detector: str = "auto",
        prompt: Optional[str] = None,
        koharu_mcp_url: Optional[str] = None,
    ) -> dict[str, Any]:
        """Export white-background guide images, region manifests, and prompt.txt."""
        eff_detector = str(detector or self.detector or "auto").strip().lower()
        eff_koharu = koharu_mcp_url if koharu_mcp_url is not None else self.koharu_mcp_url
        wdir = _resolve_work_dir(image_paths, work_dir)
        guide_dir = wdir / "roundtrip" / "01_guide"
        guide_dir.mkdir(parents=True, exist_ok=True)

        pages_out: list[dict[str, Any]] = []
        final_prompt = ""
        for raw_path in image_paths:
            img_path = Path(raw_path).expanduser().resolve()
            regions, det_used = detect_regions_auto(
                img_path,
                detector=eff_detector,
                koharu_mcp_url=eff_koharu,
            )
            src_rgb = _load_rgb(img_path)
            guide_rgb, _coverage, manifest, prompt_text = build_guide_image(
                src_rgb,
                regions,
                prompt=prompt,
            )
            page_file = guide_dir / f"{img_path.stem}.prompt.txt"
            page_file.write_text(prompt_text + "\n", encoding="utf-8")
            if not pages_out:
                final_prompt = prompt_text

            guide_png = guide_dir / f"{img_path.stem}.png"
            _save_rgb(guide_rgb, guide_png, fmt="png")

            manifest_payload = {
                "image_path": str(img_path),
                "stem": img_path.stem,
                "detector": det_used,
                "guide_path": str(guide_png),
                **manifest,
            }
            manifest_json = guide_dir / f"{img_path.stem}.json"
            manifest_json.write_text(
                json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            pages_out.append(
                {
                    "image_path": str(img_path),
                    "stem": img_path.stem,
                    "detector": det_used,
                    "region_count": len(manifest["regions"]),
                    "guide_path": str(guide_png),
                    "manifest_path": str(manifest_json),
                    "prompt_file": str(page_file),
                }
            )

        prompt_file = guide_dir / "prompt.txt"
        if len(pages_out) != 1:
            from cli_anything.manga_translator.engines.roundtrip.guide import DEFAULT_ROUNDTRIP_PROMPT

            final_prompt = str(prompt).strip() if prompt and str(prompt).strip() else DEFAULT_ROUNDTRIP_PROMPT
        prompt_file.write_text(final_prompt + "\n", encoding="utf-8")

        return {
            "ok": True,
            "engine": self.name,
            "work_dir": str(wdir),
            "guide_dir": str(guide_dir),
            "prompt_file": str(prompt_file),
            "exported": len(pages_out),
            "pages": pages_out,
        }

    def apply_returned(
        self,
        image_paths: list[str | Path],
        returned_dir_or_map: str | Path | dict[str, str | Path],
        *,
        output_dir: Optional[str | Path] = None,
        save_to_chinese_dir: bool = True,
        output_format: str = "png",
        detector: str = "auto",
        koharu_mcp_url: Optional[str] = None,
        work_dir: Optional[str | Path] = None,
        feather_px: int = 3,
    ) -> dict[str, Any]:
        """Match returned images, align via SIFT+RANSAC, composite directly, and save outputs."""
        eff_detector = str(detector or self.detector or "auto").strip().lower()
        eff_koharu = koharu_mcp_url if koharu_mcp_url is not None else self.koharu_mcp_url
        wdir = _resolve_work_dir(image_paths, work_dir)
        guide_dir = wdir / "roundtrip" / "01_guide"
        orig_paths = [Path(p).expanduser().resolve() for p in image_paths]

        if isinstance(returned_dir_or_map, dict):
            returned_map = {str(k): Path(v).expanduser().resolve() for k, v in returned_dir_or_map.items()}
        else:
            rdir = Path(returned_dir_or_map).expanduser().resolve()
            ret_files = sorted(
                p for p in rdir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
            ) if rdir.is_dir() else []
            returned_map = match_returned_files(ret_files, orig_paths)

        ext = str(output_format or "png").strip().lower().lstrip(".")
        if ext not in {"png", "jpg", "jpeg", "webp"}:
            ext = "png"

        applied_pages: list[dict[str, Any]] = []
        failed_pages: list[dict[str, Any]] = []
        unmatched_pages: list[str] = []

        for img_path in orig_paths:
            stem = img_path.stem
            ret_path = (
                returned_map.get(str(img_path))
                or returned_map.get(img_path.name)
                or returned_map.get(stem)
            )
            if ret_path is None or not ret_path.is_file():
                unmatched_pages.append(stem)
                failed_pages.append(
                    {"stem": stem, "image_path": str(img_path), "error": "unmatched_returned_file"}
                )
                continue

            regions: list[dict[str, Any]] = []
            det_used = eff_detector
            manifest_json = guide_dir / f"{stem}.json"
            if manifest_json.is_file():
                try:
                    mdata = json.loads(manifest_json.read_text(encoding="utf-8"))
                    if isinstance(mdata, dict) and isinstance(mdata.get("regions"), list):
                        regions = mdata["regions"]
                        det_used = str(mdata.get("detector") or det_used)
                except Exception:
                    regions = []
            if not regions:
                regions, det_used = detect_regions_auto(
                    img_path,
                    detector=eff_detector,
                    koharu_mcp_url=eff_koharu,
                )

            try:
                src_rgb = _load_rgb(img_path)
                ret_rgb = _load_rgb(ret_path)
                aligned_rgb, align_meta = align_returned_image(src_rgb, ret_rgb, regions)
                composited_rgb = composite_direct_patches(
                    src_rgb,
                    aligned_rgb,
                    regions,
                    feather_px=feather_px,
                )

                if output_dir is not None:
                    out_path = Path(output_dir).expanduser().resolve() / f"{stem}.{ext}"
                elif save_to_chinese_dir:
                    out_path = img_path.parent / "Chinese" / f"{stem}.{ext}"
                else:
                    out_path = wdir / "roundtrip" / "03_output" / f"{stem}.{ext}"

                _save_rgb(composited_rgb, out_path, fmt=ext)
                applied_pages.append(
                    {
                        "stem": stem,
                        "image_path": str(img_path),
                        "returned_path": str(ret_path),
                        "output_path": str(out_path),
                        "detector": det_used,
                        "region_count": len(regions),
                        "alignment": align_meta,
                    }
                )
            except Exception as exc:
                failed_pages.append(
                    {
                        "stem": stem,
                        "image_path": str(img_path),
                        "returned_path": str(ret_path),
                        "error": str(exc),
                    }
                )

        report_dir = wdir / "roundtrip"
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / "roundtrip_report.json"
        report_payload = {
            "ok": len(failed_pages) == 0 and len(applied_pages) > 0,
            "engine": self.name,
            "applied": len(applied_pages),
            "failed": len(failed_pages),
            "unmatched_pages": unmatched_pages,
            "pages": applied_pages,
            "failed_pages": failed_pages,
            "report_path": str(report_path),
        }
        report_path.write_text(
            json.dumps(report_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return report_payload

    def run_image_roundtrip_pipeline(
        self,
        image_paths: list[str | Path],
        *,
        via: str = "cdp",
        image_translate_fn: Optional[Callable[..., Any]] = None,
        output_dir: Optional[str | Path] = None,
        save_to_chinese_dir: bool = True,
        output_format: str = "png",
        detector: str = "auto",
        prompt: Optional[str] = None,
        max_retries: int = 2,
        timeout_sec: int = 300,
        overwrite: bool = False,
        koharu_mcp_url: Optional[str] = None,
        work_dir: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """Run full roundtrip pipeline in ``cdp`` (automated) or ``manual`` (export-only) mode."""
        mode = str(via or "cdp").strip().lower()
        if mode not in {"cdp", "manual"}:
            raise ValueError(
                f"Roundtrip engine only supports --via cdp or --via manual (got '{via}')."
            )

        wdir = _resolve_work_dir(image_paths, work_dir)
        export_res = self.export_guides(
            image_paths,
            wdir,
            detector=detector,
            prompt=prompt,
            koharu_mcp_url=koharu_mcp_url,
        )
        returned_dir = wdir / "roundtrip" / "02_returned"

        if mode == "manual":
            input_dir_str = str(Path(image_paths[0]).expanduser().resolve().parent) if image_paths else "."
            return {
                "ok": True,
                "engine": self.name,
                "via": "manual",
                "status": "awaiting_manual_returns",
                "guide_dir": export_res["guide_dir"],
                "prompt_file": export_res["prompt_file"],
                "returned_dir": str(returned_dir),
                "next_command": (
                    f'manga-translator-cli roundtrip apply "{input_dir_str}" '
                    f'--returned-dir "{returned_dir}"'
                ),
                "stages": {"export_guides": export_res},
            }

        if image_translate_fn is None or not callable(image_translate_fn):
            raise ValueError("image_translate_fn callback is required for roundtrip --via cdp.")

        returned_dir.mkdir(parents=True, exist_ok=True)

        returned_map: dict[str, Path] = {}
        succeeded_paths: list[Path] = []
        cached_pages: list[str] = []
        generated_pages: list[str] = []
        image_quality = {}
        cdp_failed_pages: list[dict[str, Any]] = []
        attempts = max(1, int(max_retries) + 1)

        for entry in export_res.get("pages") or []:
            stem = str(entry["stem"])
            img_path = Path(entry["image_path"])
            guide_png = Path(entry["guide_path"])
            prompt_text = Path(entry["prompt_file"]).read_text(encoding="utf-8").strip()
            returned_png = returned_dir / f"{stem}.png"

            if returned_png.is_file() and returned_png.stat().st_size > 0 and not overwrite:
                returned_map[stem] = returned_png
                succeeded_paths.append(img_path)
                cached_pages.append(stem)
                continue

            last_err = ""
            ok_page = False
            for _attempt in range(attempts):
                try:
                    result = image_translate_fn(
                        guide_png,
                        prompt_text,
                        returned_png,
                        timeout_sec=int(timeout_sec),
                    )
                    if returned_png.is_file() and returned_png.stat().st_size > 0:
                        if isinstance(result, dict) and result.get("image_quality"):
                            image_quality[stem] = result["image_quality"]
                        ok_page = True
                        break
                    last_err = "image_translate_fn did not write returned image"
                except Exception as exc:
                    last_err = str(exc)

            if ok_page:
                returned_map[stem] = returned_png
                succeeded_paths.append(img_path)
                generated_pages.append(stem)
            else:
                cdp_failed_pages.append(
                    {
                        "stem": stem,
                        "image_path": str(img_path),
                        "guide_path": str(guide_png),
                        "error": last_err or "cdp_image_failed",
                    }
                )

        if succeeded_paths:
            apply_res = self.apply_returned(
                succeeded_paths,
                returned_map,
                output_dir=output_dir,
                save_to_chinese_dir=save_to_chinese_dir,
                output_format=output_format,
                detector=detector,
                koharu_mcp_url=koharu_mcp_url,
                work_dir=wdir,
            )
        else:
            report_path = wdir / "roundtrip" / "roundtrip_report.json"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            apply_res = {
                "ok": False,
                "engine": self.name,
                "applied": 0,
                "failed": len(cdp_failed_pages),
                "unmatched_pages": [],
                "pages": [],
                "failed_pages": [],
                "report_path": str(report_path),
            }

        all_failed = [*cdp_failed_pages, *(apply_res.get("failed_pages") or [])]
        report_path = Path(apply_res["report_path"])
        final_report = {
            **apply_res,
            "via": "cdp",
            "cached_pages": cached_pages,
            "generated_pages": generated_pages,
            "image_quality": image_quality,
            "failed_pages": all_failed,
            "failed": len(all_failed),
            "ok": len(all_failed) == 0 and int(apply_res.get("applied") or 0) > 0,
        }
        report_path.write_text(
            json.dumps(final_report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        return {
            "ok": final_report["ok"],
            "engine": self.name,
            "via": "cdp",
            "guide_dir": export_res["guide_dir"],
            "returned_dir": str(returned_dir),
            "report_path": str(report_path),
            "cached_pages": cached_pages,
            "generated_pages": generated_pages,
            "image_quality": image_quality,
            "applied": final_report["applied"],
            "failed_pages": all_failed,
            "pages": apply_res.get("pages") or [],
            "stages": {
                "export_guides": export_res,
                "translate_cdp_image": {
                    "ok": len(cdp_failed_pages) == 0,
                    "generated": len(generated_pages),
                    "cached": len(cached_pages),
                    "failed": len(cdp_failed_pages),
                },
                "apply_returned": apply_res,
            },
        }
