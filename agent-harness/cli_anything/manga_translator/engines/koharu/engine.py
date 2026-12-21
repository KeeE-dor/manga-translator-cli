"""Koharu 0.127.x MCP EngineBackend and EngineSession implementation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Optional

from cli_anything.manga_translator.contracts.models import (
    EngineCapabilities,
    HealthStatus,
    TextBlock,
)
from cli_anything.manga_translator.engines.koharu.launcher import (
    KoharuConfigOverlay,
    ensure_koharu_ready,
    is_default_koharu_mcp_url,
)
from cli_anything.manga_translator.engines.koharu.openai_bridge import (
    DEFAULT_KOHARU_BRIDGE_PORT,
    KoharuOpenAiBridge,
)

DEFAULT_KOHARU_MCP_URL: str = "http://127.0.0.1:7878/mcp"


def _load_koharu_core() -> dict[str, Any]:
    """Lazily import ``cli_anything.koharu.core.*`` helpers so missing harness never crashes import."""
    from cli_anything.koharu.core import edit as koharu_edit
    from cli_anything.koharu.core import export as koharu_export
    from cli_anything.koharu.core import mcp_client as koharu_mcp
    from cli_anything.koharu.core import pipeline as koharu_pipeline
    from cli_anything.koharu.core import project as koharu_project

    return {
        "KoharuMcpClient": koharu_mcp.KoharuMcpClient,
        "KoharuMcpError": koharu_mcp.KoharuMcpError,
        "get_project": koharu_project.get_project,
        "import_paths": koharu_project.import_paths,
        "extract_page_ids": koharu_project.extract_page_ids,
        "run_stages": koharu_pipeline.run_stages,
        "wait_run": koharu_pipeline.wait_run,
        "get_page": koharu_edit.get_page,
        "extract_page_blocks": koharu_edit.extract_page_blocks,
        "apply_ops": koharu_edit.apply_ops,
        "export_pages": koharu_export.export_pages,
    }


def _norm_image_key(image_path: str | Path) -> str:
    return str(Path(str(image_path)).expanduser().resolve())


def _bounds_to_xyxy(bounds: Any) -> Optional[tuple[float, float, float, float]]:
    if isinstance(bounds, (list, tuple)) and len(bounds) == 4:
        try:
            x1, y1, x2, y2 = (float(v) for v in bounds)
            return (x1, y1, x2, y2)
        except (TypeError, ValueError):
            return None
    if isinstance(bounds, dict):
        try:
            x = float(bounds.get("x", 0.0))
            y = float(bounds.get("y", 0.0))
            if "width" in bounds and "height" in bounds:
                return (x, y, x + float(bounds["width"]), y + float(bounds["height"]))
            if "x2" in bounds and "y2" in bounds:
                return (x, y, float(bounds["x2"]), float(bounds["y2"]))
        except (TypeError, ValueError):
            return None
    return None


def _match_project_pages(
    project_payload: dict[str, Any],
    image_paths: list[str],
    extract_page_ids_fn: Callable[[dict[str, Any]], list[Any]],
) -> tuple[dict[str, Any], list[Any]]:
    """Match resolved image paths to existing Koharu page IDs when metadata is present."""
    page_ids = extract_page_ids_fn(project_payload)
    mapping: dict[str, Any] = {}
    pages = project_payload.get("pages") if isinstance(project_payload, dict) else None
    if not isinstance(pages, list):
        return mapping, page_ids

    by_resolved: dict[str, Any] = {}
    by_name: dict[str, Any] = {}
    for item in pages:
        if not isinstance(item, dict):
            continue
        pid = item.get("id")
        if pid is None:
            pid = item.get("page")
        if pid is None:
            pid = item.get("page_id")
        if pid is None:
            continue
        for key in ("path", "source_path", "file", "source"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                try:
                    by_resolved[_norm_image_key(val)] = pid
                except OSError:
                    by_resolved[val.strip()] = pid
                by_name[Path(val.strip()).name.lower()] = pid
        for key in ("name", "filename", "title"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                by_name[Path(val.strip()).name.lower()] = pid

    for raw_path in image_paths:
        norm = _norm_image_key(raw_path)
        if norm in by_resolved:
            mapping[norm] = by_resolved[norm]
        else:
            fname = Path(norm).name.lower()
            if fname in by_name:
                mapping[norm] = by_name[fname]

    return mapping, page_ids


def _convert_blocks(raw_blocks: list[dict[str, Any]], page_id: Any) -> list[TextBlock]:
    blocks: list[TextBlock] = []
    for blk in raw_blocks:
        if not isinstance(blk, dict):
            continue
        bounds = blk.get("bounds")
        blocks.append(
            TextBlock(
                text=str(blk.get("text") or ""),
                translation=str(blk.get("translation") or ""),
                xyxy=_bounds_to_xyxy(bounds),
                metadata={
                    "layer_id": blk.get("layer_id"),
                    "page_id": page_id,
                    "bounds": bounds,
                },
            )
        )
    return blocks


class KoharuSession:
    """Long-lived Koharu MCP session implementing ``contracts.protocols.EngineSession``."""

    def __init__(
        self,
        mcp_url: str = DEFAULT_KOHARU_MCP_URL,
        *,
        timeout_sec: float = 3600.0,
        client: Optional[Any] = None,
        koharu_bin: Optional[str] = None,
        auto_launch: bool = True,
    ) -> None:
        self._core = _load_koharu_core()
        self.mcp_url: str = str(mcp_url or DEFAULT_KOHARU_MCP_URL)
        self.timeout_sec: float = float(timeout_sec)
        self.client: Any = (
            client
            if client is not None
            else self._core["KoharuMcpClient"](self.mcp_url, timeout_sec=min(self.timeout_sec, 120.0))
        )
        self.koharu_bin: Optional[str] = koharu_bin
        self.auto_launch: bool = bool(auto_launch)
        self.image_to_page_id: dict[str, Any] = {}
        self.project_imported: bool = False
        self._blocks_cache: dict[str, list[TextBlock]] = {}

    def __enter__(self) -> "KoharuSession":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False

    def close(self) -> None:
        return None

    def _ensure_page_id(self, image_path: str) -> Any:
        norm = _norm_image_key(image_path)
        if norm in self.image_to_page_id:
            return self.image_to_page_id[norm]

        get_project = self._core["get_project"]
        extract_page_ids = self._core["extract_page_ids"]
        import_paths = self._core["import_paths"]

        try:
            proj_before = get_project(self.client)
        except Exception as exc:
            err_msg = str(exc).lower()
            if self.auto_launch and ("no project" in err_msg or "connect" in err_msg or "unreachable" in err_msg):
                ensure_koharu_ready(
                    self.client,
                    [norm],
                    koharu_bin=Path(self.koharu_bin) if self.koharu_bin else None,
                    restart_for_config=False,
                    startup_timeout_sec=min(self.timeout_sec, 45.0),
                )
                proj_before = get_project(self.client)
            else:
                raise
        matched, before_ids = _match_project_pages(proj_before, [norm], extract_page_ids)
        if norm in matched:
            self.image_to_page_id[norm] = matched[norm]
            return matched[norm]

        import_paths(self.client, [norm])
        self.project_imported = True

        proj_after = get_project(self.client)
        matched_after, after_ids = _match_project_pages(proj_after, [norm], extract_page_ids)
        if norm in matched_after:
            page_id = matched_after[norm]
        else:
            before_set = set(before_ids)
            new_ids = [pid for pid in after_ids if pid not in before_set]
            if new_ids:
                page_id = new_ids[-1]
            elif after_ids:
                page_id = after_ids[-1]
            else:
                raise RuntimeError(f"Koharu project reported no pages after importing {norm}.")

        self.image_to_page_id[norm] = page_id
        return page_id

    def extract_page(
        self,
        image_path: str,
        *,
        overwrite: bool = True,
        config_overrides: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        page_id = self._ensure_page_id(image_path)
        run_res = self._core["run_stages"](
            self.client,
            ["detect", "recognize"],
            target={"pages": [page_id]},
        )
        run_id = run_res.get("run") if isinstance(run_res, dict) else None
        if run_id is not None:
            self._core["wait_run"](self.client, run_id, timeout_sec=self.timeout_sec)

        page_doc = self._core["get_page"](self.client, page_id)
        raw_blocks = self._core["extract_page_blocks"](page_doc)
        self._blocks_cache[_norm_image_key(image_path)] = _convert_blocks(raw_blocks, page_id)
        return {
            "ok": True,
            "image_path": image_path,
            "page_id": page_id,
            "blocks": raw_blocks,
        }

    def read_page_blocks(self, image_path: str) -> list[TextBlock]:
        norm = _norm_image_key(image_path)
        if norm in self._blocks_cache:
            return list(self._blocks_cache[norm])
        page_id = self._ensure_page_id(image_path)
        page_doc = self._core["get_page"](self.client, page_id)
        raw_blocks = self._core["extract_page_blocks"](page_doc)
        blocks = _convert_blocks(raw_blocks, page_id)
        self._blocks_cache[norm] = blocks
        return list(blocks)

    def apply_translations(
        self,
        project: dict[str, Any],
        patch: dict[str, Any],
    ) -> dict[str, Any]:
        pages = project.get("pages") or []
        patch_pages = (patch or {}).get("pages") or {}
        ops: list[dict[str, Any]] = []

        for raw_pidx, page_map in patch_pages.items():
            try:
                pidx = int(raw_pidx)
            except (TypeError, ValueError):
                continue
            if not (0 <= pidx < len(pages)) or not isinstance(page_map, dict):
                continue
            img_path = str(pages[pidx].get("image_path") or "")
            if not img_path:
                continue
            blocks = self.read_page_blocks(img_path)
            for raw_rid, val in page_map.items():
                try:
                    rid = int(raw_rid)
                except (TypeError, ValueError):
                    continue
                if not (0 <= rid < len(blocks)):
                    continue
                blk = blocks[rid]
                tr_text = (
                    str(val.get("translation") or "")
                    if isinstance(val, dict)
                    else str(val or "")
                )
                blk.translation = tr_text
                layer_id = blk.metadata.get("layer_id")
                if layer_id is None:
                    continue
                ops.append(
                    {
                        "op": "set_text",
                        "layer": layer_id,
                        "text": tr_text,
                    }
                )

        if ops:
            self._core["apply_ops"](
                self.client,
                "Apply manga-translator-cli translations",
                ops,
            )

        return {
            "ok": True,
            "applied_regions": len(ops),
            "ops_count": len(ops),
        }

    def inpaint_page(
        self,
        image_path: str,
        *,
        overwrite: bool = True,
        config_overrides: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        page_id = self._ensure_page_id(image_path)
        run_res = self._core["run_stages"](
            self.client,
            ["inpaint"],
            target={"pages": [page_id]},
        )
        run_id = run_res.get("run") if isinstance(run_res, dict) else None
        if run_id is not None:
            self._core["wait_run"](self.client, run_id, timeout_sec=self.timeout_sec)
        return {
            "ok": True,
            "image_path": image_path,
            "page_id": page_id,
        }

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
        page_id = self._ensure_page_id(image_path)
        if output_dir:
            dest_dir = Path(output_dir).expanduser().resolve()
        else:
            dest_dir = Path(image_path).expanduser().resolve().parent / "Chinese"
        dest_dir.mkdir(parents=True, exist_ok=True)
        export_res = self._core["export_pages"](
            self.client,
            dest_dir,
            fmt=output_format or "png",
            pages=[page_id],
        )
        return {
            "ok": True,
            "image_path": image_path,
            "page_id": page_id,
            "output_dir": str(dest_dir),
            "export": export_res,
        }


class KoharuEngine:
    """Modular ``EngineBackend`` adapter for Koharu 0.127.x via Streamable HTTP MCP."""

    name: str = "koharu"
    CAPABILITIES: EngineCapabilities = EngineCapabilities(
        name="koharu",
        supports_extract=True,
        supports_inpaint=True,
        supports_render=True,
        supports_builtin_translate=True,
        supports_persistent_session=True,
        supports_gpu=True,
        supports_concurrent_pages=False,
        supports_inpaint_stage=True,
        supports_external_edit=True,
        supports_openai_bridge=True,
        output_formats=("png", "jpg", "jpeg", "webp", "avif", "jxl", "psd", "cbz", "pdf"),
    )

    def __init__(
        self,
        mcp_url: Optional[str] = None,
        timeout_sec: float = 60.0,
        bridge_port: int = DEFAULT_KOHARU_BRIDGE_PORT,
        mode: str = "bridge",
        koharu_bin: Optional[str] = None,
        auto_launch: bool = True,
        auto_configure_bridge: bool = True,
    ) -> None:
        self.mcp_url: str = str(
            mcp_url or os.environ.get("KOHARU_MCP_URL") or DEFAULT_KOHARU_MCP_URL
        ).strip()
        self.timeout_sec: float = float(timeout_sec)
        self.bridge_port: int = int(bridge_port)
        self.mode: str = str(mode or "bridge").strip().lower()
        self.koharu_bin: Optional[str] = koharu_bin
        self.auto_launch: bool = bool(auto_launch)
        self.auto_configure_bridge: bool = bool(auto_configure_bridge)

    def capabilities(self) -> EngineCapabilities:
        return self.CAPABILITIES

    def health_check(self) -> HealthStatus:
        try:
            core = _load_koharu_core()
        except ImportError as exc:
            return HealthStatus(
                ok=False,
                backend=self.name,
                detail="cli-anything-koharu package is not installed.",
                error="koharu_harness_missing",
                exit_code=2,
                extra={"mcp_url": self.mcp_url, "reason": str(exc)},
            )

        try:
            client = core["KoharuMcpClient"](
                self.mcp_url,
                timeout_sec=min(self.timeout_sec, 10.0),
            )
            hc = client.health_check()
            project_open = False
            page_count = 0
            try:
                proj = core["get_project"](client)
                project_open = True
                page_count = len(core["extract_page_ids"](proj))
            except Exception:
                project_open = False

            server_info = hc.get("server_info") if isinstance(hc, dict) else {}
            detail = f"MCP reachable at {self.mcp_url} (tools={hc.get('tool_count', 0)}, pages={page_count})"
            return HealthStatus(
                ok=True,
                backend=self.name,
                detail=detail,
                error=None,
                exit_code=0,
                extra={
                    "mcp_url": self.mcp_url,
                    "tool_count": hc.get("tool_count", 0),
                    "server_info": server_info,
                    "project_open": project_open,
                    "page_count": page_count,
                },
            )
        except Exception as exc:
            return HealthStatus(
                ok=False,
                backend=self.name,
                detail=str(exc),
                error=str(getattr(exc, "error", None) or "koharu_mcp_unreachable"),
                exit_code=int(getattr(exc, "exit_code", 1) or 1),
                extra={"mcp_url": self.mcp_url},
            )

    check_health = health_check

    def open_session(
        self,
        *,
        config_overrides: Optional[dict[str, Any]] = None,
        timeout_sec: int = 3600,
    ) -> KoharuSession:
        return KoharuSession(
            self.mcp_url,
            timeout_sec=float(timeout_sec),
            koharu_bin=self.koharu_bin,
            auto_launch=self.auto_launch,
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
        stage_key = str(stage or "").strip().lower()
        if stage_key not in {"extract", "inpaint", "render"}:
            raise ValueError(
                f"Unsupported Koharu stage '{stage}'. Expected extract, inpaint, or render."
            )

        items: list[dict[str, Any]] = []
        failed = 0
        with self.open_session(config_overrides=config_overrides, timeout_sec=timeout_sec) as session:
            for img_path in image_paths:
                if stage_key == "extract":
                    res = session.extract_page(
                        img_path,
                        overwrite=overwrite,
                        config_overrides=config_overrides,
                    )
                elif stage_key == "inpaint":
                    res = session.inpaint_page(
                        img_path,
                        overwrite=overwrite,
                        config_overrides=config_overrides,
                    )
                else:
                    res = session.render_page(
                        img_path,
                        output_dir=output_dir,
                        save_to_chinese_dir=save_to_chinese_dir,
                        output_format=output_format,
                        overwrite=overwrite,
                        config_overrides=config_overrides,
                    )
                items.append(res)
                if not bool(res.get("ok", True)):
                    failed += 1

        return {
            "ok": failed == 0,
            "engine": self.name,
            "stage": stage_key,
            "processed": len(image_paths) - failed,
            "failed": failed,
            "items": items,
        }

    def run_bridge_pipeline(
        self,
        image_paths: list[str],
        *,
        translate_fn: Callable[[str, Optional[list[str]], bool], Any],
        supports_continue_chat: bool = False,
        multimodal: bool = False,
        inpaint: bool = True,
        no_render: bool = False,
        output_dir: Optional[str] = None,
        save_to_chinese_dir: bool = True,
        output_format: str = "png",
        bridge_port: Optional[int] = None,
        timeout_sec: int = 3600,
        log_path: Optional[Path] = None,
        target_lang: str = "CHS",
        auto_launch: Optional[bool] = None,
        auto_configure_bridge: Optional[bool] = None,
        koharu_bin: Optional[str] = None,
        koharu_config_path: Optional[Path] = None,
    ) -> dict[str, Any]:
        """Run Koharu native pipeline with a local OpenAI-compatible translation bridge."""
        if not image_paths:
            raise ValueError("image_paths must be non-empty for Koharu bridge pipeline.")

        core = _load_koharu_core()
        eff_port = self.bridge_port if bridge_port is None else int(bridge_port)
        eff_auto_launch = self.auto_launch if auto_launch is None else bool(auto_launch)
        eff_auto_configure = (
            self.auto_configure_bridge
            if auto_configure_bridge is None
            else bool(auto_configure_bridge)
        )
        eff_koharu_bin = koharu_bin if koharu_bin is not None else self.koharu_bin
        norm_paths = [_norm_image_key(p) for p in image_paths]
        is_default_endpoint = is_default_koharu_mcp_url(self.mcp_url)

        with KoharuOpenAiBridge(
            translate_fn=translate_fn,
            port=eff_port,
            supports_continue_chat=supports_continue_chat,
            multimodal=multimodal,
            log_path=log_path,
        ) as bridge:
            client = core["KoharuMcpClient"](
                self.mcp_url,
                timeout_sec=min(float(timeout_sec), 120.0),
            )

            probe_reachable = False
            probe_project_open = False
            if eff_auto_launch or koharu_config_path is not None:
                try:
                    client.health_check()
                    probe_reachable = True
                    try:
                        core["get_project"](client)
                        probe_project_open = True
                    except Exception:
                        probe_project_open = False
                except Exception:
                    probe_reachable = False
                    probe_project_open = False

            # Guard: do not disturb an already-ready fake/custom MCP server on a non-default port.
            if not is_default_endpoint and probe_reachable and probe_project_open:
                overlay_enabled = bool(eff_auto_configure and koharu_config_path is not None)
                should_launch = False
            else:
                overlay_enabled = bool(
                    eff_auto_configure and (is_default_endpoint or koharu_config_path is not None)
                )
                should_launch = bool(eff_auto_launch)

            auto_launch_info: dict[str, Any] = {
                "launched": False,
                "restarted": False,
                "opened_via_cli": False,
                "config_patched": False,
                "config_restored": False,
            }

            with KoharuConfigOverlay(
                config_path=koharu_config_path,
                bridge_port=eff_port,
                target_lang=target_lang,
                enabled=overlay_enabled,
            ) as overlay:
                auto_launch_info["config_patched"] = bool(overlay.enabled and overlay.changed)
                if should_launch:
                    ready_info = ensure_koharu_ready(
                        client,
                        norm_paths,
                        koharu_bin=Path(eff_koharu_bin) if eff_koharu_bin else None,
                        restart_for_config=bool(overlay.enabled and overlay.changed),
                        startup_timeout_sec=min(float(timeout_sec), 45.0),
                    )
                    auto_launch_info.update(ready_info)
                else:
                    client.health_check()

                proj_before = core["get_project"](client)
                matched_before, before_ids = _match_project_pages(
                    proj_before,
                    norm_paths,
                    core["extract_page_ids"],
                )

                imported_res: Any = None
                if (
                    auto_launch_info.get("opened_via_cli")
                    and len(before_ids) >= len(norm_paths)
                    and len(matched_before) < len(norm_paths)
                ):
                    missing_paths: list[str] = []
                    matched_after = matched_before
                    after_ids = before_ids
                    target_page_ids: list[Any] = list(before_ids[-len(norm_paths):])
                else:
                    missing_paths = [p for p in norm_paths if p not in matched_before]
                    if missing_paths:
                        imported_res = core["import_paths"](client, missing_paths)
                        proj_after = core["get_project"](client)
                        matched_after, after_ids = _match_project_pages(
                            proj_after,
                            norm_paths,
                            core["extract_page_ids"],
                        )
                    else:
                        matched_after = matched_before
                        after_ids = before_ids

                    before_set = set(before_ids)
                    new_ids = [pid for pid in after_ids if pid not in before_set]
                    new_iter = iter(new_ids)
                    target_page_ids = []
                    for p in norm_paths:
                        if p in matched_after:
                            target_page_ids.append(matched_after[p])
                        else:
                            nxt = next(new_iter, None)
                            if nxt is not None:
                                target_page_ids.append(nxt)
                    if not target_page_ids:
                        target_page_ids = list(after_ids[-len(norm_paths):]) if after_ids else []
                if not target_page_ids:
                    raise RuntimeError("Koharu project has no target pages after import.")

                stages_list = ["detect", "recognize"] + (["inpaint"] if inpaint else []) + ["translate"]
                run_res = core["run_stages"](
                    client,
                    stages_list,
                    target={"pages": target_page_ids},
                )
                run_id = run_res.get("run") if isinstance(run_res, dict) else None
                wait_res: dict[str, Any] = {"run": run_id, "status": "done", "events": []}
                if run_id is not None:
                    wait_res = core["wait_run"](client, run_id, timeout_sec=float(timeout_sec))

                stage_summary: dict[str, Any] = {
                    "auto_launch": auto_launch_info,
                    "import": {
                        "ok": True,
                        "imported_count": len(missing_paths),
                        "page_ids": list(target_page_ids),
                        "result": imported_res,
                    },
                    "koharu_run": {
                        "ok": True,
                        "stages": stages_list,
                        "run": run_id,
                        "status": wait_res.get("status", "done"),
                        "events_count": len(wait_res.get("events") or []),
                    },
                }

                if not no_render:
                    if output_dir:
                        dest_dir = Path(output_dir).expanduser().resolve()
                    else:
                        dest_dir = Path(norm_paths[0]).parent / "Chinese"
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    export_res = core["export_pages"](
                        client,
                        dest_dir,
                        fmt=output_format or "png",
                        pages=target_page_ids,
                    )
                    stage_summary["export"] = {
                        "ok": True,
                        "output_dir": str(dest_dir),
                        "format": output_format or "png",
                        "page_ids": list(target_page_ids),
                        "result": export_res,
                    }

            auto_launch_info["config_restored"] = bool(overlay.restored) if overlay.enabled else True
            bridge_url = bridge.base_url
            bridge_stats = bridge.stats

        return {
            "ok": True,
            "engine": self.name,
            "koharu_mode": "bridge",
            "bridge_url": bridge_url,
            "bridge_stats": bridge_stats,
            "page_ids": target_page_ids,
            "stages": stage_summary,
        }


__all__ = [
    "DEFAULT_KOHARU_MCP_URL",
    "KoharuEngine",
    "KoharuSession",
]
