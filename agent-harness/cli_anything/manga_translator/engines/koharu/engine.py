"""Koharu 0.127.x MCP EngineBackend and EngineSession implementation."""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from cli_anything.manga_translator.contracts.models import (
    EngineCapabilities,
    HealthStatus,
    TextBlock,
)
from cli_anything.manga_translator.engines.koharu.agent_daemon import (
    http_agent_request,
    is_pid_alive,
    pick_available_loopback_port,
    spawn_koharu_agent_daemon,
    terminate_pid,
    wait_pid_exit,
)
from cli_anything.manga_translator.engines.koharu.launcher import (
    KoharuConfigOverlay,
    ensure_koharu_ready,
    preflight_mcp_launch,
    is_default_koharu_mcp_url,
)
from cli_anything.manga_translator.engines.koharu.openai_bridge import (
    DEFAULT_KOHARU_BRIDGE_PORT,
    KoharuOpenAiBridge,
)

DEFAULT_KOHARU_MCP_URL: str = "http://127.0.0.1:7878/mcp"
KOHARU_AGENT_SESSION_FILENAME: str = "koharu_agent_session.json"
LEGACY_AGENT_SESSION_FILENAME: str = "agent_session.json"
KOHARU_AGENT_BATCHES_DIRNAME: str = "koharu_agent_batches"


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
    by_stem: dict[str, Any] = {}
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
                p_val = Path(val.strip())
                by_name[p_val.name.lower()] = pid
                by_stem[p_val.stem.lower()] = pid
        for key in ("name", "filename", "title"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                p_val = Path(val.strip())
                by_name[p_val.name.lower()] = pid
                by_stem[p_val.stem.lower()] = pid
                by_stem[val.strip().lower()] = pid

    for raw_path in image_paths:
        norm = _norm_image_key(raw_path)
        if norm in by_resolved:
            mapping[norm] = by_resolved[norm]
        else:
            p_norm = Path(norm)
            fname = p_norm.name.lower()
            fstem = p_norm.stem.lower()
            if fname in by_name:
                mapping[norm] = by_name[fname]
            elif fstem in by_stem:
                mapping[norm] = by_stem[fstem]

    return mapping, page_ids


def _extract_created_page_ids(import_result: Any) -> list[Any]:
    """Extract newly created page IDs returned by Koharu's ``import`` MCP tool.

    Supports Koharu 0.127.2 ``Change`` objects (``{"created": [{"kind": "page", "id": ...}]}``)
    as well as legacy/mock payloads (``{"imported": [...]}``, ``{"pages": [...]}``, etc.).
    """
    if isinstance(import_result, dict) and isinstance(import_result.get("created"), list):
        created_out: list[Any] = []
        for item in import_result["created"]:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind") or "").strip().lower()
            has_page_key = "page" in item
            if kind == "page" or has_page_key:
                pid = item.get("id")
                if pid is None and isinstance(item.get("page"), dict):
                    pid = item["page"].get("id")
                if pid is None and not isinstance(item.get("page"), dict):
                    pid = item.get("page")
                if pid is None:
                    pid = item.get("page_id")
                if pid is not None:
                    created_out.append(pid)
        if created_out:
            return created_out

    candidates: Any = None
    if isinstance(import_result, dict):
        for key in ("pages", "page_ids", "imported", "ids"):
            if isinstance(import_result.get(key), list):
                candidates = import_result[key]
                break
    elif isinstance(import_result, list):
        candidates = import_result

    if not isinstance(candidates, list):
        return []

    out: list[Any] = []
    for item in candidates:
        if isinstance(item, dict):
            pid = item.get("id")
            if pid is None:
                pid = item.get("page")
            if pid is None:
                pid = item.get("page_id")
            if pid is not None:
                out.append(pid)
        elif item is not None:
            out.append(item)
    return out


def _match_pages_via_get_page(
    client: Any,
    get_page_fn: Optional[Callable[[Any, Any], Any]],
    page_ids: list[Any],
    image_paths: list[str],
) -> dict[str, Any]:
    """Match image paths to Koharu page IDs by inspecting ``get_page(pid)`` metadata (path/name/stem)."""
    if not callable(get_page_fn) or not page_ids or not image_paths:
        return {}

    by_resolved: dict[str, Any] = {}
    by_name: dict[str, Any] = {}
    by_stem: dict[str, Any] = {}
    for pid in page_ids:
        try:
            page_payload = get_page_fn(client, pid)
        except Exception:
            continue
        if not isinstance(page_payload, dict):
            continue
        meta_dicts = [page_payload]
        if isinstance(page_payload.get("page"), dict):
            meta_dicts.append(page_payload["page"])
        for meta in meta_dicts:
            for key in ("path", "source_path", "file", "source"):
                val = meta.get(key)
                if isinstance(val, str) and val.strip():
                    try:
                        by_resolved[_norm_image_key(val)] = pid
                    except OSError:
                        by_resolved[val.strip()] = pid
                    p_val = Path(val.strip())
                    by_name[p_val.name.lower()] = pid
                    by_stem[p_val.stem.lower()] = pid
            for key in ("name", "filename", "title"):
                val = meta.get(key)
                if isinstance(val, str) and val.strip():
                    p_val = Path(val.strip())
                    by_name[p_val.name.lower()] = pid
                    by_stem[p_val.stem.lower()] = pid
                    by_stem[val.strip().lower()] = pid

    mapping: dict[str, Any] = {}
    for raw_path in image_paths:
        norm = _norm_image_key(raw_path)
        if norm in by_resolved:
            mapping[norm] = by_resolved[norm]
        else:
            p_norm = Path(norm)
            fname = p_norm.name.lower()
            fstem = p_norm.stem.lower()
            if fname in by_name:
                mapping[norm] = by_name[fname]
            elif fstem in by_stem:
                mapping[norm] = by_stem[fstem]
    return mapping


def _resolve_page_ids_via_get_page(
    client: Any,
    core: dict[str, Any],
    page_ids: list[Any],
    image_paths: list[str],
) -> dict[str, Any]:
    """Compatibility wrapper calling ``_match_pages_via_get_page``."""
    return _match_pages_via_get_page(client, core.get("get_page"), page_ids, image_paths)


def _import_and_resolve_pages(
    client: Any,
    core: dict[str, Any],
    norm_paths: list[str],
    *,
    chunk_size: int = 50,
    opened_via_cli: bool = False,
) -> tuple[list[Any], int, Any]:
    """Ensure all ``norm_paths`` exist in Koharu and resolve their exact page IDs.

    Imports missing paths in chunks of ``chunk_size`` (default 50) and never falls back
    blindly to ``after_ids[-1]`` when a page cannot be matched.
    """
    get_project = core["get_project"]
    extract_page_ids = core["extract_page_ids"]
    import_paths = core["import_paths"]

    proj_before = get_project(client)
    matched, before_ids = _match_project_pages(proj_before, norm_paths, extract_page_ids)

    unmatched_before = [p for p in norm_paths if p not in matched]
    if unmatched_before and before_ids:
        via_get_page = _resolve_page_ids_via_get_page(client, core, before_ids, unmatched_before)
        matched.update(via_get_page)

    if opened_via_cli and norm_paths and norm_paths[0] not in matched and len(before_ids) == 1:
        matched[norm_paths[0]] = before_ids[0]

    missing = [p for p in norm_paths if p not in matched]
    imported_count = 0
    last_import_res: Any = None
    prev_ids = list(before_ids)
    eff_chunk = max(1, int(chunk_size))

    for start in range(0, len(missing), eff_chunk):
        chunk = missing[start : start + eff_chunk]
        chunk_res = import_paths(client, chunk)
        last_import_res = chunk_res
        imported_count += len(chunk)

        created_ids = _extract_created_page_ids(chunk_res)
        proj_after = get_project(client)
        chunk_matched, after_ids = _match_project_pages(proj_after, chunk, extract_page_ids)
        matched.update(chunk_matched)

        prev_set = set(prev_ids)
        diff_ids = [pid for pid in after_ids if pid not in prev_set]
        if created_ids:
            seen_created = set(created_ids)
            candidate_new_ids = list(created_ids) + [pid for pid in diff_ids if pid not in seen_created]
        else:
            candidate_new_ids = diff_ids

        still_unmatched = [p for p in chunk if p not in matched]
        if still_unmatched and candidate_new_ids:
            via_get_page = _resolve_page_ids_via_get_page(client, core, candidate_new_ids, still_unmatched)
            matched.update(via_get_page)

        used_ids = set(matched.values())
        remaining_new = [pid for pid in candidate_new_ids if pid not in used_ids]
        new_iter = iter(remaining_new)
        for p in chunk:
            if p not in matched:
                nxt = next(new_iter, None)
                if nxt is not None:
                    matched[p] = nxt

        prev_ids = list(after_ids)

    unresolved = [p for p in norm_paths if p not in matched]
    if unresolved:
        raise RuntimeError(
            f"Koharu could not resolve page IDs for {len(unresolved)} image(s): "
            f"{', '.join(Path(p).name for p in unresolved[:5])}"
        )

    target_page_ids = [matched[p] for p in norm_paths]
    return target_page_ids, imported_count, last_import_res


def _convert_blocks(raw_blocks: list[dict[str, Any]], page_id: Any) -> list[TextBlock]:
    blocks: list[TextBlock] = []
    for blk in raw_blocks:
        if not isinstance(blk, dict):
            continue
        bounds = blk.get("bounds")
        meta: dict[str, Any] = {
            "layer_id": blk.get("layer_id"),
            "page_id": page_id,
            "bounds": bounds,
        }
        for key in (
            "direction",
            "font_size",
            "fg_color",
            "bg_color",
            "stroke_width",
            "alignment",
            "angle",
            "bounds_issue",
            "page_size",
        ):
            if key in blk and blk[key] is not None:
                meta[key] = blk[key]
        blocks.append(
            TextBlock(
                text=str(blk.get("text") or ""),
                translation=str(blk.get("translation") or ""),
                xyxy=_bounds_to_xyxy(bounds),
                metadata=meta,
            )
        )
    return blocks


def _export_mtu(core, client, paths, ids):
    from .mtu_export import export_pages

    def read(page_id):
        doc = core["get_page"](client, page_id)
        return _convert_blocks(core["extract_page_blocks"](doc), page_id)

    return export_pages((path, read(pid)) for path, pid in zip(paths, ids, strict=True))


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
        opened_via_cli = False

        try:
            get_project(self.client)
        except Exception as exc:
            err_msg = str(exc).lower()
            if self.auto_launch and ("no project" in err_msg or "connect" in err_msg or "unreachable" in err_msg):
                ready = ensure_koharu_ready(
                    self.client,
                    [norm],
                    koharu_bin=Path(self.koharu_bin) if self.koharu_bin else None,
                    restart_for_config=False,
                    startup_timeout_sec=min(self.timeout_sec, 45.0),
                )
                opened_via_cli = bool(ready.get("opened_via_cli"))
            else:
                raise

        page_ids, imported_count, _ = _import_and_resolve_pages(
            self.client,
            self._core,
            [norm],
            chunk_size=50,
            opened_via_cli=opened_via_cli,
        )
        if imported_count > 0:
            self.project_imported = True

        page_id = page_ids[0]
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

    def export_clean_inpainted_page(
        self,
        image_path: str,
        dest_dir: Path,
    ) -> Optional[Path]:
        """Export a clean inpainted PNG BEFORE translations are applied to Koharu."""
        page_id = self._ensure_page_id(image_path)
        page_dir = Path(dest_dir).expanduser().resolve() / f"clean_{uuid.uuid4().hex[:10]}"
        page_dir.mkdir(parents=True, exist_ok=True)
        export_res = self._core["export_pages"](
            self.client,
            page_dir,
            fmt="png",
            pages=[page_id],
        )
        if isinstance(export_res, dict):
            for key in ("files", "paths", "exported_files"):
                raw_files = export_res.get(key)
                if isinstance(raw_files, list):
                    for item in raw_files:
                        cand = Path(str(item))
                        if cand.is_file():
                            return cand.resolve()
        png_files = sorted(page_dir.glob("*.png"))
        if png_files:
            return png_files[0].resolve()
        any_files = sorted(p for p in page_dir.iterdir() if p.is_file())
        if any_files:
            return any_files[0].resolve()
        return None

    def export_mtu_pages(
        self,
        page_items: Any,
        *,
        clean_inpainted_map: Optional[dict[str, Path | str]] = None,
        rendered_output_dir: Optional[Path | str] = None,
        target_lang: str = "CHS",
    ) -> dict[str, Any]:
        """Delegate editable MTU export to ``engines.koharu.mtu_export.export_pages``."""
        from .mtu_export import export_pages

        return export_pages(
            page_items,
            clean_inpainted_map=clean_inpainted_map,
            rendered_output_dir=rendered_output_dir,
            target_lang=target_lang,
        )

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
        supports_agent_bridge=True,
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
        koharu_config_path: Optional[str | Path] = None,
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
        raw_cfg = koharu_config_path or os.environ.get("KOHARU_CONFIG_PATH")
        self.koharu_config_path: Optional[Path] = Path(raw_cfg).expanduser() if raw_cfg else None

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
        export_mtu: bool = False,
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

            if should_launch and not probe_reachable:
                preflight_mcp_launch(client)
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

                target_page_ids, imported_count, imported_res = _import_and_resolve_pages(
                    client,
                    core,
                    norm_paths,
                    chunk_size=50,
                    opened_via_cli=bool(auto_launch_info.get("opened_via_cli")),
                )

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
                        "imported_count": imported_count,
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

                if export_mtu:
                    stage_summary["export_mtu"] = _export_mtu(core, client, norm_paths, target_page_ids)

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

    def run_builtin_pipeline(
        self,
        image_paths: list[str],
        *,
        inpaint: bool = True,
        no_render: bool = False,
        output_dir: Optional[str] = None,
        save_to_chinese_dir: bool = True,
        output_format: str = "png",
        timeout_sec: int = 3600,
        auto_launch: Optional[bool] = None,
        koharu_bin: Optional[str] = None,
        export_mtu: bool = False,
    ) -> dict[str, Any]:
        """Run Koharu's native pipeline using Koharu's own configured built-in translator."""
        if not image_paths:
            raise ValueError("image_paths must be non-empty for Koharu builtin pipeline.")

        core = _load_koharu_core()
        eff_auto_launch = self.auto_launch if auto_launch is None else bool(auto_launch)
        eff_koharu_bin = koharu_bin if koharu_bin is not None else self.koharu_bin
        norm_paths = [_norm_image_key(p) for p in image_paths]
        is_default_endpoint = is_default_koharu_mcp_url(self.mcp_url)

        client = core["KoharuMcpClient"](
            self.mcp_url,
            timeout_sec=min(float(timeout_sec), 120.0),
        )

        probe_reachable = False
        probe_project_open = False
        if eff_auto_launch:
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

        should_launch = bool(
            eff_auto_launch and (is_default_endpoint or not (probe_reachable and probe_project_open))
        )

        auto_launch_info: dict[str, Any] = {
            "launched": False,
            "restarted": False,
            "opened_via_cli": False,
        }
        if should_launch:
            ready_info = ensure_koharu_ready(
                client,
                norm_paths,
                koharu_bin=Path(eff_koharu_bin) if eff_koharu_bin else None,
                restart_for_config=False,
                startup_timeout_sec=min(float(timeout_sec), 45.0),
            )
            auto_launch_info.update(ready_info)
        else:
            client.health_check()

        target_page_ids, imported_count, imported_res = _import_and_resolve_pages(
            client,
            core,
            norm_paths,
            chunk_size=50,
            opened_via_cli=bool(auto_launch_info.get("opened_via_cli")),
        )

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
                "imported_count": imported_count,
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

        if export_mtu:
            stage_summary["export_mtu"] = _export_mtu(core, client, norm_paths, target_page_ids)

        if not no_render:
            if output_dir:
                dest_dir = Path(output_dir).expanduser().resolve()
            elif save_to_chinese_dir:
                dest_dir = Path(norm_paths[0]).parent / "Chinese"
            else:
                dest_dir = Path(norm_paths[0]).parent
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

        return {
            "ok": True,
            "engine": self.name,
            "via": "builtin",
            "koharu_mode": "builtin",
            "page_ids": target_page_ids,
            "stages": stage_summary,
        }

    @staticmethod
    def _agent_work_dir(project: dict[str, Any]) -> Path:
        pages = project.get("pages") or []
        if pages and pages[0].get("image_path"):
            return Path(pages[0]["image_path"]).expanduser().resolve().parent / "manga_translator_work"
        proj_path = project.get("project_path")
        if proj_path:
            return Path(proj_path).expanduser().resolve().parent
        return Path.cwd() / "manga_translator_work"

    @classmethod
    def _agent_session_path(cls, project: dict[str, Any]) -> Path:
        return cls._agent_work_dir(project) / KOHARU_AGENT_SESSION_FILENAME

    @classmethod
    def _find_existing_agent_session(cls, project: dict[str, Any]) -> Optional[tuple[Path, dict[str, Any]]]:
        work_dir = cls._agent_work_dir(project)
        primary = work_dir / KOHARU_AGENT_SESSION_FILENAME
        if primary.is_file():
            data = json.loads(primary.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"Corrupted Agent session file: {primary}")
            return primary, data
        legacy = work_dir / LEGACY_AGENT_SESSION_FILENAME
        if legacy.is_file():
            try:
                data = json.loads(legacy.read_text(encoding="utf-8"))
            except Exception:
                return None
            if isinstance(data, dict) and str(data.get("engine") or "").strip().lower() == "koharu":
                return legacy, data
        return None

    @classmethod
    def _load_agent_session(cls, project: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
        found = cls._find_existing_agent_session(project)
        if found is None:
            session_path = cls._agent_session_path(project)
            raise FileNotFoundError(
                f"No active Koharu Agent session found at {session_path}. "
                "Start one with: pipeline run <dir> --engine koharu --via agent"
            )
        return found

    @classmethod
    def _cleanup_agent_session_files(cls, project: dict[str, Any], *, keep_batches: bool = False) -> None:
        work_dir = cls._agent_work_dir(project)
        for name in (
            KOHARU_AGENT_SESSION_FILENAME,
            "koharu_agent_ready.json",
            "koharu_agent_daemon_config.json",
        ):
            p = work_dir / name
            if p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass
        legacy = work_dir / LEGACY_AGENT_SESSION_FILENAME
        if legacy.is_file():
            try:
                legacy_data = json.loads(legacy.read_text(encoding="utf-8"))
                if isinstance(legacy_data, dict) and str(legacy_data.get("engine") or "").strip().lower() == "koharu":
                    legacy.unlink()
            except Exception:
                pass
        if not keep_batches:
            batches_dir = work_dir / KOHARU_AGENT_BATCHES_DIRNAME
            if batches_dir.is_dir():
                shutil.rmtree(batches_dir, ignore_errors=True)

    @staticmethod
    def _read_daemon_log_tail(work_dir: Path, *, max_chars: int = 1600) -> str:
        log_file = work_dir / "koharu_agent_daemon.log"
        if not log_file.is_file():
            return ""
        try:
            text = log_file.read_text(encoding="utf-8", errors="replace").strip()
            if len(text) > max_chars:
                return text[-max_chars:]
            return text
        except OSError:
            return ""

    @classmethod
    def _stop_existing_agent_session(cls, project: dict[str, Any]) -> None:
        """Abort and clean up any leftover Koharu agent session before launching a new one."""
        try:
            found = cls._find_existing_agent_session(project)
        except Exception:
            cls._cleanup_agent_session_files(project, keep_batches=False)
            return
        if found is None:
            return
        _old_path, old_data = found
        old_url = str(old_data.get("bridge_url") or "").strip()
        old_token = str(old_data.get("token") or "")
        if old_url:
            try:
                http_agent_request(
                    old_url,
                    "/agent/abort",
                    old_token,
                    method="POST",
                    payload={},
                    timeout=5.0,
                )
            except Exception:
                pass
        old_pid = old_data.get("pid")
        if old_pid is not None:
            try:
                pid_int = int(old_pid)
                if pid_int > 0 and not wait_pid_exit(pid_int, timeout=5.0):
                    terminate_pid(pid_int)
                    wait_pid_exit(pid_int, timeout=2.0)
            except (TypeError, ValueError):
                pass
        cls._cleanup_agent_session_files(project, keep_batches=False)

    @staticmethod
    def _format_agent_pending_response(
        pending_resp: dict[str, Any],
        *,
        session_data: dict[str, Any],
    ) -> dict[str, Any]:
        status = str(pending_resp.get("status") or "idle")
        pending = pending_resp.get("pending")
        exported_files = list(pending_resp.get("exported_files") or [])
        total_batches = int(pending_resp.get("total_batches") or session_data.get("total_pages") or 0)
        batch_index = int(pending_resp.get("batch_index") or 0)

        if isinstance(pending, dict):
            return {
                "ok": True,
                "engine": "koharu",
                "via": "agent",
                "self_translate": True,
                "status": "awaiting_agent_translation",
                "batch_index": int(pending.get("batch_index") or batch_index or 1),
                "total_batches": int(pending.get("total_batches") or total_batches),
                "task_id": pending.get("task_id"),
                "source_tsv_file": str(pending.get("source_tsv_file") or ""),
                "source_json_file": str(pending.get("source_json_file") or ""),
                "source_tsv": str(pending.get("source_tsv") or ""),
                "source_json": dict(pending.get("source_json") or {}),
                "expected_keys": list(pending.get("expected_keys") or []),
                "next_command": "manga-translator-cli --json translate agent-submit <translated_file_or_dash>",
                "exported_files": exported_files,
                "bridge_url": session_data.get("bridge_url"),
                "pid": session_data.get("pid"),
            }

        is_ok = status == "completed"
        return {
            "ok": is_ok,
            "engine": "koharu",
            "via": "agent",
            "self_translate": True,
            "status": status,
            "batch_index": total_batches if status == "completed" else batch_index,
            "total_batches": total_batches,
            "task_id": None,
            "source_tsv_file": "",
            "source_json_file": "",
            "source_tsv": "",
            "source_json": {},
            "expected_keys": [],
            "next_command": "",
            "exported_files": exported_files,
            "error": pending_resp.get("error"),
            "bridge_url": session_data.get("bridge_url"),
            "pid": session_data.get("pid"),
        }

    def start_agent_bridge_session(
        self,
        project: dict[str, Any],
        *,
        image_paths: list[str],
        target_lang: str = "CHS",
        inpaint: bool = True,
        no_render: bool = False,
        output_dir: Optional[str] = None,
        save_to_chinese_dir: bool = True,
        output_format: str = "png",
        bridge_port: Optional[int] = None,
        timeout_sec: int = 3600,
        daemon_idle_timeout: int = 600,
        prompt_file: Optional[str] = None,
        multimodal: bool = False,
        auto_launch: Optional[bool] = None,
        koharu_bin: Optional[str] = None,
        koharu_config_path: Optional[Path] = None,
    ) -> dict[str, Any]:
        """Start background Koharu agent bridge daemon and wait for the first translation batch."""
        if not image_paths:
            raise ValueError("image_paths must be non-empty for Koharu agent bridge session.")

        work_dir = self._agent_work_dir(project)
        work_dir.mkdir(parents=True, exist_ok=True)
        self._stop_existing_agent_session(project)
        batches_dir = work_dir / KOHARU_AGENT_BATCHES_DIRNAME
        ready_file = work_dir / "koharu_agent_ready.json"
        if ready_file.is_file():
            try:
                ready_file.unlink()
            except OSError:
                pass

        eff_port = self.bridge_port if bridge_port is None else int(bridge_port)
        if eff_port > 0:
            eff_port = pick_available_loopback_port(eff_port)
        eff_auto_launch = self.auto_launch if auto_launch is None else bool(auto_launch)
        eff_koharu_bin = koharu_bin if koharu_bin is not None else self.koharu_bin
        eff_cfg_path = koharu_config_path if koharu_config_path is not None else self.koharu_config_path
        norm_paths = [_norm_image_key(p) for p in image_paths]
        token = uuid.uuid4().hex

        daemon_cfg: dict[str, Any] = {
            "mcp_url": self.mcp_url,
            "bridge_port": eff_port,
            "token": token,
            "image_paths": norm_paths,
            "target_lang": target_lang,
            "inpaint": bool(inpaint),
            "no_render": bool(no_render),
            "output_dir": str(output_dir) if output_dir else None,
            "save_to_chinese_dir": bool(save_to_chinese_dir),
            "output_format": str(output_format or "png"),
            "timeout_sec": int(timeout_sec),
            "daemon_idle_timeout": int(daemon_idle_timeout),
            "prompt_file": str(prompt_file) if prompt_file else None,
            "multimodal": bool(multimodal),
            "auto_launch": eff_auto_launch,
            "auto_configure_bridge": bool(self.auto_configure_bridge),
            "koharu_bin": str(eff_koharu_bin) if eff_koharu_bin else None,
            "koharu_config_path": str(eff_cfg_path) if eff_cfg_path else None,
            "batches_dir": str(batches_dir),
            "ready_file": str(ready_file),
        }

        pid = spawn_koharu_agent_daemon(daemon_cfg, work_dir)
        daemon_cfg_file = work_dir / "koharu_agent_daemon_config.json"

        ready_deadline = time.monotonic() + min(float(timeout_sec), 30.0)
        ready_info: Optional[dict[str, Any]] = None
        while time.monotonic() < ready_deadline:
            if ready_file.is_file():
                try:
                    parsed = json.loads(ready_file.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict) and parsed.get("bridge_url"):
                        ready_info = parsed
                        break
                except Exception:
                    pass
            if not is_pid_alive(pid):
                if ready_file.is_file():
                    try:
                        parsed = json.loads(ready_file.read_text(encoding="utf-8"))
                        if isinstance(parsed, dict) and parsed.get("bridge_url"):
                            ready_info = parsed
                            break
                    except Exception:
                        pass
                log_tail = self._read_daemon_log_tail(work_dir)
                if daemon_cfg_file.is_file():
                    try:
                        daemon_cfg_file.unlink()
                    except OSError:
                        pass
                detail = f" Log tail:\n{log_tail}" if log_tail else ""
                raise RuntimeError(
                    f"Koharu agent bridge daemon (pid={pid}) exited unexpectedly before becoming ready.{detail}"
                )
            time.sleep(0.05)

        if ready_info is None:
            terminate_pid(pid)
            wait_pid_exit(pid, timeout=2.0)
            if daemon_cfg_file.is_file():
                try:
                    daemon_cfg_file.unlink()
                except OSError:
                    pass
            log_tail = self._read_daemon_log_tail(work_dir)
            detail = f" Log tail:\n{log_tail}" if log_tail else ""
            raise RuntimeError(
                f"Koharu agent bridge daemon (pid={pid}) did not become ready within timeout.{detail}"
            )

        bridge_url = str(ready_info["bridge_url"])
        actual_port = int(ready_info.get("port") or eff_port)
        session_data: dict[str, Any] = {
            "engine": "koharu",
            "via": "agent",
            "pid": pid,
            "bridge_url": bridge_url,
            "bridge_port": actual_port,
            "token": token,
            "mcp_url": self.mcp_url,
            "total_pages": len(norm_paths),
            "target_lang": target_lang,
            "output_dir": str(output_dir) if output_dir else None,
            "batches_dir": str(batches_dir),
            "timeout_sec": int(timeout_sec),
            "session_started_at": time.time(),
        }
        session_path = self._agent_session_path(project)
        from cli_anything.manga_translator.infra.lifecycle import write_state
        write_state(session_path, session_data)

        wait_deadline = time.monotonic() + float(timeout_sec)
        last_resp: dict[str, Any] = {"status": "starting", "pending": None}
        while time.monotonic() < wait_deadline:
            last_resp = http_agent_request(bridge_url, "/agent/pending", token, method="GET", timeout=15.0)
            if last_resp.get("pending") is not None:
                return self._format_agent_pending_response(last_resp, session_data=session_data)
            if last_resp.get("status") in {"completed", "error", "aborted"}:
                self._cleanup_agent_session_files(project, keep_batches=True)
                return self._format_agent_pending_response(last_resp, session_data=session_data)
            time.sleep(0.05)

        try:
            http_agent_request(bridge_url, "/agent/abort", token, method="POST", payload={}, timeout=2.0)
        except Exception:
            pass
        if not wait_pid_exit(pid, timeout=1.5):
            terminate_pid(pid)
            wait_pid_exit(pid, timeout=1.0)
        self._cleanup_agent_session_files(project, keep_batches=False)
        raise TimeoutError(
            f"Timed out waiting for Koharu agent bridge first batch (last status={last_resp.get('status')})."
        )

    def get_agent_bridge_batch(self, project: dict[str, Any]) -> dict[str, Any]:
        """Return the current pending translation batch from the running Koharu agent daemon."""
        _session_path, session_data = self._load_agent_session(project)
        resp = http_agent_request(
            str(session_data["bridge_url"]),
            "/agent/pending",
            str(session_data["token"]),
            method="GET",
            timeout=15.0,
        )
        if resp.get("status") in {"completed", "error", "aborted"}:
            self._cleanup_agent_session_files(project, keep_batches=True)
        return self._format_agent_pending_response(resp, session_data=session_data)

    def submit_agent_bridge_batch(
        self,
        project: dict[str, Any],
        raw_text: str,
        *,
        skip_missing: bool = False,
    ) -> dict[str, Any]:
        """Submit Agent translation for the active Koharu batch and wait for next batch or completion."""
        _session_path, session_data = self._load_agent_session(project)
        bridge_url = str(session_data["bridge_url"])
        token = str(session_data["token"])

        before = http_agent_request(bridge_url, "/agent/pending", token, method="GET", timeout=15.0)
        if before.get("pending") is None:
            if before.get("status") in {"completed", "error", "aborted"}:
                self._cleanup_agent_session_files(project, keep_batches=True)
            return self._format_agent_pending_response(before, session_data=session_data)

        current_pending = before["pending"]
        current_tid = str(current_pending["task_id"])

        submit_resp = http_agent_request(
            bridge_url,
            "/agent/submit",
            token,
            method="POST",
            payload={
                "task_id": current_tid,
                "raw_text": raw_text,
                "skip_missing": bool(skip_missing),
            },
            timeout=15.0,
        )

        if not submit_resp.get("ok"):
            return {
                "ok": False,
                "engine": "koharu",
                "via": "agent",
                "self_translate": True,
                "status": str(submit_resp.get("status") or "missing_keys"),
                "error": submit_resp.get("error") or "missing_keys",
                "message": submit_resp.get("message") or "",
                "batch_index": int(current_pending.get("batch_index") or 1),
                "total_batches": int(current_pending.get("total_batches") or session_data.get("total_pages") or 0),
                "task_id": current_tid,
                "source_tsv_file": str(current_pending.get("source_tsv_file") or ""),
                "source_json_file": str(current_pending.get("source_json_file") or ""),
                "source_tsv": str(current_pending.get("source_tsv") or ""),
                "source_json": dict(current_pending.get("source_json") or {}),
                "expected_keys": list(current_pending.get("expected_keys") or []),
                "missing_keys": list(submit_resp.get("missing_keys") or []),
                "next_command": "manga-translator-cli --json translate agent-submit <translated_file_or_dash>",
                "exported_files": [],
            }

        wait_timeout = float(session_data.get("timeout_sec") or 600.0)
        wait_deadline = time.monotonic() + wait_timeout
        while time.monotonic() < wait_deadline:
            after = http_agent_request(bridge_url, "/agent/pending", token, method="GET", timeout=15.0)
            nxt = after.get("pending")
            if isinstance(nxt, dict) and str(nxt.get("task_id") or "") != current_tid:
                return self._format_agent_pending_response(after, session_data=session_data)
            if after.get("status") in {"completed", "error", "aborted"}:
                self._cleanup_agent_session_files(project, keep_batches=True)
                return self._format_agent_pending_response(after, session_data=session_data)
            time.sleep(0.05)

        raise TimeoutError(
            f"Timed out waiting for next Koharu batch or completion after submitting task '{current_tid}'."
        )

    def get_agent_bridge_status(self, project: dict[str, Any]) -> dict[str, Any]:
        """Query live Koharu agent bridge daemon status."""
        found = self._find_existing_agent_session(project)
        if found is None:
            session_path = self._agent_session_path(project)
            return {
                "ok": True,
                "engine": "koharu",
                "via": "agent",
                "self_translate": True,
                "active_session": False,
                "daemon_running": False,
                "status": "idle",
                "batch_index": 0,
                "current_batch_index": 0,
                "total_batches": 0,
                "completed_pages": 0,
                "exported_files": [],
                "session_file": str(session_path),
            }

        session_path, session_data = found
        try:
            daemon_status = http_agent_request(
                str(session_data["bridge_url"]),
                "/agent/status",
                str(session_data["token"]),
                method="GET",
                timeout=10.0,
            )
            daemon_running = True
        except Exception as exc:
            daemon_status = {"status": "unreachable", "error": str(exc)}
            daemon_running = False

        batch_idx = int(daemon_status.get("batch_index") or 0)
        total_batches = int(daemon_status.get("total_batches") or session_data.get("total_pages") or 0)
        return {
            "ok": True,
            "engine": "koharu",
            "via": "agent",
            "self_translate": True,
            "active_session": True,
            "daemon_running": daemon_running,
            "status": str(daemon_status.get("status") or "unknown"),
            "batch_index": batch_idx,
            "current_batch_index": batch_idx,
            "total_batches": total_batches,
            "completed_pages": int(daemon_status.get("completed_pages") or 0),
            "exported_files": list(daemon_status.get("exported_files") or []),
            "error": daemon_status.get("error"),
            "bridge_url": session_data.get("bridge_url"),
            "pid": session_data.get("pid"),
            "session_file": str(session_path),
            "daemon": daemon_status,
        }

    def abort_agent_bridge_session(
        self,
        project: dict[str, Any],
        *,
        save_glossary_override: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Abort the running Koharu agent bridge session and clean up temporary session files."""
        _ = save_glossary_override
        _session_path, session_data = self._load_agent_session(project)
        daemon_abort: dict[str, Any] = {"ok": True, "status": "aborted"}
        try:
            daemon_abort = http_agent_request(
                str(session_data["bridge_url"]),
                "/agent/abort",
                str(session_data["token"]),
                method="POST",
                payload={},
                timeout=10.0,
            )
        except Exception:
            pass
        pid = session_data.get("pid")
        if pid is not None:
            try:
                pid_int = int(pid)
                if pid_int > 0 and not wait_pid_exit(pid_int, timeout=5.0):
                    terminate_pid(pid_int)
                    wait_pid_exit(pid_int, timeout=2.0)
            except (TypeError, ValueError):
                pass
        self._cleanup_agent_session_files(project, keep_batches=False)
        return {
            "ok": True,
            "engine": "koharu",
            "via": "agent",
            "self_translate": True,
            "status": "aborted",
            "aborted": True,
            "saved_glossary_path": None,
            "daemon": daemon_abort,
        }


__all__ = [
    "DEFAULT_KOHARU_MCP_URL",
    "KoharuEngine",
    "KoharuSession",
]
