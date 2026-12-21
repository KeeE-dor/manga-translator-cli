"""Shared pipeline batching, adapter, and page-state helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.contracts.protocols import EngineBackend
from cli_anything.manga_translator.core.manifest import (
    format_compact_tsv,
    get_work_json_path,
    is_punctuation_only,
)
from cli_anything.manga_translator.core.project import parse_pages_spec, read_page_regions, refresh_project_pages
from cli_anything.manga_translator.engines.registry import get_engine
from cli_anything.manga_translator.translators.gemlatch import GemlatchError
from cli_anything.manga_translator.translators.registry import get_translator_capabilities

DEFAULT_IDLE_FLUSH_SEC: float = 1.5


def resolve_engine_backend(engine: str = "mtu", **kwargs: Any) -> EngineBackend:
    """Resolve a registered engine backend, raising a clear ``ValueError`` if unknown."""
    try:
        return get_engine(engine, **kwargs)
    except KeyError as exc:
        raise ValueError(str(exc)) from exc


def resolve_idle_flush_sec(via: str, override: Optional[float] = None) -> float:
    """Resolve the concurrent batch idle-flush timeout from translator capabilities."""
    if override is not None:
        return max(0.0, float(override))
    try:
        caps = get_translator_capabilities(via)
        if caps.preferred_idle_flush_sec and caps.preferred_idle_flush_sec > 0:
            return float(caps.preferred_idle_flush_sec)
    except (KeyError, ValueError):
        pass
    return DEFAULT_IDLE_FLUSH_SEC


def select_image_paths(project: dict[str, Any], pages_spec: Optional[str]) -> tuple[list[int], list[str]]:
    """Return ``(page_indices, image_paths)`` selected by ``pages_spec``."""
    pages = project.get("pages") or []
    indices = parse_pages_spec(pages_spec, len(pages))
    return indices, [str(pages[idx]["image_path"]) for idx in indices]


def sync_stage_items_into_project(
    project: dict[str, Any],
    indices: list[int],
    report: dict[str, Any],
) -> None:
    """Copy returned stage paths back into ``project['pages']`` and refresh statuses."""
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


def page_has_json_and_regions(page: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    """Return ``(has_json, regions)`` for a project page entry."""
    image_path = str(page.get("image_path") or "")
    jp = Path(page["json_path"]) if page.get("json_path") else get_work_json_path(image_path)
    regions = read_page_regions(jp)
    return regions is not None, regions or []


def page_needs_translation(regions: list[dict[str, Any]]) -> bool:
    """Return True if at least one non-punctuation region is missing a translation."""
    for reg in regions:
        src = str(reg.get("text") or "").strip()
        if not src or is_punctuation_only(src):
            continue
        if not str(reg.get("translation") or "").strip():
            return True
    return False


def expected_render_output_path(
    image_path: str,
    preset_cfg: dict[str, Any],
    output_dir: Optional[str],
    save_to_chinese_dir: Optional[bool],
    output_format: Optional[str],
) -> Path:
    """Compute the expected rendered output path for a page under a given export preset."""
    img = Path(image_path).expanduser().resolve()
    ext = (output_format or preset_cfg.get("output_format") or img.suffix.lstrip(".") or "png").lstrip(".")
    eff_chinese = (
        save_to_chinese_dir if save_to_chinese_dir is not None else bool(preset_cfg.get("save_to_chinese_dir"))
    )
    if output_dir and save_to_chinese_dir is None:
        eff_chinese = False
    if output_dir:
        out_dir = Path(output_dir).expanduser().resolve()
    elif eff_chinese:
        out_dir = img.parent / "Chinese"
    else:
        out_dir = img.parent / "manga_translator_work" / "rendered"
    return out_dir / f"{img.stem}.{ext}"


def validate_render_paths(image_paths: list[str], output_dir: Optional[str],
                          output_format: Optional[str]) -> None:
    if not output_dir:
        return
    sources = {Path(path).resolve() for path in image_paths}
    owners: dict[Path, str] = {}
    for path in image_paths:
        target = expected_render_output_path(path, {}, output_dir, False, output_format)
        if target in sources:
            raise ValueError(f"Render output would overwrite a source image: {target}")
        previous = owners.setdefault(target, path)
        if previous != path:
            raise ValueError(f"Conflicting render output {target} for {previous} and {path}")


def build_batch_payload(
    pages_map: dict[int, list[tuple[int, str]]],
    *,
    page_line_counts: Optional[dict[int, dict[int, int]]] = None,
    use_semantic_lb: bool = False,
) -> dict[str, Any]:
    """Build a normalized multi-page or single-page translation batch descriptor."""
    ordered_pages = list(pages_map.keys())
    expected_page_regions = [
        [pidx, rid]
        for pidx in ordered_pages
        for rid, _ in pages_map[pidx]
    ]
    eff_lc = page_line_counts if use_semantic_lb else None
    return {
        "dedup_entries": {},
        "pages": pages_map,
        "dedup_line_counts": None,
        "page_line_counts": eff_lc,
        "expected_dedup_ids": [],
        "expected_page_regions": expected_page_regions,
        "region_count": len(expected_page_regions),
        "tsv": format_compact_tsv(
            {},
            pages_map,
            page_line_counts=eff_lc,
        ),
    }


def extract_reply_meta_with_warnings(
    rep: Any,
    *,
    log_path: Optional[Path],
    context: str,
) -> dict[str, Any]:
    """Extract normalized reply metadata and log any CDP response warnings."""
    from cli_anything.manga_translator.translators.gemlatch import (
        _extract_reply_meta as _shared_extract_reply_meta,
        _warn_cdp_reply_meta,
    )

    _warn_cdp_reply_meta(log_path, rep, context=context)
    return _shared_extract_reply_meta(rep)


def _make_cdp_invoke_adapter(
    *,
    cdp_port: int,
    cdp_url: Optional[str],
    cdp_site: str,
    default_timeout_sec: int,
    caller: Any = None,
):
    """Build a shared invoke adapter that translates WebCdpError into GemlatchError."""
    from cli_anything.manga_translator.translators.cdp.protocol import (
        CdpRoute,
        WebCdpError,
        invoke_web_cdp,
    )

    _cdp_caller = caller or invoke_web_cdp
    route_options = {} if caller else {"route": CdpRoute()}

    def _invoke_cdp_adapter(_bin: str, _task_text: str, **kwargs: Any) -> dict[str, Any]:
        try:
            return _cdp_caller(
                _task_text,
                cdp_port=int(kwargs.get("cdp_port") or cdp_port),
                cdp_url=cdp_url,
                cdp_site=cdp_site,
                attach_files=kwargs.get("attach_files"),
                timeout_sec=int(kwargs.get("timeout_sec") or default_timeout_sec or 240),
                continue_chat=bool(kwargs.get("continue_chat", False)),
                delete_old_chat_url=kwargs.get("delete_old_chat_url"),
                **route_options,
            )
        except WebCdpError as exc:
            raise GemlatchError(
                str(exc),
                exit_code=exc.exit_code,
                error=exc.error,
                details=exc.details,
            ) from exc

    return _invoke_cdp_adapter


# Legacy underscore aliases kept for compatibility with existing callers
_select_image_paths = select_image_paths
_sync_stage_items_into_project = sync_stage_items_into_project
_page_has_json_and_regions = page_has_json_and_regions
_page_needs_translation = page_needs_translation
_expected_render_output_path = expected_render_output_path

__all__ = [
    "DEFAULT_IDLE_FLUSH_SEC",
    "_expected_render_output_path",
    "_make_cdp_invoke_adapter",
    "_page_has_json_and_regions",
    "_page_needs_translation",
    "_select_image_paths",
    "_sync_stage_items_into_project",
    "build_batch_payload",
    "expected_render_output_path",
    "extract_reply_meta_with_warnings",
    "page_has_json_and_regions",
    "page_needs_translation",
    "resolve_engine_backend",
    "resolve_idle_flush_sec",
    "select_image_paths",
    "sync_stage_items_into_project",
]
