"""Project, extract, text, region, style, render, glossary, and session Click command groups."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

import click

from cli_anything.manga_translator.cli.app import (
    _PASS_STATE,
    _CliState,
    _emit,
    _handle_errors,
    _require_or_auto_project,
    _require_project,
    _resolve_page_json_path,
    cli,
)
from cli_anything.manga_translator.core.cli_config import load_cli_config
from cli_anything.manga_translator.core.engine_params import (
    add_engine_param_options,
    extract_engine_overrides,
)
from cli_anything.manga_translator.core.export import (
    EXPORT_PRESETS,
    render as render_pages,
    run_extract,
    run_inpaint,
)
from cli_anything.manga_translator.core.glossary import (
    list_glossary_files,
    load_glossary_file,
    resolve_glossary_path,
)
from cli_anything.manga_translator.core.manifest import (
    apply_translations,
    audit_project_translations,
    export_manifest,
    parse_patch_text,
)
from cli_anything.manga_translator.core.project import (
    create_project,
    list_profiles,
    open_project,
    project_info,
    refresh_project_pages,
    save_project,
)
from cli_anything.manga_translator.core.session import _locked_save_json
from cli_anything.manga_translator.core.styles import (
    apply_preset_to_page,
    apply_style_to_region,
    load_style_presets,
)


# ---------------------------------------------------------------------------
# project group
# ---------------------------------------------------------------------------

@cli.group()
def project() -> None:
    """Create, open, inspect, and manage manga translation projects."""


@project.command("new")
@click.argument("inputs", nargs=-1, required=True)
@click.option("-o", "--output", "output_path", type=click.Path(dir_okay=False), required=True, help="Output project JSON path.")
@click.option("--name", default=None, help="Optional project display name.")
@click.option("--profile", default="default", show_default=True, help="Profile name (default, hayai_fast, baberu_jp, hq_blur).")
@_PASS_STATE
@_handle_errors
def project_new(state: _CliState, inputs: tuple[str, ...], output_path: str, name: Optional[str], profile: str) -> None:
    """Scan images/folders and create a new project file."""
    proj = create_project(list(inputs), name=name, profile=profile)
    target = Path(output_path).expanduser().resolve()
    if not state.dry_run:
        save_project(proj, target)
    state.session.set_project(proj, target, modified=False)
    state.project_path = target
    info = {"ok": True, **project_info(proj, target)}
    _emit(state, info, f"Created project '{proj['name']}' ({len(proj['pages'])} pages) -> {target}")


@project.command("open")
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@_PASS_STATE
@_handle_errors
def project_open(state: _CliState, path: str) -> None:
    """Load an existing project JSON file into the session."""
    target = Path(path).expanduser().resolve()
    proj = open_project(target)
    refresh_project_pages(proj)
    state.session.set_project(proj, target, modified=False)
    state.project_path = target
    info = {"ok": True, **project_info(proj, target)}
    _emit(state, info, f"Opened project '{proj['name']}' ({len(proj['pages'])} pages).")


@project.command("save")
@click.option("-o", "--output", "output_path", type=click.Path(dir_okay=False), default=None, help="Optional destination path.")
@_PASS_STATE
@_handle_errors
def project_save(state: _CliState, output_path: Optional[str]) -> None:
    """Persist the active project to disk."""
    _require_project(state)
    saved = state.session.project_path if state.dry_run and not output_path else state.session.save_session(output_path)
    payload = {"ok": True, "saved_to": str(saved) if saved else None, "dry_run": state.dry_run}
    _emit(state, payload, f"Saved project to {saved}")


@project.command("info")
@_PASS_STATE
@_handle_errors
def project_info_cmd(state: _CliState) -> None:
    """Display summary metadata for the active project."""
    proj = _require_project(state)
    info = {"ok": True, **project_info(proj, state.session.project_path)}
    _emit(state, info)


@project.command("status")
@_PASS_STATE
@_handle_errors
def project_status(state: _CliState) -> None:
    """Refresh on-disk artifact states and list per-page statuses."""
    proj = _require_project(state)
    refresh_project_pages(proj)
    pages_summary = [
        {
            "page_index": p["page_index"],
            "image_path": p["image_path"],
            "status": p.get("status"),
            "has_json": bool(p.get("json_path") and Path(p["json_path"]).is_file()),
            "has_inpainted": bool(p.get("inpainted_path") and Path(p["inpainted_path"]).is_file()),
            "has_output": bool(p.get("output_path") and Path(p["output_path"]).is_file()),
        }
        for p in proj.get("pages") or []
    ]
    payload = {"ok": True, **project_info(proj, state.session.project_path), "pages": pages_summary}
    if state.json_mode:
        _emit(state, payload)
    else:
        rows = [[str(p["page_index"]), Path(p["image_path"]).name, str(p["status"])] for p in pages_summary]
        state.skin.table(["#", "File", "Status"], rows)


@project.command("profiles")
@_PASS_STATE
@_handle_errors
def project_profiles(state: _CliState) -> None:
    """List available OCR and inpainter project profiles."""
    profiles = list_profiles()
    payload = {"ok": True, "profiles": profiles}
    if state.json_mode:
        _emit(state, payload)
    else:
        rows = [[p["name"], p["description"]] for p in profiles]
        state.skin.table(["Profile", "Description"], rows)


# ---------------------------------------------------------------------------
# extract group
# ---------------------------------------------------------------------------

@cli.group()
def extract() -> None:
    """Extract text regions, OCR text, and masks via MangaTranslator."""


@extract.command("run")
@click.option("--engine", default=None, help="Engine backend (mtu or koharu; defaults to agent_cli.engine).")
@click.argument("inputs", nargs=-1, required=False)
@click.option("--pages", "pages_spec", default=None, help="Page subset expression (e.g. 0,2-4).")
@click.option("--overwrite/--no-overwrite", default=True, show_default=True)
@click.option("--timeout-sec", type=int, default=3600, show_default=True)
@add_engine_param_options
@_PASS_STATE
@_handle_errors
def extract_run(
    state: _CliState,
    inputs: tuple[str, ...],
    pages_spec: Optional[str],
    overwrite: bool,
    timeout_sec: int,
    **engine_kwargs: Any,
) -> None:
    """Execute extraction stage via the configured engine backend."""
    effective_engine = engine_kwargs.pop("engine", None) or str(load_cli_config().get("engine") or "mtu")
    engine_overrides = extract_engine_overrides(engine_kwargs)
    proj = _require_or_auto_project(state, inputs)
    state.session.snapshot("extract_run")
    res = run_extract(
        proj,
        engine=effective_engine,
        pages_spec=pages_spec,
        config_overrides=engine_overrides or None,
        overwrite=overwrite,
        timeout_sec=timeout_sec,
    )
    _emit(state, res, f"Extract ok={res['ok']} processed={res['processed']} failed={res['failed']} log={res.get('log_file') or '-'}")


# ---------------------------------------------------------------------------
# text group (Compact TSV protocol)
# ---------------------------------------------------------------------------

@cli.group()
def text() -> None:
    """Export minimal Compact TSV manifests and apply translated patches."""


@text.command("export")
@click.option("--pages", "pages_spec", default=None, help="Page subset expression (e.g. 0,2-4).")
@click.option("--all", "include_all", is_flag=True, help="Include already translated regions.")
@click.option("--no-dedup", is_flag=True, help="Disable cross-page #D deduplication.")
@click.option("--no-skip-punct", is_flag=True, help="Include punctuation-only bubbles.")
@click.option("--with-meta", is_flag=True, help="Include lightweight layout metadata in JSON output.")
@click.option(
    "--line-counts/--no-line-counts",
    "include_line_counts",
    default=None,
    help="Include L<n> line-count hint column (default: follows render.semantic_linebreak).",
)
@click.option("-o", "--output", "output_file", type=click.Path(dir_okay=False), default=None, help="Optional TSV/JSON output path.")
@_PASS_STATE
@_handle_errors
def text_export(
    state: _CliState,
    pages_spec: Optional[str],
    include_all: bool,
    no_dedup: bool,
    no_skip_punct: bool,
    with_meta: bool,
    include_line_counts: Optional[bool],
    output_file: Optional[str],
) -> None:
    """Export stripped, deduplicated Compact TSV entries for translation."""
    proj = _require_project(state)
    state.session.snapshot("text_export")
    if include_line_counts is None:
        from cli_anything.manga_translator.core.gemlatch_translator import _load_semantic_linebreak_config

        lb_enabled, _ = _load_semantic_linebreak_config()
        effective_line_counts = bool(lb_enabled)
    else:
        effective_line_counts = bool(include_line_counts)
    manifest = export_manifest(
        proj,
        pages_spec=pages_spec,
        untranslated_only=not include_all,
        dedup=not no_dedup,
        skip_punct=not no_skip_punct,
        with_meta=with_meta,
        include_line_counts=effective_line_counts,
    )
    out_path_str: Optional[str] = None
    if output_file:
        out_path = Path(output_file).expanduser().resolve()
        out_path_str = str(out_path)
        if not state.dry_run:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.suffix.lower() == ".json":
                out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                out_path.write_text(manifest["tsv"], encoding="utf-8")
            manifest["output_file"] = out_path_str
    if output_file and state.json_mode:
        receipt: dict[str, Any] = {
            "ok": bool(manifest["ok"]),
            "output_file": out_path_str,
            "pages": manifest["pages"],
            "total_candidates": manifest["total_candidates"],
            "dedup_count": manifest["dedup_count"],
            "dedup_saved_regions": manifest["dedup_saved_regions"],
            "punct_skipped": manifest["punct_skipped"],
        }
        if state.dry_run:
            receipt["dry_run"] = True
        _emit(state, receipt, manifest["tsv"])
        return
    _emit(state, manifest, manifest["tsv"])


@text.command("apply")
@click.argument("patch_file", type=click.Path(dir_okay=False))
@click.option("--keep-original-txt", is_flag=True, help="Do not delete manga_translator_work/originals/*_original.txt.")
@_PASS_STATE
@_handle_errors
def text_apply(state: _CliState, patch_file: str, keep_original_txt: bool) -> None:
    """Parse a Compact TSV or JSON patch (or ``-`` for stdin) and apply it atomically to project JSONs."""
    proj = _require_project(state)
    if patch_file == "-":
        raw = sys.stdin.read()
    else:
        patch_path = Path(patch_file).expanduser()
        if not patch_path.is_file():
            raise FileNotFoundError(f"Patch file not found: {patch_path}")
        raw = patch_path.read_text(encoding="utf-8")
    parsed = parse_patch_text(raw)
    if state.dry_run:
        payload = {
            "ok": True,
            "dry_run": True,
            "dedup_entries": len(parsed["dedup"]),
            "pages": {str(k): len(v) for k, v in parsed["pages"].items()},
        }
        _emit(state, payload)
        return
    receipt = apply_translations(
        proj,
        parsed,
        keep_original_txt=keep_original_txt,
        session=state.session,
    )
    state.session.mark_modified(True)
    _emit(
        state,
        receipt,
        f"Applied {receipt['regions_updated']} regions across {receipt['pages_updated']} pages "
        f"(dedup={receipt['dedup_expanded']}, punct={receipt['punct_filled']}, "
        f"removed_orig_txt={receipt['original_txt_removed']}).",
    )


@text.command("qa")
@click.option("--target-lang", default="CHS", show_default=True, help="Target language code (kana check skipped for JPN).")
@click.option("--pages", "pages_spec", default=None, help="Optional 0-based page selection (e.g. '0,2-5').")
@click.option("--strict", is_flag=True, help="Exit with code 2 when any QA issues are found.")
@_PASS_STATE
@_handle_errors
def text_qa(state: _CliState, target_lang: str, pages_spec: Optional[str], strict: bool) -> None:
    """Audit translated project regions for empty translations and residual Japanese kana."""
    from cli_anything.manga_translator.core.project import parse_pages_spec

    proj = _require_project(state)
    selected = parse_pages_spec(pages_spec, len(proj.get("pages") or [])) if pages_spec else None
    report = audit_project_translations(proj, target_lang=target_lang, page_indices=selected)
    lines = [
        f"QA audit ({report['target_lang']}): checked {report['regions_checked']} regions across {report['pages_checked']} pages",
        f"  empty_translation={report['empty_count']}, residual_kana={report['residual_kana_count']}, total_issues={report['total_issues']}",
    ]
    for issue in (report.get("issues") or [])[:20]:
        kind = issue.get("kind", "")
        pidx = issue.get("page_index")
        rid = issue.get("region_id")
        if kind == "residual_kana":
            lines.append(
                f"  - [P{pidx}#{rid}] residual_kana ({','.join(issue.get('kana_matches') or [])}): {issue.get('translation', '')}"
            )
        else:
            lines.append(f"  - [P{pidx}#{rid}] empty_translation (src: {issue.get('source', '')})")
    if len(report.get("issues") or []) > 20:
        lines.append(f"  ... and {len(report['issues']) - 20} more issues (use --json for full list)")
    _emit(state, report, "\n".join(lines))
    if strict and not report.get("ok") and not state.repl_mode:
        sys.exit(2)


# ---------------------------------------------------------------------------
# region group
# ---------------------------------------------------------------------------

@cli.group()
def region() -> None:
    """Inspect, edit, or delete individual text regions inside a page JSON."""


@region.command("list")
@click.argument("page_index", type=int)
@_PASS_STATE
@_handle_errors
def region_list(state: _CliState, page_index: int) -> None:
    """List text regions for ``PAGE_INDEX`` (stripped of masks and overlays)."""
    proj = _require_project(state)
    json_path = _resolve_page_json_path(proj, page_index)
    if not json_path.is_file():
        raise FileNotFoundError(f"Page JSON not found: {json_path}")
    with open(json_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    entry = next(iter(data.values()))
    regions = entry.get("regions", []) if isinstance(entry, dict) else entry
    compact = [
        {
            "id": idx,
            "text": r.get("text", ""),
            "translation": r.get("translation", ""),
            "font_family": r.get("font_family"),
            "direction": r.get("direction"),
        }
        for idx, r in enumerate(regions)
        if isinstance(r, dict)
    ]
    payload = {"ok": True, "page_index": page_index, "count": len(compact), "regions": compact}
    if state.json_mode:
        _emit(state, payload)
    else:
        rows = [[str(r["id"]), str(r["text"])[:28], str(r["translation"])[:28]] for r in compact]
        state.skin.table(["ID", "Source", "Translation"], rows)


@region.command("set")
@click.argument("page_index", type=int)
@click.argument("region_id", type=int)
@click.option("--text", "src_text", default=None, help="Update source OCR text.")
@click.option("--translation", default=None, help="Update translated text.")
@click.option("--font-family", default=None)
@click.option("--font-size", type=int, default=None)
@click.option("--font-color", default=None)
@click.option("--stroke-color", default=None)
@click.option("--stroke-width", type=float, default=None)
@click.option("--line-spacing", type=float, default=None)
@click.option("--letter-spacing", type=float, default=None)
@click.option("--direction", default=None)
@click.option("--alignment", default=None)
@_PASS_STATE
@_handle_errors
def region_set(
    state: _CliState,
    page_index: int,
    region_id: int,
    src_text: Optional[str],
    translation: Optional[str],
    font_family: Optional[str],
    font_size: Optional[int],
    font_color: Optional[str],
    stroke_color: Optional[str],
    stroke_width: Optional[float],
    line_spacing: Optional[float],
    letter_spacing: Optional[float],
    direction: Optional[str],
    alignment: Optional[str],
) -> None:
    """Modify text or style attributes on a single region atomically."""
    proj = _require_project(state)
    json_path = _resolve_page_json_path(proj, page_index)
    if not json_path.is_file():
        raise FileNotFoundError(f"Page JSON not found: {json_path}")

    with open(json_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    image_key = next(iter(data.keys()))
    entry = data[image_key]
    regions = entry.get("regions", []) if isinstance(entry, dict) else entry
    if not (0 <= region_id < len(regions)) or not isinstance(regions[region_id], dict):
        raise IndexError(f"Region ID {region_id} out of range (0..{max(0, len(regions) - 1)}).")

    state.session.snapshot(f"region_set:{page_index}:{region_id}", page_files=[json_path])
    reg = regions[region_id]
    if src_text is not None:
        reg["text"] = src_text
    if translation is not None:
        reg["translation"] = translation.replace("\\n", "\n")

    style_patch = {
        k: v
        for k, v in {
            "font_family": font_family,
            "font_size": font_size,
            "font_color": font_color,
            "stroke_color": stroke_color,
            "stroke_width": stroke_width,
            "line_spacing": line_spacing,
            "letter_spacing": letter_spacing,
            "direction": direction,
            "alignment": alignment,
        }.items()
        if v is not None
    }
    if style_patch:
        apply_style_to_region(reg, style_patch)

    if not state.dry_run:
        _locked_save_json(json_path, data, ensure_ascii=False, indent=2)
    _emit(state, {"ok": True, "page_index": page_index, "region_id": region_id, "json_path": str(json_path)})


@region.command("delete")
@click.argument("page_index", type=int)
@click.argument("region_id", type=int)
@_PASS_STATE
@_handle_errors
def region_delete(state: _CliState, page_index: int, region_id: int) -> None:
    """Remove a text region from ``PAGE_INDEX``."""
    proj = _require_project(state)
    json_path = _resolve_page_json_path(proj, page_index)
    if not json_path.is_file():
        raise FileNotFoundError(f"Page JSON not found: {json_path}")

    with open(json_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    image_key = next(iter(data.keys()))
    entry = data[image_key]
    regions = entry.get("regions", []) if isinstance(entry, dict) else entry
    if not (0 <= region_id < len(regions)):
        raise IndexError(f"Region ID {region_id} out of range (0..{max(0, len(regions) - 1)}).")

    state.session.snapshot(f"region_delete:{page_index}:{region_id}", page_files=[json_path])
    deleted = regions.pop(region_id)
    if not state.dry_run:
        _locked_save_json(json_path, data, ensure_ascii=False, indent=2)
    state.session.mark_modified(True)
    _emit(
        state,
        {
            "ok": True,
            "page_index": page_index,
            "deleted_id": region_id,
            "deleted_text": deleted.get("text", "") if isinstance(deleted, dict) else "",
            "remaining": len(regions),
        },
    )


# ---------------------------------------------------------------------------
# style group
# ---------------------------------------------------------------------------

@cli.group()
def style() -> None:
    """Inspect and apply saved editor style presets."""


@style.command("list-presets")
@_PASS_STATE
@_handle_errors
def style_list_presets(state: _CliState) -> None:
    """List saved style presets from ``config/config.json``."""
    presets = load_style_presets()
    _emit(state, {"ok": True, "count": len(presets), "presets": presets})


@style.command("apply-preset")
@click.argument("page_index", type=int)
@click.argument("preset_name")
@click.option("--regions", "region_ids", default="", help="Comma-separated region IDs.")
@click.option("--all", "all_regions", is_flag=True, help="Apply preset to all regions on the page.")
@_PASS_STATE
@_handle_errors
def style_apply_preset(
    state: _CliState,
    page_index: int,
    preset_name: str,
    region_ids: str,
    all_regions: bool,
) -> None:
    """Apply a saved style preset to selected regions on ``PAGE_INDEX``."""
    proj = _require_project(state)
    json_path = _resolve_page_json_path(proj, page_index)
    presets = load_style_presets()
    ids = [int(x.strip()) for x in region_ids.split(",") if x.strip()]
    if not all_regions and not ids:
        raise click.UsageError("Specify --regions <id1,id2> or --all.")
    state.session.snapshot(f"style_apply:{page_index}:{preset_name}", page_files=[json_path])
    if state.dry_run:
        _emit(state, {"ok": True, "dry_run": True, "page_index": page_index, "preset": preset_name, "regions": ids, "all": all_regions})
        return
    res = apply_preset_to_page(json_path, ids, preset_name, presets, all_regions=all_regions)
    _emit(state, res, f"Applied preset '{preset_name}' to {res['regions_updated']} region(s).")


# ---------------------------------------------------------------------------
# render group
# ---------------------------------------------------------------------------

@cli.group()
def render() -> None:
    """Run inpainting and final image rendering through MangaTranslator."""


@render.command("presets")
@_PASS_STATE
@_handle_errors
def render_presets(state: _CliState) -> None:
    """List available render/export presets."""
    items = list(EXPORT_PRESETS.values())
    if state.json_mode:
        _emit(state, {"ok": True, "presets": items})
    else:
        rows = [[p["name"], p["description"]] for p in items]
        state.skin.table(["Preset", "Description"], rows)


@render.command("inpaint")
@click.option("--engine", default=None, help="Engine backend (mtu or koharu; defaults to agent_cli.engine).")
@click.argument("inputs", nargs=-1, required=False)
@click.option("--pages", "pages_spec", default=None)
@click.option("--overwrite/--no-overwrite", default=True, show_default=True)
@click.option("--timeout-sec", type=int, default=3600, show_default=True)
@add_engine_param_options
@_PASS_STATE
@_handle_errors
def render_inpaint(
    state: _CliState,
    inputs: tuple[str, ...],
    pages_spec: Optional[str],
    overwrite: bool,
    timeout_sec: int,
    **engine_kwargs: Any,
) -> None:
    """Erase text using existing ``mask_raw`` fast path (or full ``inpaint_only``)."""
    effective_engine = engine_kwargs.pop("engine", None) or str(load_cli_config().get("engine") or "mtu")
    engine_overrides = extract_engine_overrides(engine_kwargs)
    proj = _require_or_auto_project(state, inputs)
    state.session.snapshot("render_inpaint")
    res = run_inpaint(
        proj,
        engine=effective_engine,
        pages_spec=pages_spec,
        config_overrides=engine_overrides or None,
        overwrite=overwrite,
        timeout_sec=timeout_sec,
    )
    _emit(state, res, f"Inpaint ok={res['ok']} processed={res['processed']} failed={res['failed']} log={res.get('log_file') or '-'}")


@render.command("run")
@click.option("--engine", default=None, help="Engine backend (mtu or koharu; defaults to agent_cli.engine).")
@click.argument("inputs", nargs=-1, required=False)
@click.option("--preset", default="chinese_png", show_default=True)
@click.option("--output-dir", default=None, type=click.Path(file_okay=False))
@click.option("--format", "output_format", default=None)
@click.option("--pages", "pages_spec", default=None)
@click.option("--overwrite/--no-overwrite", default=True, show_default=True)
@click.option("--timeout-sec", type=int, default=3600, show_default=True)
@add_engine_param_options
@_PASS_STATE
@_handle_errors
def render_run(
    state: _CliState,
    inputs: tuple[str, ...],
    preset: str,
    output_dir: Optional[str],
    output_format: Optional[str],
    pages_spec: Optional[str],
    overwrite: bool,
    timeout_sec: int,
    **engine_kwargs: Any,
) -> None:
    """Render translated pages via the configured engine backend."""
    effective_engine = engine_kwargs.pop("engine", None) or str(load_cli_config().get("engine") or "mtu")
    engine_overrides = extract_engine_overrides(engine_kwargs)
    proj = _require_or_auto_project(state, inputs)
    state.session.snapshot("render_run")
    res = render_pages(
        proj,
        engine=effective_engine,
        preset=preset,
        output_dir=output_dir,
        output_format=output_format,
        pages_spec=pages_spec,
        config_overrides=engine_overrides or None,
        overwrite=overwrite,
        timeout_sec=timeout_sec,
    )
    _emit(state, res, f"Render ok={res['ok']} processed={res['processed']} failed={res['failed']} log={res.get('log_file') or '-'}")


# ---------------------------------------------------------------------------
# glossary group
# ---------------------------------------------------------------------------

@cli.group()
def glossary() -> None:
    """List, inspect, and delete standalone glossary files under dict/glossaries/."""


@glossary.command("list")
@_PASS_STATE
@_handle_errors
def glossary_list(state: _CliState) -> None:
    """List available glossaries under ``dict/glossaries/``."""
    items = list_glossary_files()
    payload = {"ok": True, "glossaries": items}
    if state.json_mode:
        _emit(state, payload)
    else:
        rows = [[g["name"], g["filename"], str(g["term_count"])] for g in items]
        state.skin.table(["Name", "File", "Terms"], rows)


@glossary.command("show")
@click.argument("name")
@_PASS_STATE
@_handle_errors
def glossary_show(state: _CliState, name: str) -> None:
    """Display the contents of a glossary file."""
    path = resolve_glossary_path(name, for_save=False)
    data = load_glossary_file(path)
    payload = {"ok": True, "name": path.stem, "path": str(path), "glossary": data}
    _emit(state, payload)


@glossary.command("delete")
@click.argument("name")
@_PASS_STATE
@_handle_errors
def glossary_delete(state: _CliState, name: str) -> None:
    """Delete a glossary file from ``dict/glossaries/``."""
    path = resolve_glossary_path(name, for_save=False)
    if not path.is_file():
        raise FileNotFoundError(f"Glossary file not found: {path}")
    path.unlink()
    _emit(state, {"ok": True, "deleted": str(path)}, f"Deleted glossary {path}")


# ---------------------------------------------------------------------------
# session group
# ---------------------------------------------------------------------------

@cli.group()
def session() -> None:
    """Inspect session status and undo/redo history."""


@session.command("status")
@_PASS_STATE
@_handle_errors
def session_status(state: _CliState) -> None:
    """Report active project path, modified flag, and undo/redo depths."""
    payload = {
        "ok": True,
        "has_project": state.session.has_project(),
        "project_path": str(state.session.project_path) if state.session.project_path else None,
        "modified": state.session._modified,
        "undo_depth": len(state.session.undo_stack),
        "redo_depth": len(state.session.redo_stack),
    }
    _emit(state, payload)


@session.command("undo")
@_PASS_STATE
@_handle_errors
def session_undo(state: _CliState) -> None:
    """Undo the most recent state change in the current session."""
    res = state.session.undo()
    _emit(state, res)


@session.command("redo")
@_PASS_STATE
@_handle_errors
def session_redo(state: _CliState) -> None:
    """Redo the most recently undone change in the current session."""
    res = state.session.redo()
    _emit(state, res)


@session.command("history")
@_PASS_STATE
@_handle_errors
def session_history(state: _CliState) -> None:
    """Show undo and redo stack entries."""
    _emit(state, {"ok": True, **state.session.history()})
