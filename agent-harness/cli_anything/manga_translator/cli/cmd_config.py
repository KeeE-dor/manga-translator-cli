"""Config, logs, and environment diagnostics (``doctor``) Click command groups."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import click
from cli_anything.manga_translator.translators.registry import pipeline_modes

from cli_anything.manga_translator.cli.app import (
    _PASS_STATE,
    _CliState,
    _emit,
    _handle_errors,
    _parse_cli_value,
    _require_project,
    _set_nested_key,
    _unset_nested_key,
    cli,
)
from cli_anything.manga_translator.core.cli_config import (
    DEFAULT_CLI_CONFIG,
    DEPRECATED_AGENT_CLI_KEYS,
    get_cli_config_paths,
    load_cli_config,
    save_cli_config,
)
from cli_anything.manga_translator.core.engine_params import (
    SECTIONS as ENGINE_PARAM_SECTIONS,
    list_engine_params,
    load_engine_config,
    reset_engine_config,
    set_engine_param,
)
from cli_anything.manga_translator.diagnostics.doctor import (
    format_doctor_report,
    run_doctor,
)
from cli_anything.manga_translator.engines.registry import list_engines


# ---------------------------------------------------------------------------
# config group
# ---------------------------------------------------------------------------

@cli.group()
def config() -> None:
    """Inspect or modify project-level configuration overrides."""


@config.command("show")
@_PASS_STATE
@_handle_errors
def config_show(state: _CliState) -> None:
    """Show the active project's ``config_overrides`` dictionary."""
    proj = _require_project(state)
    payload = {"ok": True, "profile": proj.get("profile"), "config_overrides": proj.get("config_overrides") or {}}
    _emit(state, payload)


@config.command("set")
@click.argument("key")
@click.argument("value")
@_PASS_STATE
@_handle_errors
def config_set(state: _CliState, key: str, value: str) -> None:
    """Set a dotted configuration override key (e.g. ``ocr.ocr baberu_ocr``)."""
    proj = _require_project(state)
    state.session.snapshot(f"config_set:{key}")
    parsed = _parse_cli_value(value)
    overrides = proj.setdefault("config_overrides", {})
    _set_nested_key(overrides, key, parsed)
    _emit(state, {"ok": True, "key": key, "value": parsed}, f"Set {key} = {parsed!r}")


@config.command("unset")
@click.argument("key")
@_PASS_STATE
@_handle_errors
def config_unset(state: _CliState, key: str) -> None:
    """Remove a dotted configuration override key."""
    proj = _require_project(state)
    overrides = proj.setdefault("config_overrides", {})
    state.session.snapshot(f"config_unset:{key}")
    removed = _unset_nested_key(overrides, key)
    _emit(state, {"ok": True, "key": key, "removed": removed}, f"Unset {key} (removed={removed})")


@config.command("cli-show")
@_PASS_STATE
@_handle_errors
def config_cli_show(state: _CliState) -> None:
    """Show effective global CLI preferences (config/config.json -> agent_cli)."""
    user_path, example_path = get_cli_config_paths()
    cfg = load_cli_config()
    payload = {
        "ok": True,
        "user_config_path": str(user_path),
        "user_config_exists": user_path.is_file(),
        "example_config_path": str(example_path),
        "config": cfg,
    }
    _emit(
        state,
        payload,
        f"CLI config (via={cfg.get('via')}, engine={cfg.get('engine', 'mtu')}, batch_pages={cfg.get('batch_pages')}) "
        f"from {user_path if user_path.is_file() else example_path}",
    )


@config.command("cli-set")
@click.argument("key")
@click.argument("value")
@_PASS_STATE
@_handle_errors
def config_cli_set(state: _CliState, key: str, value: str) -> None:
    """Set one preference in global ``config/config.json`` (``agent_cli`` section)."""
    cfg = load_cli_config()
    parsed = _parse_cli_value(value)
    if key == "via":
        norm_via = str(parsed or "").strip().lower()
        if norm_via not in pipeline_modes():
            raise click.UsageError(
                f"Invalid via '{norm_via}'. Expected gemlatch, cdp, agent, api, cmd, or builtin."
            )
        cfg["via"] = norm_via
    elif key == "engine":
        norm_engine = str(parsed or "").strip().lower()
        available = list_engines()
        if available and norm_engine not in available:
            raise click.UsageError(
                f"Invalid engine '{norm_engine}'. Available engines: {', '.join(available)}."
            )
        cfg["engine"] = norm_engine or "mtu"
    elif key == "self_translate":
        flag = bool(parsed)
        if flag:
            cfg["via"] = "agent"
        elif cfg.get("via") == "agent":
            cfg["via"] = "gemlatch"
    elif key in DEPRECATED_AGENT_CLI_KEYS:
        engine_target = {
            "target_lang": "translator.target_lang",
            "semantic_linebreak": "render.semantic_linebreak",
            "extract_glossary": "translator.extract_glossary",
            "overwrite": "cli.overwrite",
            "context_size": "cli.context_size",
        }.get(key, key)
        raise click.UsageError(
            f"CLI key '{key}' has moved to engine config. Use `manga-translator-cli config engine-set {engine_target} <value>` instead."
        )
    else:
        cfg[key] = parsed
    cfg.pop("self_translate", None)
    saved = save_cli_config(cfg) if not state.dry_run else get_cli_config_paths()[0]
    reported_val = cfg.get("via") if key == "self_translate" else cfg.get(key)
    reported_key = "via" if key == "self_translate" else key
    _emit(
        state,
        {"ok": True, "key": reported_key, "value": reported_val, "config_path": str(saved), "dry_run": state.dry_run},
        f"Updated CLI config {reported_key}={reported_val!r} ({saved})",
    )


@config.command("cli-reset")
@_PASS_STATE
@_handle_errors
def config_cli_reset(state: _CliState) -> None:
    """Reset ``agent_cli`` in ``config/config.json`` back to ``config/config-example.json`` defaults."""
    user_path, example_path = get_cli_config_paths()
    base = dict(DEFAULT_CLI_CONFIG)
    if example_path.is_file():
        try:
            loaded = json.loads(example_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                if isinstance(loaded.get("agent_cli"), dict):
                    base.update(loaded["agent_cli"])
                else:
                    for k, v in loaded.items():
                        if k in DEFAULT_CLI_CONFIG:
                            base[k] = v
        except Exception:
            pass
    if not state.dry_run:
        save_cli_config(base)
    _emit(state, {"ok": True, "config_path": str(user_path), "config": base}, f"Reset CLI config at {user_path}")


@config.command("list-params")
@click.option(
    "--section",
    type=click.Choice(list(ENGINE_PARAM_SECTIONS) + ["root"]),
    default=None,
    help="Filter engine parameters by Config section.",
)
@_PASS_STATE
@_handle_errors
def config_list_params(state: _CliState, section: Optional[str]) -> None:
    """List all MTU engine parameters (detector, ocr, inpainter, render, translator, etc.)."""
    params = list_engine_params(section=section)
    if state.json_mode:
        _emit(state, {"ok": True, "section": section or "all", "count": len(params), "params": params})
    else:
        rows = [
            [
                p["name"],
                p["type"],
                str(p["current_value"]),
                ", ".join(p["choices"]) if p["choices"] else "",
            ]
            for p in params
        ]
        state.skin.table(["Parameter", "Type", "Current", "Choices"], rows)


@config.command("engine-show")
@_PASS_STATE
@_handle_errors
def config_engine_show(state: _CliState) -> None:
    """Display persistent engine parameters from ``config/config.json``."""
    cfg = load_engine_config()
    if state.json_mode:
        _emit(state, {"ok": True, "engine_config": cfg})
    else:
        click.echo(json.dumps(cfg, ensure_ascii=False, indent=2))


@config.command("engine-set")
@click.argument("key")
@click.argument("value")
@_PASS_STATE
@_handle_errors
def config_engine_set(state: _CliState, key: str, value: str) -> None:
    """Persist an engine parameter (e.g. ``detector.detector koharu_layout_highres``) to ``config/config.json``."""
    if state.dry_run:
        from cli_anything.manga_translator.core.engine_params import build_engine_overrides, validate_engine_overrides

        validated = validate_engine_overrides(build_engine_overrides({}, [f"{key}={value}"]))
        _emit(state, {"ok": True, "key": key, "override": validated, "dry_run": True}, f"[dry-run] Would set {key}={value}")
        return
    updated = set_engine_param(key, value)
    _emit(state, {"ok": True, "key": key, "value": value, "engine_config": updated}, f"Updated engine config {key}={value}")


@config.command("engine-reset")
@_PASS_STATE
@_handle_errors
def config_engine_reset(state: _CliState) -> None:
    """Reset ``config/config.json`` back to ``config/config-example.json`` defaults."""
    if state.dry_run:
        _emit(state, {"ok": True, "dry_run": True}, "[dry-run] Would reset engine config")
        return
    saved = reset_engine_config()
    _emit(state, {"ok": True, "config_path": str(saved)}, f"Reset engine config at {saved}")


@config.command("ui")
@click.option("--port", default=8765, type=int, show_default=True, help="Local HTTP port for the visual config editor.")
@click.option("--no-browser", is_flag=True, help="Do not automatically open the default browser.")
@click.option(
    "--export",
    "export_path",
    default=None,
    type=click.Path(dir_okay=False),
    help="Export a standalone offline HTML editor instead of starting a local server.",
)
@_PASS_STATE
@_handle_errors
def config_ui(state: _CliState, port: int, no_browser: bool, export_path: Optional[str]) -> None:
    """Open a lightweight visual web UI to edit ``config/config.json`` (or export a standalone HTML)."""
    from cli_anything.manga_translator.ui.config_ui import export_config_ui_html, serve_config_ui

    if export_path:
        out = export_config_ui_html(Path(export_path))
        _emit(state, {"ok": True, "html_path": str(out)}, f"Exported visual config editor to {out}")
        return
    if state.dry_run:
        _emit(
            state,
            {"ok": True, "url": f"http://127.0.0.1:{port}/", "dry_run": True},
            f"[dry-run] Would start visual config UI at http://127.0.0.1:{port}/",
        )
        return
    serve_config_ui(port=port, open_browser=not no_browser)


# ---------------------------------------------------------------------------
# Environment diagnostics (doctor)
# ---------------------------------------------------------------------------

@cli.command("doctor")
@click.option("--no-api", is_flag=True, help="Skip desktop API configuration check.")
@click.option("--no-gemlatch", is_flag=True, help="Skip GemLatch gateway connectivity check.")
@_PASS_STATE
@_handle_errors
def doctor_cmd(state: _CliState, no_api: bool, no_gemlatch: bool) -> None:
    """Inspect Python/CUDA, packages, configs, engines, models, API, and GemLatch health."""
    report = run_doctor(check_api=not no_api, check_gemlatch=not no_gemlatch)
    _emit(state, report, format_doctor_report(report))
    if not report.get("ok") and not state.repl_mode:
        sys.exit(2)


# ---------------------------------------------------------------------------
# logs group
# ---------------------------------------------------------------------------

@cli.group("logs")
def logs_group() -> None:
    """Inspect and clean CLI run logs in result/."""


@logs_group.command("list")
@click.option("--limit", default=30, show_default=True, type=int, help="Maximum number of log files to display.")
@_PASS_STATE
@_handle_errors
def logs_list(state: _CliState, limit: int) -> None:
    """List recent CLI log files and total disk usage."""
    from cli_anything.manga_translator.core.run_logger import list_run_logs, resolve_log_dir

    entries = list_run_logs()
    total_bytes = sum(int(item["size_bytes"]) for item in entries)
    shown = entries[: max(1, int(limit))]
    payload = {
        "ok": True,
        "log_dir": str(resolve_log_dir()),
        "total_files": len(entries),
        "total_bytes": total_bytes,
        "files": shown,
    }
    if state.json_mode:
        _emit(state, payload)
        return
    click.echo(f"Log directory: {payload['log_dir']} ({len(entries)} files, {total_bytes / 1024 / 1024:.2f} MB)")
    for item in shown:
        click.echo(f"  {item['modified']}  {item['size_bytes']:>9} B  {item['name']}")


@logs_group.command("clean")
@click.option("--keep-latest", default=20, show_default=True, type=int, help="Keep the N newest CLI log files.")
@click.option("--max-age-days", default=None, type=int, help="Also delete logs older than N days.")
@click.option("--all", "remove_all", is_flag=True, help="Delete all CLI log files.")
@_PASS_STATE
@_handle_errors
def logs_clean(
    state: _CliState,
    keep_latest: int,
    max_age_days: Optional[int],
    remove_all: bool,
) -> None:
    """Clean old CLI run logs (.jsonl and .log) from result/."""
    from cli_anything.manga_translator.core.run_logger import clean_run_logs

    res = clean_run_logs(
        keep_latest=keep_latest,
        max_age_days=max_age_days,
        remove_all=remove_all,
        dry_run=state.dry_run,
    )
    if state.json_mode:
        _emit(state, res)
        return
    action = "Would delete" if res["dry_run"] else "Deleted"
    click.echo(
        f"{action} {res['deleted_count']} log files ({res['freed_bytes'] / 1024 / 1024:.2f} MB), "
        f"kept {res['kept_count']} in {res['log_dir']}."
    )
