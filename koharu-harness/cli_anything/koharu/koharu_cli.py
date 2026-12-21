"""Click CLI and interactive ReplSkin shell for cli-anything-koharu."""

from __future__ import annotations

import functools
import json
import os
import shlex
import sys
from pathlib import Path
from typing import Any, Callable, Optional

import click

from cli_anything.koharu import __version__
from cli_anything.koharu.core.edit import apply_ops, extract_page_blocks, get_layer, get_page
from cli_anything.koharu.core.export import (
    SUPPORTED_EXPORT_FORMATS,
    build_export_format,
    export_pages,
)
from cli_anything.koharu.core.mcp_client import (
    DEFAULT_MCP_URL,
    KoharuMcpClient,
    KoharuMcpError,
)
from cli_anything.koharu.core.pipeline import (
    normalize_stages,
    normalize_target,
    run_stages,
    stop_runs,
    unload_models,
    wait_run,
)
from cli_anything.koharu.core.project import extract_page_ids, get_project, import_paths
from cli_anything.koharu.core.view import save_page_preview
from cli_anything.koharu.utils.repl_skin import ReplSkin


def _ensure_utf8_stdio() -> None:
    """Reconfigure stdout/stderr to UTF-8 where supported to prevent Windows GBK crashes."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and not getattr(stream, "closed", True):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


class _CliState:
    """Shared Click context state across command invocations and REPL sessions."""

    def __init__(self) -> None:
        self.json_mode: bool = False
        self.dry_run: bool = False
        self.mcp_url: str = os.environ.get("KOHARU_MCP_URL", DEFAULT_MCP_URL)
        self.repl_mode: bool = False
        self.skin: ReplSkin = ReplSkin("koharu", version=__version__)
        self._client: Optional[KoharuMcpClient] = None

    def get_client(self) -> KoharuMcpClient:
        if self._client is None or self._client.mcp_url != self.mcp_url:
            self._client = KoharuMcpClient(mcp_url=self.mcp_url)
        return self._client


_PASS_STATE = click.make_pass_decorator(_CliState, ensure=True)


def _emit(state: _CliState, payload: dict[str, Any], human_text: Optional[str] = None) -> None:
    """Emit either compact single-line JSON (in ``--json`` mode) or human-readable output."""
    if state.json_mode:
        click.echo(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        return
    if human_text is not None:
        click.echo(human_text)
    else:
        click.echo(json.dumps(payload, ensure_ascii=False, indent=2))


def _handle_errors(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Convert KoharuMcpError and unexpected exceptions into structured CLI/JSON errors."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        ctx = click.get_current_context(silent=True)
        state = ctx.find_object(_CliState) if ctx is not None else None
        json_mode = bool(state.json_mode) if state is not None else False
        try:
            return fn(*args, **kwargs)
        except KoharuMcpError as exc:
            payload = {
                "ok": False,
                "error": exc.error,
                "message": str(exc),
                "exit_code": exc.exit_code,
                "details": exc.details,
            }
            if json_mode:
                click.echo(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            else:
                click.echo(f"Error [{exc.error}]: {exc}", err=True)
            if state is not None and state.repl_mode:
                return None
            sys.exit(exc.exit_code)
        except click.ClickException:
            raise
        except Exception as exc:
            payload = {
                "ok": False,
                "error": type(exc).__name__,
                "message": str(exc),
            }
            if json_mode:
                click.echo(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            else:
                click.echo(f"Error: {exc}", err=True)
            if state is not None and state.repl_mode:
                return None
            sys.exit(1)

    return wrapper


def _split_csv_list(values: tuple[str, ...]) -> list[str]:
    items: list[str] = []
    for raw in values:
        for part in str(raw).split(","):
            cleaned = part.strip()
            if cleaned:
                items.append(cleaned)
    return items


def _parse_region_opt(raw: Optional[str]) -> Optional[dict[str, float]]:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise KoharuMcpError(
            "Invalid --region format: expected 'x,y,width,height'.",
            error="invalid_region",
            exit_code=2,
        )
    try:
        x, y, width, height = (float(p) for p in parts)
    except ValueError as exc:
        raise KoharuMcpError(
            f"Invalid numeric value in --region '{raw}': {exc}",
            error="invalid_region",
            exit_code=2,
        ) from exc
    return {"x": x, "y": y, "width": width, "height": height}


@click.group(invoke_without_command=True)
@click.option("--json", "json_mode", is_flag=True, help="Emit compact single-line JSON output.")
@click.option(
    "--mcp-url",
    default=None,
    help=f"Koharu MCP Streamable HTTP endpoint (default: {DEFAULT_MCP_URL}).",
)
@click.option("--dry-run", is_flag=True, help="Validate arguments and print planned payload without executing.")
@click.version_option(version=__version__, prog_name="cli-anything-koharu")
@click.pass_context
def cli(ctx: click.Context, json_mode: bool, mcp_url: Optional[str], dry_run: bool) -> None:
    """CLI-Anything harness for Koharu 0.127.x via its local MCP Streamable HTTP server."""
    state = ctx.ensure_object(_CliState)
    state.json_mode = json_mode or state.json_mode
    state.dry_run = dry_run or state.dry_run
    if mcp_url:
        state.mcp_url = mcp_url

    if ctx.invoked_subcommand is None:
        ctx.invoke(repl)


@cli.command("doctor")
@_PASS_STATE
@_handle_errors
def doctor_cmd(state: _CliState) -> None:
    """Check Koharu MCP connectivity, session handshake, and exposed tools."""
    if state.dry_run:
        _emit(
            state,
            {"ok": True, "dry_run": True, "mcp_url": state.mcp_url, "action": "doctor"},
            f"[dry-run] Would check Koharu MCP health at {state.mcp_url}",
        )
        return
    report = state.get_client().health_check()
    human = (
        f"Koharu MCP OK: {report['mcp_url']} "
        f"(session={report.get('session_id') or 'none'}, tools={report['tool_count']})"
    )
    _emit(state, report, human)


# ── project ───────────────────────────────────────────────────────────

@cli.group("project")
def project_group() -> None:
    """Inspect active Koharu project or import pages."""


@project_group.command("status")
@_PASS_STATE
@_handle_errors
def project_status_cmd(state: _CliState) -> None:
    """Show current Koharu project status and ordered page IDs."""
    if state.dry_run:
        _emit(state, {"ok": True, "dry_run": True, "tool": "get_project", "arguments": {}})
        return
    proj = get_project(state.get_client())
    page_ids = extract_page_ids(proj)
    payload = {"ok": True, "project": proj, "page_ids": page_ids, "page_count": len(page_ids)}
    _emit(state, payload, f"Project pages ({len(page_ids)}): {', '.join(str(p) for p in page_ids)}")


@project_group.command("import")
@click.argument("paths", nargs=-1, required=True)
@_PASS_STATE
@_handle_errors
def project_import_cmd(state: _CliState, paths: tuple[str, ...]) -> None:
    """Import one or more files or folders into Koharu (resolved to absolute paths)."""
    abs_paths = [str(Path(p).expanduser().resolve()) for p in paths]
    if state.dry_run:
        _emit(
            state,
            {"ok": True, "dry_run": True, "tool": "import", "arguments": {"paths": abs_paths}},
        )
        return
    result = import_paths(state.get_client(), paths)
    _emit(state, {"ok": True, "paths": abs_paths, "result": result}, f"Imported {len(abs_paths)} path(s).")


# ── page ──────────────────────────────────────────────────────────────

@cli.group("page")
def page_group() -> None:
    """Inspect Koharu pages, extracted text blocks, and rendered previews."""


@page_group.command("get")
@click.argument("page_id")
@_PASS_STATE
@_handle_errors
def page_get_cmd(state: _CliState, page_id: str) -> None:
    """Fetch raw Koharu page payload for PAGE_ID."""
    if state.dry_run:
        _emit(state, {"ok": True, "dry_run": True, "tool": "get_page", "arguments": {"page": page_id}})
        return
    page = get_page(state.get_client(), page_id)
    _emit(state, {"ok": True, "page_id": page_id, "page": page})


@page_group.command("blocks")
@click.argument("page_id")
@_PASS_STATE
@_handle_errors
def page_blocks_cmd(state: _CliState, page_id: str) -> None:
    """Extract normalized text blocks in reading order from PAGE_ID."""
    if state.dry_run:
        _emit(state, {"ok": True, "dry_run": True, "tool": "get_page", "arguments": {"page": page_id}})
        return
    page = get_page(state.get_client(), page_id)
    blocks = extract_page_blocks(page)
    _emit(
        state,
        {"ok": True, "page_id": page_id, "count": len(blocks), "blocks": blocks},
        f"Page {page_id}: {len(blocks)} text block(s).",
    )


@page_group.command("view")
@click.argument("page_id")
@click.option("--out", "out_path", required=True, help="Output JPEG file path.")
@click.option("--original", is_flag=True, help="Request original unedited page image.")
@click.option("--region", default=None, help="Optional crop region as 'x,y,width,height'.")
@_PASS_STATE
@_handle_errors
def page_view_cmd(
    state: _CliState,
    page_id: str,
    out_path: str,
    original: bool,
    region: Optional[str],
) -> None:
    """Render a JPEG preview of PAGE_ID and save it to --out."""
    parsed_region = _parse_region_opt(region)
    if state.dry_run:
        _emit(
            state,
            {
                "ok": True,
                "dry_run": True,
                "tool": "view",
                "arguments": {"page": page_id, "original": bool(original), "region": parsed_region},
                "out_path": str(Path(out_path).expanduser().resolve()),
            },
        )
        return
    info = save_page_preview(
        state.get_client(),
        page_id,
        out_path,
        original=original,
        region=parsed_region,
    )
    payload = {"ok": True, **info}
    _emit(
        state,
        payload,
        f"Saved preview for page {page_id} -> {info['out_path']} ({info['bytes']} bytes).",
    )


# ── layer ─────────────────────────────────────────────────────────────

@cli.group("layer")
def layer_group() -> None:
    """Inspect individual Koharu layers or blocks."""


@layer_group.command("get")
@click.argument("layer_id")
@_PASS_STATE
@_handle_errors
def layer_get_cmd(state: _CliState, layer_id: str) -> None:
    """Fetch a single Koharu layer by LAYER_ID."""
    if state.dry_run:
        _emit(
            state,
            {"ok": True, "dry_run": True, "tool": "get_layer", "arguments": {"layer": layer_id}},
        )
        return
    layer = get_layer(state.get_client(), layer_id)
    _emit(state, {"ok": True, "layer_id": layer_id, "layer": layer})


# ── pipeline ──────────────────────────────────────────────────────────

@cli.group("pipeline")
def pipeline_group() -> None:
    """Run, monitor, stop, or unload Koharu processing pipelines."""


@pipeline_group.command("run")
@click.option(
    "--stages",
    default="detect,recognize,inpaint,translate",
    show_default=True,
    help="Comma-separated stages: detect,recognize,inpaint,translate.",
)
@click.option(
    "--target-pages",
    multiple=True,
    help="Target page ID(s) (comma-separated or repeated). Defaults to whole project.",
)
@click.option(
    "--target-blocks",
    multiple=True,
    help="Target block/layer ID(s) (comma-separated or repeated).",
)
@click.option("--no-wait", is_flag=True, help="Return immediately after starting the run.")
@click.option("--timeout", "timeout_sec", type=float, default=1800.0, show_default=True, help="Wait timeout in seconds.")
@_PASS_STATE
@_handle_errors
def pipeline_run_cmd(
    state: _CliState,
    stages: str,
    target_pages: tuple[str, ...],
    target_blocks: tuple[str, ...],
    no_wait: bool,
    timeout_sec: float,
) -> None:
    """Run Koharu pipeline stages and optionally wait for completion."""
    page_list = _split_csv_list(target_pages)
    block_list = _split_csv_list(target_blocks)
    if page_list and block_list:
        raise KoharuMcpError(
            "Specify either --target-pages or --target-blocks, not both.",
            error="invalid_target",
            exit_code=2,
        )
    target: str | dict[str, Any] = "project"
    if page_list:
        target = {"pages": page_list}
    elif block_list:
        target = {"blocks": block_list}

    norm_stages = normalize_stages(stages)
    norm_target = normalize_target(target)

    if state.dry_run:
        _emit(
            state,
            {
                "ok": True,
                "dry_run": True,
                "tool": "run",
                "arguments": {"target": norm_target, "stages": norm_stages},
                "wait": not no_wait,
            },
        )
        return

    client = state.get_client()
    started = run_stages(client, norm_stages, target=norm_target)
    run_id = started.get("run")
    if no_wait or run_id is None:
        _emit(
            state,
            {"ok": True, "started": started, "waited": False},
            f"Started pipeline run {run_id} (stages={','.join(norm_stages)}).",
        )
        return

    waited = wait_run(client, int(run_id), timeout_sec=timeout_sec)
    _emit(
        state,
        {"ok": True, "started": started, "waited": True, "result": waited},
        f"Pipeline run {run_id} finished with status '{waited['status']}'.",
    )


@pipeline_group.command("stop")
@_PASS_STATE
@_handle_errors
def pipeline_stop_cmd(state: _CliState) -> None:
    """Stop active Koharu pipeline runs."""
    if state.dry_run:
        _emit(state, {"ok": True, "dry_run": True, "tool": "stop", "arguments": {}})
        return
    result = stop_runs(state.get_client())
    _emit(state, {"ok": True, "result": result}, "Requested Koharu pipeline stop.")


@pipeline_group.command("unload")
@_PASS_STATE
@_handle_errors
def pipeline_unload_cmd(state: _CliState) -> None:
    """Unload Koharu inference models to free GPU/CPU memory."""
    if state.dry_run:
        _emit(state, {"ok": True, "dry_run": True, "tool": "unload", "arguments": {}})
        return
    result = unload_models(state.get_client())
    _emit(state, {"ok": True, "result": result}, "Unloaded Koharu models.")


# ── edit ──────────────────────────────────────────────────────────────

@cli.group("edit")
def edit_group() -> None:
    """Apply atomic edit operations to Koharu pages and layers."""


@edit_group.command("apply")
@click.option("--label", required=True, help="Undo-history label for this edit batch.")
@click.option("--ops-json", required=True, help="JSON array of Koharu edit operation objects.")
@_PASS_STATE
@_handle_errors
def edit_apply_cmd(state: _CliState, label: str, ops_json: str) -> None:
    """Apply a JSON list of edit operations via Koharu ``edit``."""
    try:
        ops = json.loads(ops_json)
    except json.JSONDecodeError as exc:
        raise KoharuMcpError(
            f"Invalid --ops-json payload: {exc}",
            error="invalid_json",
            exit_code=2,
        ) from exc
    if not isinstance(ops, list) or not all(isinstance(op, dict) for op in ops):
        raise KoharuMcpError(
            "--ops-json must decode to a JSON array of objects.",
            error="invalid_arguments",
            exit_code=2,
        )

    if state.dry_run:
        _emit(
            state,
            {"ok": True, "dry_run": True, "tool": "edit", "arguments": {"label": label, "ops": ops}},
        )
        return
    result = apply_ops(state.get_client(), label, ops)
    _emit(state, {"ok": True, "label": label, "ops_count": len(ops), "result": result}, f"Applied {len(ops)} op(s) [{label}].")


# ── export ────────────────────────────────────────────────────────────

@cli.command("export")
@click.argument("destination")
@click.option(
    "--format",
    "fmt",
    type=click.Choice(SUPPORTED_EXPORT_FORMATS, case_sensitive=False),
    default="png",
    show_default=True,
    help="Export output format.",
)
@click.option("--quality", type=int, default=95, show_default=True, help="Quality (1-100) for lossy image formats.")
@click.option("--pages", multiple=True, help="Optional page ID(s) to export (comma-separated or repeated).")
@_PASS_STATE
@_handle_errors
def export_cmd(
    state: _CliState,
    destination: str,
    fmt: str,
    quality: int,
    pages: tuple[str, ...],
) -> None:
    """Export rendered pages from Koharu to DESTINATION."""
    page_list = _split_csv_list(pages) or None
    abs_dest = str(Path(destination).expanduser().resolve())
    fmt_payload = build_export_format(fmt, quality=quality)

    if state.dry_run:
        _emit(
            state,
            {
                "ok": True,
                "dry_run": True,
                "tool": "export",
                "arguments": {
                    "destination": abs_dest,
                    "pages": page_list,
                    "format": fmt_payload,
                },
            },
        )
        return

    result = export_pages(
        state.get_client(),
        destination,
        fmt=fmt,
        pages=page_list,
        quality=quality,
    )
    _emit(
        state,
        {
            "ok": True,
            "destination": abs_dest,
            "format": fmt_payload,
            "pages": page_list,
            "result": result,
        },
        f"Exported to {abs_dest} ({fmt}).",
    )


# ── repl ──────────────────────────────────────────────────────────────

@cli.command("repl")
@_PASS_STATE
def repl(state: _CliState) -> None:
    """Start the interactive ReplSkin terminal shell."""
    state.repl_mode = True
    skin = state.skin
    skin.print_banner()
    commands_help = {
        "doctor": "Check Koharu MCP connectivity and available tools",
        "project status | import <paths...>": "Inspect project or import absolute paths",
        "page get|blocks|view <page_id>": "Inspect page tree, text blocks, or save JPEG preview",
        "layer get <layer_id>": "Inspect a single layer or block",
        "pipeline run|stop|unload": "Run stages, cancel active runs, or unload models",
        "edit apply --label ... --ops-json ...": "Apply atomic edit operations",
        "export <dest> --format ...": "Export pages as png/jpeg/webp/avif/jxl/psd/cbz/pdf",
        "help": "Show this help message",
        "quit / exit": "Exit the REPL",
    }
    try:
        pt_session = skin.create_prompt_session()
    except Exception:
        pt_session = None

    try:
        while True:
            try:
                line = skin.get_input(pt_session, context=state.mcp_url)
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                continue
            low = line.lower()
            if low in {"quit", "exit", "q"}:
                break
            if low in {"help", "?"}:
                skin.help(commands_help)
                continue
            try:
                args = shlex.split(line, posix=(sys.platform != "win32"))
            except ValueError as exc:
                skin.error(f"Parse error: {exc}")
                continue
            try:
                cli.main(args=args, standalone_mode=False, obj=state)
            except SystemExit:
                continue
            except click.ClickException as exc:
                skin.error(exc.format_message())
            except Exception as exc:
                skin.error(str(exc))
    finally:
        state.repl_mode = False
        skin.print_goodbye()


def main() -> None:
    """Console script entry point for ``cli-anything-koharu``."""
    _ensure_utf8_stdio()
    cli(obj=_CliState())
