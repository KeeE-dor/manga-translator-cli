"""Click CLI root application, shared state, error handling, and interactive REPL."""

from __future__ import annotations

import functools
import json
import shlex
import sys
from pathlib import Path
from typing import Any, Callable, Optional

import click

from cli_anything.manga_translator import __version__
from cli_anything.manga_translator.core.api_translator import ApiTranslateError
from cli_anything.manga_translator.core.gemlatch_translator import GemlatchError
from cli_anything.manga_translator.core.manifest import get_work_json_path
from cli_anything.manga_translator.core.project import (
    create_project,
    open_project,
    refresh_project_pages,
    save_project,
)
from cli_anything.manga_translator.core.session import Session
from cli_anything.manga_translator.core.web_cdp_translator import WebCdpError
from cli_anything.manga_translator.utils.repl_skin import ReplSkin


def _ensure_utf8_stdio() -> None:
    """Reconfigure stdout/stderr to UTF-8 where supported to prevent Windows GBK crashes."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and not getattr(stream, "closed", True):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


class _CliState:
    """Shared Click context state across command invocations and REPL loops."""

    def __init__(self) -> None:
        self.json_mode: bool = False
        self.dry_run: bool = False
        self.project_path: Optional[Path] = None
        self.session: Session = Session()
        self.repl_mode: bool = False
        self.skin: ReplSkin = ReplSkin("manga-translator", version=__version__)


_PASS_STATE = click.make_pass_decorator(_CliState, ensure=True)


def _emit(state: _CliState, payload: dict[str, Any], human_text: Optional[str] = None) -> None:
    """Emit either single-line compact JSON (in ``--json`` mode) or clean human output."""
    if state.json_mode:
        click.echo(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        return
    if human_text is not None:
        click.echo(human_text)
    else:
        click.echo(json.dumps(payload, ensure_ascii=False, indent=2))


def _require_project(state: _CliState) -> dict[str, Any]:
    """Load the project referenced by ``--project`` if not already open in session."""
    if not state.session.has_project():
        if state.project_path is not None and state.project_path.is_file():
            loaded = open_project(state.project_path)
            state.session.set_project(loaded, state.project_path, modified=False)
        else:
            raise click.UsageError(
                "No project loaded. Pass --project <file.json> or run 'project new' / 'project open'."
            )
    assert state.session.project is not None
    return state.session.project


def _resolve_auto_project_path(inputs: tuple[str, ...]) -> Path:
    """Resolve ``<base_dir>/manga_translator_work/cli_project.json`` for auto-project commands."""
    first = Path(inputs[0]).expanduser().resolve()
    base_dir = first if first.is_dir() else first.parent
    return base_dir / "manga_translator_work" / "cli_project.json"


def _require_or_auto_project(state: _CliState, inputs: tuple[str, ...]) -> dict[str, Any]:
    """Return the active project, or auto-create/load one when ``inputs`` are passed without ``--project``."""
    if state.session.has_project():
        assert state.session.project is not None
        return state.session.project
    if state.project_path is None and inputs:
        auto_path = _resolve_auto_project_path(inputs)
        if auto_path.is_file():
            proj = open_project(auto_path)
            refresh_project_pages(proj)
            state.session.set_project(proj, auto_path, modified=False)
        else:
            proj = create_project(list(inputs), profile="default")
            if not state.dry_run:
                save_project(proj, auto_path)
            state.session.set_project(proj, auto_path, modified=False)
        state.project_path = auto_path
        return proj
    return _require_project(state)


def _parse_cli_value(raw: str) -> Any:
    """Parse a CLI configuration value as JSON when possible, falling back to plain string."""
    text = raw.strip()
    if text.lower() in {"true", "false", "null"}:
        return json.loads(text.lower())
    if text.startswith("{") or text.startswith("[") or text.startswith('"'):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return raw
    try:
        if "." in text:
            return float(text)
        return int(text)
    except ValueError:
        return raw


def _set_nested_key(target: dict[str, Any], dot_key: str, value: Any) -> None:
    """Assign ``value`` into nested dictionaries using dot-separated path notation."""
    parts = [p for p in dot_key.split(".") if p]
    if not parts:
        raise ValueError("Configuration key must not be empty.")
    cursor = target
    for part in parts[:-1]:
        node = cursor.get(part)
        if not isinstance(node, dict):
            node = {}
            cursor[part] = node
        cursor = node
    cursor[parts[-1]] = value


def _unset_nested_key(target: dict[str, Any], dot_key: str) -> bool:
    """Remove a nested key addressed by dot notation; return True if removed."""
    parts = [p for p in dot_key.split(".") if p]
    if not parts:
        return False
    cursor: Any = target
    for part in parts[:-1]:
        if not isinstance(cursor, dict) or part not in cursor:
            return False
        cursor = cursor[part]
    if isinstance(cursor, dict) and parts[-1] in cursor:
        del cursor[parts[-1]]
        return True
    return False


def _handle_errors(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator converting exceptions into clean CLI/JSON errors preserving GemLatch exit codes."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        ctx = click.get_current_context(silent=True)
        state = ctx.find_object(_CliState) if ctx is not None else None
        json_mode = bool(state.json_mode) if state is not None else False
        try:
            return fn(*args, **kwargs)
        except GemlatchError as exc:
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
        except WebCdpError as exc:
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
        except ApiTranslateError as exc:
            payload = {
                "ok": False,
                "error": exc.error,
                "message": str(exc),
                "exit_code": exc.exit_code,
                "refusal": exc.refusal,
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


def _resolve_page_json_path(project: dict[str, Any], page_index: int) -> Path:
    """Resolve the on-disk ``*_translations.json`` path for ``page_index``."""
    pages = project.get("pages") or []
    if not (0 <= page_index < len(pages)):
        raise IndexError(f"Page index {page_index} out of range (0..{max(0, len(pages) - 1)}).")
    page = pages[page_index]
    return Path(page["json_path"]) if page.get("json_path") else get_work_json_path(page["image_path"])


@click.group(invoke_without_command=True)
@click.option("--json", "json_mode", is_flag=True, help="Emit compact single-line JSON output to stdout.")
@click.option("--project", "project_path", type=click.Path(dir_okay=False), default=None, help="Path to project JSON file.")
@click.option("--dry-run", is_flag=True, help="Skip persisting automatic project changes.")
@click.version_option(version=__version__, prog_name="manga-translator-cli")
@click.pass_context
def cli(ctx: click.Context, json_mode: bool, project_path: Optional[str], dry_run: bool) -> None:
    """Standalone agent-native CLI for manga translation (100% MTU-editable output)."""
    state = ctx.ensure_object(_CliState)
    state.json_mode = json_mode or state.json_mode
    state.dry_run = dry_run or state.dry_run
    if project_path:
        state.project_path = Path(project_path).expanduser().resolve()
        if state.project_path.is_file() and not state.session.has_project():
            state.session.set_project(open_project(state.project_path), state.project_path, modified=False)

    if ctx.invoked_subcommand is None:
        ctx.invoke(repl)


@cli.result_callback()
@_PASS_STATE
def _auto_save_callback(state: _CliState, _result: Any, **_kwargs: Any) -> None:
    """Persist modified project state after single-shot CLI commands."""
    if state.repl_mode or state.dry_run:
        return
    if state.session.has_project() and state.session._modified and state.session.project_path is not None:
        state.session.save_session()


@cli.command("repl")
@_PASS_STATE
def repl(state: _CliState) -> None:
    """Start the interactive terminal shell powered by ``ReplSkin``."""
    state.repl_mode = True
    skin = state.skin
    skin.print_banner()
    commands_help = {
        "project new|open|save|info|status|profiles": "Manage manga translation projects",
        "config show|set|unset": "Edit runtime config overrides",
        "extract run": "Detect, OCR, and generate refined masks",
        "text export|apply|qa": "Export Compact TSV, apply patches, or run QA audit",
        "doctor": "Check Python/CUDA, packages, configs, models, API, and GemLatch health",
        "translate check-gemlatch|gemlatch": "Delegate translation via GemLatch",
        "region list|set|delete": "Inspect or edit page text regions",
        "style list-presets|apply-preset": "Manage saved editor style presets",
        "render inpaint|run|presets": "Inpaint and render final pages",
        "pipeline run": "Run full extract -> translate -> render pipeline",
        "roundtrip export": "Export white-background guide images for Gemini image roundtrip",
        "roundtrip apply": "Align returned Gemini images (SIFT+RANSAC) and composite onto originals",
        "session status|undo|redo|history": "Inspect session undo/redo stack",
        "help": "Show this help message",
        "quit / exit": "Exit the REPL",
    }
    try:
        pt_session = skin.create_prompt_session()
    except Exception:
        pt_session = None
    try:
        while True:
            proj_name = state.session.project.get("name", "") if state.session.project else ""
            try:
                line = skin.get_input(
                    pt_session,
                    project_name=proj_name,
                    modified=state.session._modified,
                )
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
    """Console script entry point for ``manga-translator-cli``."""
    _ensure_utf8_stdio()
    cli(obj=_CliState())
