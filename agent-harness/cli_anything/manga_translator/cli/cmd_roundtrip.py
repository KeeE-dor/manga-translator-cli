"""Standalone roundtrip CLI commands (``roundtrip export`` / ``roundtrip apply``)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import click

from cli_anything.manga_translator.cli.app import (
    _PASS_STATE,
    _CliState,
    _emit,
    _handle_errors,
    _require_or_auto_project,
    cli,
)
from cli_anything.manga_translator.core.cli_config import load_cli_config
from cli_anything.manga_translator.core.export import EXPORT_PRESETS
from cli_anything.manga_translator.engines.registry import get_engine
from cli_anything.manga_translator.pipeline.batch_executor import select_image_paths


@cli.group("roundtrip")
def roundtrip() -> None:
    """White-background guide export and SIFT+RANSAC direct patch composite commands."""


@roundtrip.command("export")
@click.argument("inputs", nargs=-1, required=False)
@click.option("--work-dir", default=None, type=click.Path(file_okay=False))
@click.option(
    "--detector",
    type=click.Choice(["auto", "koharu", "mtu"]),
    default="auto",
    show_default=True,
    help="Text region detector backend (auto prefers Koharu MCP, falls back to MTU).",
)
@click.option("--prompt-file", type=click.Path(exists=True, dir_okay=False), default=None)
@click.option("--koharu-mcp-url", default=None, help="Optional Koharu MCP endpoint URL.")
@click.option("--pages", "pages_spec", default=None)
@_PASS_STATE
@_handle_errors
def roundtrip_export(
    state: _CliState,
    inputs: tuple[str, ...],
    work_dir: Optional[str],
    detector: str,
    prompt_file: Optional[str],
    koharu_mcp_url: Optional[str],
    pages_spec: Optional[str],
) -> None:
    """Export white-background guide PNGs, region manifests, and prompt.txt."""
    cli_cfg = load_cli_config()
    eff_detector = detector or str(cli_cfg.get("roundtrip_detector") or "auto")
    eff_koharu_url = koharu_mcp_url or cli_cfg.get("koharu_mcp_url")
    proj = _require_or_auto_project(state, inputs)
    _, image_paths = select_image_paths(proj, pages_spec)

    prompt_text: Optional[str] = None
    if prompt_file:
        prompt_text = Path(prompt_file).read_text(encoding="utf-8").strip() or None

    backend = get_engine(
        "roundtrip",
        detector=eff_detector,
        koharu_mcp_url=eff_koharu_url,
    )
    res = backend.export_guides(
        image_paths,
        work_dir or proj.get("work_dir"),
        detector=eff_detector,
        prompt=prompt_text,
        koharu_mcp_url=eff_koharu_url,
    )
    _emit(state, res, f"Exported {res['exported']} guide image(s) to {res['guide_dir']}")


@roundtrip.command("apply")
@click.argument("inputs", nargs=-1, required=False)
@click.option(
    "--returned-dir",
    required=True,
    type=click.Path(exists=True, file_okay=False),
    help="Directory containing translated images returned from Gemini Web.",
)
@click.option("--output-dir", default=None, type=click.Path(file_okay=False))
@click.option("--preset", default="chinese_png", show_default=True)
@click.option(
    "--detector",
    type=click.Choice(["auto", "koharu", "mtu"]),
    default="auto",
    show_default=True,
)
@click.option("--work-dir", default=None, type=click.Path(file_okay=False))
@click.option("--feather-px", type=int, default=3, show_default=True)
@click.option("--koharu-mcp-url", default=None, help="Optional Koharu MCP endpoint URL.")
@click.option("--pages", "pages_spec", default=None)
@_PASS_STATE
@_handle_errors
def roundtrip_apply(
    state: _CliState,
    inputs: tuple[str, ...],
    returned_dir: str,
    output_dir: Optional[str],
    preset: str,
    detector: str,
    work_dir: Optional[str],
    feather_px: int,
    koharu_mcp_url: Optional[str],
    pages_spec: Optional[str],
) -> None:
    """Align returned Gemini images via SIFT+RANSAC and composite directly onto originals."""
    if preset not in EXPORT_PRESETS:
        raise click.UsageError(
            f"Unknown export preset '{preset}'. Available: {', '.join(sorted(EXPORT_PRESETS))}"
        )
    preset_cfg = EXPORT_PRESETS[preset]
    effective_chinese = False if output_dir else bool(preset_cfg["save_to_chinese_dir"])
    effective_format = str(preset_cfg["output_format"] or "png")

    cli_cfg = load_cli_config()
    eff_detector = detector or str(cli_cfg.get("roundtrip_detector") or "auto")
    eff_koharu_url = koharu_mcp_url or cli_cfg.get("koharu_mcp_url")
    proj = _require_or_auto_project(state, inputs)
    _, image_paths = select_image_paths(proj, pages_spec)

    backend = get_engine(
        "roundtrip",
        detector=eff_detector,
        koharu_mcp_url=eff_koharu_url,
    )
    res = backend.apply_returned(
        image_paths,
        returned_dir,
        output_dir=output_dir,
        save_to_chinese_dir=effective_chinese,
        output_format=effective_format,
        detector=eff_detector,
        koharu_mcp_url=eff_koharu_url,
        work_dir=work_dir or proj.get("work_dir"),
        feather_px=int(feather_px),
    )
    _emit(state, res, f"Applied {res['applied']} page(s), failed={res['failed']}")
