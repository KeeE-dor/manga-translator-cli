"""Pipeline Click command group (``pipeline run``)."""

from __future__ import annotations

from typing import Any, Optional

import click
from cli_anything.manga_translator.translators.registry import pipeline_modes
from click.core import ParameterSource

from cli_anything.manga_translator.cli.app import (
    _PASS_STATE,
    _CliState,
    _emit,
    _handle_errors,
    _require_or_auto_project,
    cli,
)
from cli_anything.manga_translator.core.cli_config import (
    GEMLATCH_ONLY_OPTIONS,
    load_cli_config,
    validate_cli_mode_exclusivity,
)
from cli_anything.manga_translator.core.engine_params import (
    add_engine_param_options,
    extract_engine_overrides,
    load_engine_config,
)
from cli_anything.manga_translator.core.export import run_pipeline


@cli.group()
def pipeline() -> None:
    """Run end-to-end extract -> translate -> inpaint -> render pipelines."""


@pipeline.command("run")
@click.option("--export-mtu", is_flag=True, help="Save editable Koharu text boxes next to original images. Existing MTU JSON is preserved.")
@click.argument("inputs", nargs=-1, required=False)
@click.option(
    "--engine",
    default="mtu",
    show_default=True,
    help="Vision/OCR/inpainting/rendering engine backend name (defaults to agent_cli.engine in config/config.json).",
)
@click.option("--via", "--mode", "via", type=click.Choice(pipeline_modes()), default="gemlatch", show_default=True)
@click.option("--self-translate/--no-self-translate", default=False, show_default=True, help="Translate directly by the calling AI Agent without GemLatch (mutually exclusive with --via gemlatch / --via api).")
@click.option("--api-provider", type=click.Choice(["openai", "gemini", "sakura"]), default=None, help="Override desktop API provider for --via api (defaults to config/config.json + .env).")
@click.option("--api-model", default=None, help="Override desktop API model for --via api.")
@click.option("--api-base", default=None, help="Override desktop API base URL for --via api.")
@click.option("--target-lang", default="CHS", show_default=True)
@click.option("--prompt-file", type=click.Path(exists=True, dir_okay=False), default=None)
@click.option("--translate-cmd", default=None, help="External command for --via cmd (reads TSV from stdin, outputs translated TSV to stdout).")
@click.option("--batch-regions", type=int, default=150, show_default=True)
@click.option("--preset", default="chinese_png", show_default=True)
@click.option("--output-dir", default=None, type=click.Path(file_okay=False))
@click.option("--inpaint/--no-inpaint", default=True, show_default=True, help="Run mask-reuse inpainting before render.")
@click.option("--render/--no-render", "render_enabled", default=True, show_default=True, help="Render final translated images.")
@click.option("--concurrent/--no-concurrent", default=True, show_default=True, help="Enable page-level concurrent Extract <-> Translate <-> Render pipeline.")
@click.option("--pages", "pages_spec", default=None)
@click.option("--port", type=int, default=3006, show_default=True)
@click.option("--cdp-port", type=int, default=9333, show_default=True)
@click.option(
    "--cdp-site",
    type=click.Choice(["auto", "gemini", "chatgpt", "claude", "aistudio", "deepseek", "qwen"]),
    default="auto",
    show_default=True,
    help="Target web AI site profile for --via cdp.",
)
@click.option("--cdp-url", default=None, help="Optional full HTTP CDP endpoint URL for --via cdp.")
@click.option("--mention", default="Gemlatch", show_default=True)
@click.option("--web-model", default=None)
@click.option("--ui-mode", default=None)
@click.option("--gemlatch-bin", default=None)
@click.option("--max-retries", type=int, default=3, show_default=True)
@click.option("--batch-pages", type=click.IntRange(min=1), default=5, show_default=True, help="Maximum pages per text batch. Explicitly setting this selects Koharu CDP external mode unless --koharu-mode or multimodal is specified.")
@click.option("--skip-on-refusal/--no-skip-on-refusal", default=True, show_default=True)
@click.option("--prompt-refresh-every", type=int, default=30, show_default=True, help="Re-send guidelines/prompt every N batches (0 = first batch only).")
@click.option("--semantic-linebreak/--no-semantic-linebreak", default=None, help="Include [BR] semantic line-break rules (defaults to config.json).")
@click.option("--multimodal/--no-multimodal", default=False, show_default=True, help="Attach resized manga page image(s) to Gemini Web for visual context.")
@click.option("--multimodal-max-size", type=int, default=1280, show_default=True)
@click.option("--delete-old-chat/--no-delete-old-chat", default=True, show_default=True, help="Delete the previous GemLatch-created Gemini chat from sidebar when opening a new chat.")
@click.option("--glossary", "glossary_file", default=None, help="Optional glossary name (in dict/glossaries/) or file path; defaults to empty.")
@click.option("--extract-glossary/--no-extract-glossary", default=None, help="Auto-extract proper nouns/names during translation (defaults to config.json).")
@click.option("--save-glossary/--no-save-glossary", default=False, show_default=True, help="Persist extracted session glossary to dict/glossaries/ after translation (default: discard on finish).")
@click.option("--save-glossary-name", default=None, help="Target glossary filename when --save-glossary is enabled (defaults to manga folder name).")
@click.option("--timeout-sec", type=int, default=3600, show_default=True)
@click.option("--gemlatch-timeout-sec", type=int, default=600, show_default=True)
@click.option("--daemon-idle-timeout", type=int, default=600, show_default=True, help="Idle seconds before Agent GPU daemon auto-shuts down (0 = disable).")
@click.option("--context-size", type=int, default=None, help="Previous translated pages to include as context (defaults to config.json cli.context_size).")
@click.option("--overwrite/--no-overwrite", default=True, show_default=True)
@click.option(
    "--koharu-mcp-url",
    default=None,
    help="Koharu MCP Streamable HTTP endpoint URL (defaults to agent_cli.koharu_mcp_url or http://127.0.0.1:7878/mcp).",
)
@click.option(
    "--koharu-mode",
    type=click.Choice(["bridge", "external"]),
    default="bridge",
    show_default=True,
    help="Koharu translation integration mode: bridge (local OpenAI-compatible bridge) or external (per-stage MCP).",
)
@click.option(
    "--koharu-bridge-port",
    type=int,
    default=18787,
    show_default=True,
    help="Local 127.0.0.1 port for Koharu OpenAI-compatible translation bridge.",
)
@click.option(
    "--koharu-bin",
    default=None,
    help="Path to koharu.exe binary (defaults to agent_cli.koharu_bin, KOHARU_BIN, or auto-detection).",
)
@click.option(
    "--koharu-auto-launch/--no-koharu-auto-launch",
    default=True,
    show_default=True,
    help="Automatically launch/restart Koharu with input images and temporarily overlay ~/.koharu/config.toml.",
)
@add_engine_param_options
@_PASS_STATE
@_handle_errors
def pipeline_run(
    state: _CliState,
    inputs: tuple[str, ...],
    engine: str,
    via: str,
    self_translate: bool,
    api_provider: Optional[str],
    api_model: Optional[str],
    api_base: Optional[str],
    target_lang: str,
    prompt_file: Optional[str],
    translate_cmd: Optional[str],
    batch_regions: int,
    preset: str,
    output_dir: Optional[str],
    inpaint: bool,
    render_enabled: bool,
    concurrent: bool,
    pages_spec: Optional[str],
    port: int,
    cdp_port: int,
    cdp_site: str,
    cdp_url: Optional[str],
    mention: str,
    web_model: Optional[str],
    ui_mode: Optional[str],
    gemlatch_bin: Optional[str],
    max_retries: int,
    batch_pages: int,
    skip_on_refusal: bool,
    prompt_refresh_every: int,
    semantic_linebreak: Optional[bool],
    multimodal: bool,
    multimodal_max_size: int,
    delete_old_chat: bool,
    glossary_file: Optional[str],
    extract_glossary: Optional[bool],
    save_glossary: bool,
    save_glossary_name: Optional[str],
    timeout_sec: int,
    gemlatch_timeout_sec: int,
    daemon_idle_timeout: int,
    context_size: Optional[int],
    overwrite: bool,
    koharu_mcp_url: Optional[str],
    export_mtu: bool,
    koharu_mode: str,
    koharu_bridge_port: int,
    koharu_bin: Optional[str],
    koharu_auto_launch: bool,
    **engine_kwargs: Any,
) -> None:
    """Execute the full automated manga translation workflow."""
    engine_overrides = extract_engine_overrides(engine_kwargs)
    ctx = click.get_current_context()
    cli_cfg = load_cli_config()
    engine_cfg = load_engine_config()

    def _from_cli(param_name: str) -> bool:
        return ctx.get_parameter_source(param_name) == ParameterSource.COMMANDLINE

    def _pick(param_name: str, current_val: Any, cfg_key: Optional[str] = None) -> Any:
        if _from_cli(param_name):
            return current_val
        key = cfg_key or param_name
        if key in cli_cfg and cli_cfg[key] is not None:
            return cli_cfg[key]
        return current_val

    def _pick_engine(param_name: str, section: str, key: str, current_val: Any) -> Any:
        if _from_cli(param_name):
            return current_val
        sec_data = engine_cfg.get(section)
        if isinstance(sec_data, dict) and key in sec_data and sec_data[key] is not None:
            return sec_data[key]
        return current_val

    via_from_cli = _from_cli("via")
    self_from_cli = _from_cli("self_translate")
    raw_via = via if via_from_cli else str(cli_cfg.get("via", via))
    raw_self = self_translate if self_from_cli else (str(raw_via).strip().lower() == "agent")

    explicit_gl_opts = [
        name for name in GEMLATCH_ONLY_OPTIONS if _from_cli(name)
    ]
    try:
        effective_via, _effective_self = validate_cli_mode_exclusivity(
            allowed_modes=pipeline_modes(),
            via=raw_via,
            self_translate=raw_self,
            via_from_cli=via_from_cli,
            self_translate_from_cli=self_from_cli,
            explicit_gemlatch_opts=explicit_gl_opts,
        )
    except ValueError as exc:
        raise click.UsageError(str(exc), ctx=ctx) from exc

    engine = str(_pick("engine", engine))
    target_lang = str(_pick_engine("target_lang", "translator", "target_lang", target_lang))
    prompt_file = _pick("prompt_file", prompt_file)
    batch_regions = int(_pick("batch_regions", batch_regions))
    preset = str(_pick("preset", preset))
    inpaint = bool(_pick("inpaint", inpaint))
    render_enabled = bool(_pick("render_enabled", render_enabled, "render"))
    concurrent = bool(_pick("concurrent", concurrent))
    port = int(_pick("port", port))
    cdp_port = int(_pick("cdp_port", cdp_port))
    cdp_site = str(_pick("cdp_site", cdp_site))
    cdp_url = _pick("cdp_url", cdp_url)
    mention = str(_pick("mention", mention))
    web_model = _pick("web_model", web_model)
    ui_mode = _pick("ui_mode", ui_mode)
    gemlatch_bin = _pick("gemlatch_bin", gemlatch_bin)
    max_retries = int(_pick("max_retries", max_retries))
    batch_pages = int(_pick("batch_pages", batch_pages))
    skip_on_refusal = bool(_pick("skip_on_refusal", skip_on_refusal))
    prompt_refresh_every = int(_pick("prompt_refresh_every", prompt_refresh_every))
    semantic_linebreak = _pick_engine("semantic_linebreak", "render", "semantic_linebreak", semantic_linebreak)
    multimodal = bool(_pick("multimodal", multimodal))
    multimodal_max_size = int(_pick("multimodal_max_size", multimodal_max_size))
    delete_old_chat = bool(_pick("delete_old_chat", delete_old_chat))
    glossary_file = _pick("glossary_file", glossary_file, "glossary")
    extract_glossary = _pick_engine("extract_glossary", "translator", "extract_glossary", extract_glossary)
    save_glossary = bool(_pick("save_glossary", save_glossary))
    save_glossary_name = _pick("save_glossary_name", save_glossary_name)
    timeout_sec = int(_pick("timeout_sec", timeout_sec))
    gemlatch_timeout_sec = int(_pick("gemlatch_timeout_sec", gemlatch_timeout_sec))
    daemon_idle_timeout = int(_pick("daemon_idle_timeout", daemon_idle_timeout))
    context_size = _pick_engine("context_size", "cli", "context_size", context_size)
    api_provider = _pick("api_provider", api_provider)
    api_model = _pick("api_model", api_model)
    api_base = _pick("api_base", api_base)
    overwrite = bool(_pick_engine("overwrite", "cli", "overwrite", overwrite))
    koharu_mcp_url = _pick("koharu_mcp_url", koharu_mcp_url)
    koharu_mode = str(_pick("koharu_mode", koharu_mode))
    koharu_bridge_port = int(_pick("koharu_bridge_port", koharu_bridge_port))
    koharu_bin = _pick("koharu_bin", koharu_bin)
    koharu_auto_launch = bool(_pick("koharu_auto_launch", koharu_auto_launch))

    proj = _require_or_auto_project(state, inputs)
    if effective_via == "cdp":
        _ignored_cdp_opts = [
            f"--{name.replace('_', '-')}"
            for name in ("mention", "web_model", "gemlatch_bin", "port")
            if _from_cli(name)
        ]
        if _ignored_cdp_opts:
            click.echo(
                f"Note: {', '.join(_ignored_cdp_opts)} ignored in --via cdp mode.",
                err=True,
            )

    if engine.strip().lower() == "koharu":
        if (effective_via == "cdp" and _from_cli("batch_pages")
                and not _from_cli("koharu_mode") and not multimodal):
            koharu_mode = "external"
            click.echo("Koharu CDP: using external text batches (--batch-pages).", err=True)
        _ignored_koharu_opts = [
            flag
            for param_name, flag in (
                ("batch_pages", "--batch-pages"),
                ("concurrent", "--concurrent"),
                ("glossary_file", "--glossary"),
                ("save_glossary", "--save-glossary"),
                ("max_retries", "--max-retries"),
            )
            if _from_cli(param_name)
            and not (effective_via == "cdp" and koharu_mode == "external" and param_name in {"batch_pages", "max_retries"})
        ]
        if _ignored_koharu_opts:
            click.echo(
                f"Note: {', '.join(_ignored_koharu_opts)} ignored with --engine koharu.",
                err=True,
            )

    state.session.snapshot(f"pipeline_run:{effective_via}")
    res = run_pipeline(
        proj,
        via=effective_via,
        engine=engine,
        target_lang=target_lang,
        prompt_file=prompt_file,
        translate_cmd=translate_cmd,
        batch_regions=batch_regions,
        preset=preset,
        output_dir=output_dir,
        inpaint=inpaint,
        no_render=not render_enabled,
        pages_spec=pages_spec,
        cdp_port=cdp_port,
        cdp_site=cdp_site,
        cdp_url=cdp_url,
        port=port,
        mention=mention,
        web_model=web_model,
        ui_mode=ui_mode,
        gemlatch_bin=gemlatch_bin,
        max_retries=max_retries,
        prompt_refresh_every=prompt_refresh_every,
        skip_on_refusal=skip_on_refusal,
        semantic_linebreak=semantic_linebreak,
        multimodal=multimodal,
        multimodal_max_size=multimodal_max_size,
        delete_old_chat=delete_old_chat,
        batch_pages=batch_pages,
        glossary_file=glossary_file,
        extract_glossary=extract_glossary,
        save_glossary=save_glossary,
        save_glossary_name=save_glossary_name,
        concurrent=concurrent,
        timeout_sec=timeout_sec,
        gemlatch_timeout_sec=gemlatch_timeout_sec,
        daemon_idle_timeout=daemon_idle_timeout,
        context_size=int(context_size) if context_size is not None else None,
        api_provider=api_provider,
        api_model=api_model,
        api_base=api_base,
        overwrite=overwrite,
        config_overrides=engine_overrides or None,
        koharu_mcp_url=koharu_mcp_url,
        export_mtu=export_mtu,
        koharu_mode=koharu_mode,
        koharu_bridge_port=koharu_bridge_port,
        koharu_bin=koharu_bin,
        koharu_auto_launch=koharu_auto_launch,
    )
    stages_keys = list((res.get("stages") or {}).keys())
    extra = f"status={res['status']}" if "status" in res else f"stages={stages_keys}"
    _emit(state, res, f"Pipeline ({effective_via}) ok={res['ok']} {extra}")
