---
name: "manga-translator-cli"
description: "Standalone agent-native manga translation CLI (decoupled from desktop UI and web server, 100% MTU-editable output) supporting GPU detection/OCR extraction, full engine CLI parameters (--detector/--ocr/--inpainter/--layout-mode/--set), ultra-low-token Compact TSV manifests, 3-way concurrent Agent self-translation, GemLatch Gemini Web outsourcing, direct API translation, decoupled glossaries, local QA, and mask-reuse inpainting/rendering."
---

# manga-translator-cli

Standalone agent-native manga translation CLI. It bundles the full vision/OCR/inpainting/offscreen-rendering engine independently of any desktop GUI or web server, exposes every engine parameter directly on the CLI, and outputs 100% MTU-compatible `manga_translator_work/` files so any translated chapter can be opened and edited directly in official `manga-translator-ui`.

## Runtime selection and recovery

Check the installed profile before running image stages. Full supports both engines. Lite provides project and text tools only. For Koharu use `--engine koharu` with its companion harness and server. On Windows inspect components with `.\install.ps1 -EngineProfile Koharu -ShowPlan` before installation.

For concurrent jobs inspect top-level `ok`, `failed_pages`, `skipped_pages` and `qa_report`. Read CDP metrics from `stages.translate_cdp`. Resume the existing project with its original engine and page selection. Check `translate agent-status` before starting a new agent session.

## Agent Self-Translation Mode (Default, 3-Way Concurrent, Zero API Cost)

```bash
# 1. Start concurrent 3-way session (launches detached local GPU daemon, extracts batch 1 immediately while prefetching remaining pages)
manga-translator-cli --json pipeline run "<dir>" --engine mtu --via agent --batch-pages 5 --inpaint --preset chinese_png
# (Equivalent to --self-translate; mutually exclusive with --via gemlatch and GemLatch-only flags)

# 2. Translate source_tsv_file, then submit -> applies translations, enqueues background render, returns next prefetched batch
manga-translator-cli --json --project "<dir>/manga_translator_work/cli_project.json" translate agent-submit "<translated_batch.tsv>"

# Inspect live daemon status, resume, or abort
manga-translator-cli --json --project "<dir>/manga_translator_work/cli_project.json" translate agent-status
manga-translator-cli --json --project "<dir>/manga_translator_work/cli_project.json" translate agent-next
manga-translator-cli --json --project "<dir>/manga_translator_work/cli_project.json" translate agent-abort
```

## GemLatch Outsourcing Mode (Free Gemini Web, < 150 Agent Tokens)

```bash
# Check gateway readiness
manga-translator-cli --json translate check-gemlatch --port 3006

# Full 3-way concurrent pipeline: Extract <-> GemLatch Gemini Web <-> Inpaint & Render into <dir>/Chinese/
manga-translator-cli --json pipeline run "<dir>" --via gemlatch --inpaint --preset chinese_png

# With optional multimodal page image context (OFF by default)
manga-translator-cli --json pipeline run "<dir>" --via gemlatch --inpaint --preset chinese_png --multimodal

# Stop after inpainting (for manual editing in MTU)
manga-translator-cli --json pipeline run "<dir>" --via gemlatch --inpaint --no-render
```

## Direct Browser CDP Mode (`--via cdp`, No Gateway Needed)

```bash
# Check local Chromium/Edge CDP readiness and detected web AI tabs
manga-translator-cli --json translate check-cdp --cdp-port 9333 --cdp-site auto

# Full pipeline via direct CDP (supported --cdp-site: auto|gemini|chatgpt|claude|aistudio|deepseek|qwen)
manga-translator-cli --json pipeline run "<dir>" --via cdp --cdp-site gemini --inpaint --preset chinese_png

# Optional: override endpoint URL (non-loopback endpoints are forbidden unless MANGA_TRANSLATOR_ALLOW_REMOTE_CDP=1)
manga-translator-cli --json pipeline run "<dir>" --via cdp --cdp-url http://127.0.0.1:9333 --cdp-site auto --inpaint --preset chinese_png
```

Custom site selector overrides can be placed in `config/cdp_selectors.json` (see `config/cdp_selectors.example.json`). Use `MANGA_TRANSLATOR_CDP_COOLDOWN` to control inter-request differential cooldown seconds (default `3-8`; set `0` to disable, or a custom range such as `"5-10"`). For Gemini Web, `MANGA_TRANSLATOR_CDP_MODEL` (default `helium`) and `MANGA_TRANSLATOR_CDP_THINKING_LEVEL` (default `low`) control automatic model/thinking-level switching (set `none`/`off`/`keep` to disable), and `MANGA_TRANSLATOR_CDP_THINKING_TIMEOUT` (default `60` seconds; `0` to disable) controls thinking-stall detection and fresh-chat retry.

## Direct API Mode (`--via api`)

```bash
manga-translator-cli --json translate check-api
manga-translator-cli --json pipeline run "<dir>" --via api --inpaint --preset chinese_png
# Optional overrides: --api-provider openai|gemini|sakura --api-model <model> --api-base <url>
```

## Koharu 0.127.x Engine (`--engine koharu`)

Uses `cli-anything-koharu` over Koharu's local Streamable HTTP MCP endpoint (default `http://127.0.0.1:7878/mcp`; installed automatically by `install.ps1` or manually via `pip install -e ./koharu-harness`):

- **`bridge` mode (default)**: Reuses Koharu's native translation prompts and Placement layout engine by starting a loopback-only OpenAI-compatible bridge on `http://127.0.0.1:18787/v1` (model ID `manga-translator-bridge`) that forwards requests to `--via cdp|gemlatch|api|cmd`.
- **`agent` mode (`--via agent`)**: Preserves Koharu's native Placement layout engine while letting the current AI Agent translate each page via a background loopback bridge daemon; reuses the exact `translate agent-submit` / `agent-next` / `agent-status` / `agent-abort` protocol (accepts Compact TSV or JSON replies) and restores `~/.koharu/config.toml` automatically on completion or abort.
- **`builtin` mode (`--via builtin`)**: Runs Koharu's native `detect -> recognize -> [inpaint] -> translate` pipeline directly using Koharu's own configured LLM without starting a local bridge or modifying `~/.koharu/config.toml`.
- **`external` mode (`--koharu-mode external`)**: Orchestrates Koharu stage-by-stage externally via MCP using single-batch Compact TSV (`extract -> translate -> edit -> inpaint -> export`).

```bash
# Bridge mode (recommended: preserves Koharu native prompts and Placement)
manga-translator-cli --json pipeline run "<dir>" --engine koharu --koharu-mode bridge --koharu-bridge-port 18787 --via cdp --cdp-site gemini --inpaint --preset chinese_png

# Agent self-translation mode (preserves Koharu Placement; reuse translate agent-submit/next/status/abort)
manga-translator-cli --json pipeline run "<dir>" --engine koharu --via agent --inpaint --preset chinese_png

# Builtin mode (uses Koharu's own configured LLM directly)
manga-translator-cli --json pipeline run "<dir>" --engine koharu --via builtin --inpaint --preset chinese_png

# External stage-by-stage mode (single-batch Compact TSV)
manga-translator-cli --json pipeline run "<dir>" --engine koharu --koharu-mode external --koharu-mcp-url http://127.0.0.1:7878/mcp --via cdp --inpaint --preset chinese_png

# Standalone Koharu MCP CLI
cli-anything-koharu --json doctor
```

## White-Guide Image Roundtrip Engine (`--engine roundtrip`)

Zero-API-cost image-roundtrip backend (adapted from Folirina MIT algorithm): exports white-background guide images (copying only text-region context boxes and drawing red L-corners strictly outside open floating text), sends them to Gemini Web via `--via cdp` (or `--via manual`), aligns returned images with SIFT+RANSAC (or resize fallback), and composites translated patches directly onto the original HD artwork with 100% lossless preservation outside text boxes. Only `--via cdp` and `--via manual` are supported.

```bash
# Automated CDP mode (exports guides -> Gemini Web image roundtrip via CDP -> SIFT+RANSAC direct composite)
manga-translator-cli --json pipeline run "<dir>" --engine roundtrip --via cdp --cdp-site gemini --preset chinese_png

# Manual mode (exports guides + prompt.txt, then apply returned images later)
manga-translator-cli --json pipeline run "<dir>" --engine roundtrip --via manual
manga-translator-cli --json roundtrip export "<dir>" --detector auto
manga-translator-cli --json roundtrip apply "<dir>" --returned-dir "<dir>/manga_translator_work/roundtrip/02_returned" --preset chinese_png
```

## Full Engine Parameters on CLI (No Desktop UI Needed)

Every vision, OCR, inpainting, rendering, upscaling, colorization, and post-processing parameter from `manga_translator.config.Config` can be inspected, persisted, or overridden per command:

```bash
# Inspect all available engine parameters (or filter by section: detector|ocr|inpainter|render|translator|upscale|colorizer|cli|root)
manga-translator-cli --json config list-params --section detector
manga-translator-cli --json config list-params --section render

# Persist engine defaults to config/config.json
manga-translator-cli --json config engine-set detector.detector koharu_layout_highres
manga-translator-cli --json config engine-set ocr.ocr hayai_ocr
manga-translator-cli --json config engine-set inpainter.inpainter lama_large
manga-translator-cli --json config engine-show
manga-translator-cli --json config engine-reset

# Per-run first-class CLI flags + universal --set KEY=VALUE overrides (works on pipeline run, extract run, render inpaint, render run)
manga-translator-cli --json pipeline run "<dir>" --via agent \
  --detector default --detection-size 2048 \
  --ocr hayai_ocr --inpainter lama_large --inpainting-precision bf16 \
  --layout-mode smart_scaling --font-size-offset 2 --stroke-width 0.07 \
  --mask-dilation-offset 20 --set detector.yolo_obb_conf=0.35
```

Global CLI preferences live in `config/config.json` under `agent_cli` (falling back to `config/config-example.json`):
- `manga-translator-cli --json config cli-show`
- `manga-translator-cli --json config cli-set via agent` (or `gemlatch` / `cdp` / `api`)
- `manga-translator-cli --json config cli-set engine mtu` (default engine backend for `pipeline run --engine`)

## Post-Translation QA & Environment Self-Check

```bash
# Zero-cost local QA (checks empty translations and residual Japanese kana)
manga-translator-cli --json --project "<dir>/manga_translator_work/cli_project.json" text qa --target-lang CHS

# Full environment diagnostics
manga-translator-cli --json doctor --no-gemlatch
```

## `--json` Output & GemLatch Exit Codes

Always pass `--json` for machine-readable single-line JSON output. On failure, the CLI emits `{"ok":false,"error":"...","message":"...","exit_code":...}`:

- `10` (`gateway_unreachable`): Local GemLatch gateway is not running or delegate is disabled. **Stop immediately — never silently fall back.**
- `4` (`needs_human` / `cdp_captcha_required`): Login, CAPTCHA, or manual browser verification required.
- `5` (`cdp_timeout` / `cdp_no_response` / `cdp_incomplete`): Browser CDP request timed out, returned no response, or produced an incomplete response.
- `12` (`cdp_unavailable` / `cdp_unreachable` / `cdp_connection_error` / `cdp_remote_forbidden` / `cdp_input_not_ready` / `cdp_login_required` / `cdp_tab_open_failed` / `cdp_focus_failed` / `cdp_protocol_error` / `cdp_missing_dependency` / `cdp_missing_ws_url`): Browser CDP endpoint (default port `9333`), tab, login state, dependency, or protocol error.
- `15` (`rate_limited` / `cdp_rate_limited`): Upstream web model rate limit triggered.
- `13` (`gate_mismatch` / `invalid_cdp_site`): GemLatch gate check mismatch or unsupported `--cdp-site` value.

## Command Groups Cheat Sheet

| Group | Key Commands | Purpose |
| --- | --- | --- |
| `project` | `new`, `open`, `save`, `info`, `status`, `profiles` | Manage project files (natural sort, auto-skips `Chinese/` & `manga_translator_work/`) |
| `config` | `show`, `set`, `unset`, `cli-show`, `cli-set`, `cli-reset`, `list-params`, `engine-show`, `engine-set`, `engine-reset` | Manage project overrides, global CLI prefs (`config.json` `agent_cli`), and full engine params (`config.json`) |
| `extract` | `run [INPUTS...] [ENGINE FLAGS] [--set KEY=VALUE]` | Run detection, OCR, and mask extraction |
| `text` | `export`, `apply`, `qa` | Panel-aware Compact TSV export/apply and zero-cost local QA |
| `glossary` | `list`, `show <name>`, `delete <name>` | Manage standalone glossary YAML files under `dict/glossaries/` |
| `translate` | `check-gemlatch`, `check-cdp`, `check-api`, `gemlatch`, `api`, `agent-submit`, `agent-status`, `agent-next`, `agent-abort` | GemLatch, direct CDP, API, or Agent self-translation |
| `region` | `list`, `set`, `delete` | Inspect/edit individual text regions (undoable via `session undo`) |
| `style` | `list-presets`, `apply-preset` | Apply saved text style presets |
| `render` | `presets`, `inpaint`, `run` | Mask-reuse inpainting and offscreen Qt rendering |
| `pipeline` | `run [INPUTS...] [--engine mtu\|koharu] [--koharu-mode bridge\|external] --via agent\|gemlatch\|cdp\|api\|cmd\|builtin [ENGINE FLAGS]` | Single-command 3-way concurrent or Koharu bridge/external end-to-end automation |
| `doctor` | `doctor [--no-api] [--no-gemlatch]` | Check Python/CUDA, packages, configs, models, API, and GemLatch health |

## Safety Rules

- Never create `agent-harness/cli_anything/__init__.py` (PEP 420 namespace package).
- Do not split a chapter into temporary subdirectories to call `pipeline run` in chunks; always pass the entire chapter directory in a single `pipeline run` call so internal batching (`--batch-pages`), the session glossary, and the Gemini Web chat are reused across the whole chapter and cleaned up only once at the end.
- Do not run `pipeline run --help` just to look up engine parameters (it outputs 200+ lines); use `manga-translator-cli --json config list-params --section <detector|ocr|inpainter|render|translator|upscale|colorizer|cli|root>` instead to save context tokens.
- Do not pass `--keep-original-txt` before rendering unless debugging.
- Pass `--dry-run` when validating `config set`, `config engine-set`, or `text apply` without touching disk.
