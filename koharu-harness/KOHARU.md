# Koharu 0.127.x Architecture & MCP Tool SOP

This document defines the architecture and Standard Operating Procedure (SOP) for `cli-anything-koharu`, the CLI-Anything harness that drives a live Koharu 0.127.x instance over its local MCP Streamable HTTP endpoint (`http://127.0.0.1:7878/mcp`).

## 1. Architecture Overview

- **Backend**: Koharu 0.127.x desktop/headless server exposing an MCP Streamable HTTP server at `http://127.0.0.1:7878/mcp`.
- **Transport**: Pure Python standard-library HTTP client (`urllib.request` with `ProxyHandler({})` to bypass system proxies and no `Origin` header).
  - Performs the MCP Streamable HTTP handshake: `initialize` -> `notifications/initialized`.
  - Propagates the `Mcp-Session-Id` header across all subsequent requests.
  - Sends `Accept: application/json, text/event-stream` and parses both standard JSON responses and Server-Sent Events (`data: {...}`) streams.
  - Enforces a loopback-only guard (`127.0.0.1`, `localhost`, `::1`) unless `KOHARU_ALLOW_REMOTE_MCP=1` or `allow_remote=True` is explicitly set.
- **Packaging**: PEP 420 namespace package (`cli_anything.koharu`) with **no** `cli_anything/__init__.py`, allowing side-by-side installation with other `cli_anything.*` harnesses.
- **Dependencies**: Minimal runtime dependencies (`click>=8.0.0`, `prompt-toolkit>=3.0.0`).

## 2. Exact Koharu 0.127.2 MCP Tool Schemas (`#[serde(deny_unknown_fields)]`)

Koharu deserializes tool arguments with `#[serde(deny_unknown_fields)]`. Every payload sent by this harness matches the exact field names below with zero extraneous keys:

| # | Tool | Exact Arguments Schema | Notes |
|---|------|------------------------|-------|
| 1 | `get_project` | `{}` | Returns project metadata and ordered pages. |
| 2 | `get_page` | `{"page": <PageId>}` | Returns page metadata and nested layer/panel/balloon/block tree. |
| 3 | `get_layer` | `{"layer": <LayerId>}` | Returns a single layer or text block object. |
| 4 | `edit` | `{"label": <str>, "ops": [<Op>, ...]}` | Applies an atomic labeled batch of edit operations. |
| 5 | `run` | `{"target": "project" \| {"pages": [<PageId>...]} \| {"blocks": [<LayerId>...]}, "stages": ["detect", "recognize", "inpaint", "translate"]}` | Starts an async pipeline run and returns a run ID. |
| 6 | `wait` | `{"run": <u64>}` | Long-polls run events (`queued`, `started`, `finished`, `failed`, `ended`). `ended` carries `outcome.kind` in `{"done", "failed", "stopped"}`. |
| 7 | `stop` | `{}` | Requests cancellation of active pipeline runs. |
| 8 | `unload` | `{}` | Unloads inference models from VRAM/RAM. |
| 9 | `view` | `{"page": <PageId>, "original": <bool>, "region": null \| {"x":..,"y":..,"width":..,"height":..}}` | Returns base64-encoded JPEG preview image content. |
| 10 | `import` | `{"paths": ["<absolute_path>", ...]}` | Imports image files or folders using absolute paths. |
| 11 | `export` | `{"destination": "<absolute_path>", "pages": null \| [<PageId>...], "format": <Format>}` | Exports rendered pages to disk. |

### Supported `export.format` Variants

- PNG images: `{"images": "png"}`
- JPEG images: `{"images": {"jpeg": {"quality": 95}}}`
- WebP images: `{"images": {"webp": {"quality": 95}}}`
- AVIF images: `{"images": {"avif": {"quality": 95}}}`
- JXL images: `{"images": {"jxl": {"quality": 95}}}`
- Photoshop PSD: `{"psd": {"background": "Background", "cleanup": "Cleanup", "translation": "Translation"}}`
- CBZ archive: `{"cbz": "png"}`
- PDF document: `"pdf"`

## 3. Standard Operating Procedure (SOP)

1. **Verify connectivity**:
   ```bash
   cli-anything-koharu --json doctor
   ```
2. **Import pages & inspect project**:
   ```bash
   cli-anything-koharu --json project import "C:\manga\ch01\001.png"
   cli-anything-koharu --json project status
   ```
3. **Run vision / translation pipeline**:
   ```bash
   cli-anything-koharu --json pipeline run --stages detect,recognize,inpaint,translate
   ```
4. **Inspect or edit extracted blocks**:
   ```bash
   cli-anything-koharu --json page blocks <page_id>
   cli-anything-koharu --json edit apply --label "Fix line" --ops-json '[{"op":"set_translation","layer":"b1","translation":"你好"}]'
   ```
5. **Render visual preview & export**:
   ```bash
   cli-anything-koharu --json page view <page_id> --out preview.jpg
   cli-anything-koharu --json export "C:\manga\ch01_out" --format png
   ```
6. **Release GPU memory when idle**:
   ```bash
   cli-anything-koharu --json pipeline unload
   ```
