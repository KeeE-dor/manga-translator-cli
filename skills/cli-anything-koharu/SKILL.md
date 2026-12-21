---
name: "cli-anything-koharu"
description: "CLI-Anything harness for Koharu 0.127.x driving its local MCP Streamable HTTP endpoint (http://127.0.0.1:7878/mcp). Supports project status/import, page/layer inspection, recursive reading-order text block extraction, async pipeline run/wait/stop/unload, atomic edit operations, JPEG page preview rendering, and multi-format export (png, jpeg, webp, avif, jxl, psd, cbz, pdf)."
---

# cli-anything-koharu

Standalone CLI-Anything harness for driving a live **Koharu 0.127.x** instance over its local MCP Streamable HTTP server (`http://127.0.0.1:7878/mcp`).

## Safety & Transport Rules

- Loopback endpoints (`127.0.0.1`, `localhost`, `::1`) are enforced by default. Set `KOHARU_ALLOW_REMOTE_MCP=1` only if you intentionally connect to a remote Koharu instance.
- Uses pure Python stdlib `urllib.request` with `ProxyHandler({})` (bypasses system proxies) and never sends an `Origin` header.
- All file/folder arguments for `project import` and `export` are normalized to absolute paths.
- Always pass `--json` for structured machine-readable single-line JSON output.

## Common Workflows

### 1. Health Check
```bash
cli-anything-koharu --json doctor
```

### 2. Import Pages & Inspect Project
```bash
cli-anything-koharu --json project import "C:\manga\ch01\001.png" "C:\manga\ch01\002.png"
cli-anything-koharu --json project status
```

### 3. Run Pipeline & Wait for Completion
```bash
# Run full pipeline across the entire project and wait until ended
cli-anything-koharu --json pipeline run --stages detect,recognize,inpaint,translate

# Run selected stages on specific pages without blocking
cli-anything-koharu --json pipeline run --stages detect,recognize --target-pages page_1,page_2 --no-wait

# Stop active runs or free GPU VRAM
cli-anything-koharu --json pipeline stop
cli-anything-koharu --json pipeline unload
```

### 4. Inspect Pages, Text Blocks & Layers
```bash
cli-anything-koharu --json page get <page_id>
cli-anything-koharu --json page blocks <page_id>
cli-anything-koharu --json layer get <layer_id>
```

### 5. Apply Atomic Edits
```bash
cli-anything-koharu --json edit apply --label "Update translation" --ops-json '[{"op":"set_text","layer":"b1","text":"你好"}]'
```

### 6. Render Preview & Export
```bash
# Save rendered (or --original) JPEG preview to disk
cli-anything-koharu --json page view <page_id> --out preview.jpg
cli-anything-koharu --json page view <page_id> --out raw.jpg --original

# Export to png, jpeg, webp, avif, jxl, psd (background/cleanup/outline layers), cbz, or pdf
cli-anything-koharu --json export "C:\manga\ch01_out" --format png
cli-anything-koharu --json export "C:\manga\ch01_out" --format jpeg --quality 92
cli-anything-koharu --json export "C:\manga\ch01_out" --format psd
cli-anything-koharu --json export "C:\manga\ch01_out.cbz" --format cbz
cli-anything-koharu --json export "C:\manga\ch01_out.pdf" --format pdf
```

## Global Flags

- `--json`: Emit compact single-line JSON output to stdout.
- `--mcp-url <url>`: Override Koharu MCP endpoint (default: `KOHARU_MCP_URL` or `http://127.0.0.1:7878/mcp`).
- `--dry-run`: Validate inputs and print planned MCP tool payload without executing remote calls.
