# Test Plan for `cli-anything-koharu`

## 1. Unit & Protocol Tests (`tests/test_core.py`)

Uses an in-process loopback HTTP server simulating Koharu 0.127.2's Streamable HTTP `/mcp` endpoint in both `application/json` and `text/event-stream` (SSE) response modes, enforcing `#[serde(deny_unknown_fields)]` on every tool call.

| Area | Coverage |
|------|----------|
| **MCP Handshake & Transport** | `initialize` -> `notifications/initialized`, `Mcp-Session-Id` propagation, `Accept: application/json, text/event-stream`, absence of `Origin` header, `list_tools`, JSON and SSE response parsing, loopback guard (`remote_mcp_forbidden`) and `KOHARU_ALLOW_REMOTE_MCP=1` / `allow_remote=True` override. |
| **Project Operations** | `get_project`, `extract_page_ids`, `import_paths` absolute-path normalization and empty-path validation. |
| **Pipeline & Event Polling** | `run_stages` payload schema (`project`, `pages`, `blocks`), `wait_run` multi-round polling until `kind=="ended"` with `outcome.kind=="done"`, failure propagation (`outcome.kind=="failed"` raising `KoharuMcpError` with reason), `stop_runs`, `unload_models`. |
| **Page / Layer / Edit** | `get_page`, `get_layer`, `apply_ops`, recursive `extract_page_blocks` traversal over nested `panel -> balloon -> block` trees preserving reading order and standardized `{layer_id, text, translation, bounds}` records. |
| **Export Formats** | Exact Koharu 0.127.2 `build_export_format` and `export_pages` payloads for `png`, `jpeg`, `webp`, `avif`, `jxl`, `psd`, `cbz`, `pdf`, quality bounds validation, and absolute destination resolution. |
| **View & Image Decoding** | `save_page_preview` base64 JPEG decoding to disk, verifying JPEG magic bytes (`\xff\xd8\xff`), file byte count, and SOF dimension extraction. |
| **Click CLI (`--json`)** | `CliRunner` invocation of `doctor`, `project status`, `project import`, `page get`, `page blocks`, `page view`, `layer get`, `pipeline run` (wait & `--no-wait`), `pipeline stop`, `pipeline unload`, `edit apply`, `export`, and `--dry-run`. |

## 2. Subprocess & Live E2E Tests (`tests/test_full_e2e.py`)

- `_resolve_cli("cli-anything-koharu")` resolves installed console script or falls back to `python -m cli_anything.koharu`.
- Executes full subprocess roundtrips against the local fake MCP server (`doctor`, `project status`, `pipeline run`, `page blocks`, `page view` with JPEG magic verification, `export`).
- Conditional live backend smoke test (`KOHARU_LIVE_TEST=1`) skipped cleanly when no live Koharu server is running.

## 3. Running Tests

```bash
pytest koharu-harness/cli_anything/koharu/tests/test_core.py -q
pytest koharu-harness/cli_anything/koharu/tests/test_full_e2e.py -q
```
