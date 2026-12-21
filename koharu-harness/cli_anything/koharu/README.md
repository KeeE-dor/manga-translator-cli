# cli-anything-koharu

Standalone CLI-Anything harness for driving [Koharu](https://github.com/mayocream/koharu) 0.127.x through its local MCP Streamable HTTP endpoint (`http://127.0.0.1:7878/mcp`).

## Installation

```bash
pip install -e koharu-harness
```

## Quick Start

```bash
# Check MCP connectivity and list exposed Koharu tools
cli-anything-koharu --json doctor

# Inspect the active project or import absolute file paths
cli-anything-koharu --json project status
cli-anything-koharu --json project import /abs/path/to/page01.png

# Run pipeline stages and wait until completion
cli-anything-koharu --json pipeline run --stages detect,recognize,inpaint,translate

# Inspect extracted blocks, preview a page, and export
cli-anything-koharu --json page blocks <page_id>
cli-anything-koharu --json page view <page_id> --out preview.jpg
cli-anything-koharu --json export /abs/path/to/output --format png
```

Running `cli-anything-koharu` with no subcommand launches the interactive `ReplSkin` shell.
