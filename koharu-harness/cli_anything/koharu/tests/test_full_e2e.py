"""End-to-end subprocess tests for cli-anything-koharu."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_HARNESS_ROOT = str(Path(__file__).resolve().parents[3])
if _HARNESS_ROOT not in sys.path:
    sys.path.insert(0, _HARNESS_ROOT)

from cli_anything.koharu.core.mcp_client import DEFAULT_MCP_URL, KoharuMcpClient, KoharuMcpError
from cli_anything.koharu.tests.test_core import FakeKoharuMcpServer


def _resolve_cli(name: str = "cli-anything-koharu") -> list[str]:
    """Resolve installed CLI executable, falling back to module invocation unless forced."""
    force = os.environ.get("CLI_ANYTHING_FORCE_INSTALLED", "").strip() == "1"
    which_path = shutil.which(name)
    if which_path:
        return [which_path]
    if force:
        raise AssertionError(
            f"CLI_ANYTHING_FORCE_INSTALLED=1 but '{name}' was not found on PATH."
        )
    return [sys.executable, "-m", "cli_anything.koharu"]


def _subprocess_env(cmd: list[str]) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    if len(cmd) >= 3 and cmd[1] == "-m":
        env["PYTHONPATH"] = os.pathsep.join(
            [_HARNESS_ROOT, env["PYTHONPATH"]] if env.get("PYTHONPATH") else [_HARNESS_ROOT]
        )
    return env


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    cmd = _resolve_cli("cli-anything-koharu")
    return subprocess.run(
        [*cmd, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_subprocess_env(cmd),
        timeout=30,
        check=False,
    )


def test_subprocess_full_workflow_against_fake_mcp_server(tmp_path: Path) -> None:
    """Exercise full CLI subprocess workflow against a local Streamable HTTP MCP server."""
    with FakeKoharuMcpServer(response_mode="sse") as srv:
        base = ["--json", "--mcp-url", srv.url]

        proc = _run_cli([*base, "doctor"])
        assert proc.returncode == 0, proc.stderr or proc.stdout
        assert json.loads(proc.stdout)["ok"] is True

        proc = _run_cli([*base, "project", "status"])
        assert proc.returncode == 0, proc.stderr or proc.stdout
        assert json.loads(proc.stdout)["page_ids"] == ["p1", "p2"]

        proc = _run_cli([*base, "pipeline", "run", "--stages", "detect,recognize,inpaint,translate"])
        assert proc.returncode == 0, proc.stderr or proc.stdout
        assert json.loads(proc.stdout)["result"]["status"] == "done"

        proc = _run_cli([*base, "page", "blocks", "p1"])
        assert proc.returncode == 0, proc.stderr or proc.stdout
        assert json.loads(proc.stdout)["count"] == 3

        preview = tmp_path / "e2e_preview.jpg"
        proc = _run_cli([*base, "page", "view", "p1", "--out", str(preview)])
        assert proc.returncode == 0, proc.stderr or proc.stdout
        assert preview.read_bytes().startswith(b"\xff\xd8\xff")

        export_dir = tmp_path / "e2e_out"
        proc = _run_cli([*base, "export", str(export_dir), "--format", "png"])
        assert proc.returncode == 0, proc.stderr or proc.stdout
        assert json.loads(proc.stdout)["ok"] is True


@pytest.mark.skipif(
    os.environ.get("KOHARU_LIVE_TEST", "").strip() != "1",
    reason="Set KOHARU_LIVE_TEST=1 with a running Koharu 0.127.x server to run live backend E2E.",
)
def test_live_koharu_backend_doctor_and_project_status() -> None:
    """Smoke test against a real Koharu 0.127.x MCP server when explicitly enabled."""
    mcp_url = os.environ.get("KOHARU_MCP_URL", DEFAULT_MCP_URL)
    try:
        health = KoharuMcpClient(mcp_url=mcp_url, timeout_sec=10.0).health_check()
    except KoharuMcpError as exc:
        pytest.skip(f"Live Koharu server unavailable at {mcp_url}: {exc}")
    assert health["ok"] is True

    proc = _run_cli(["--json", "--mcp-url", mcp_url, "project", "status"])
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert json.loads(proc.stdout)["ok"] is True
