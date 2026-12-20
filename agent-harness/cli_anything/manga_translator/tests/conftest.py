"""Pytest fixtures isolating CLI run logs away from the repository's real result/ directory."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_cli_log_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MANGA_TRANSLATOR_LOG_DIR", str(tmp_path / "_test_logs"))
