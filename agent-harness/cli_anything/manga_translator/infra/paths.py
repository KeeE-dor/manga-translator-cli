"""Lightweight repository path discovery and dictionary merge utilities."""

from __future__ import annotations

import copy
import os
import shutil
from pathlib import Path
from typing import Any, Optional


def deep_merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries without mutating either input."""
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dict(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _is_repo_root(candidate: Path) -> bool:
    """Return True when ``candidate`` looks like the manga-translator-cli root."""
    return (candidate / "manga_translator" / "manga_translator.py").is_file() or (
        (candidate / "agent-harness/cli_anything/manga_translator/__main__.py").is_file()
        and (candidate / "config/config-example.json").is_file()
    )


def _walk_up_for_repo_root(origin: Path) -> Optional[Path]:
    """Walk upward from ``origin`` searching for the repository root."""
    resolved = origin.resolve()
    if resolved.is_file():
        resolved = resolved.parent
    for parent in (resolved, *resolved.parents):
        if _is_repo_root(parent):
            return parent
    return None


def find_repo_root(start_dir: Optional[str] = None) -> Path:
    """Locate the manga-translator-cli repository root dynamically.

    Resolution order:
    1. ``MANGA_TRANSLATOR_HOME`` environment variable.
    2. Walk upward from ``start_dir`` (if provided) and from this module path.
    3. Walk upward from the current working directory.
    """
    env_home = os.environ.get("MANGA_TRANSLATOR_HOME", "").strip()
    if env_home:
        candidate = Path(env_home).expanduser().resolve()
        if _is_repo_root(candidate):
            return candidate
        raise RuntimeError(
            f"MANGA_TRANSLATOR_HOME={candidate} does not contain an engine or CLI bundle root"
        )

    search_origins: list[Path] = []
    if start_dir:
        search_origins.append(Path(start_dir).expanduser())
    search_origins.append(Path(__file__).resolve().parent)
    search_origins.append(Path.cwd())

    for origin in search_origins:
        found = _walk_up_for_repo_root(origin)
        if found is not None:
            return found

    raise RuntimeError(
        "Unable to locate manga-translator-cli repository root. "
        "Set MANGA_TRANSLATOR_HOME or run from inside the repository."
    )


def find_gemlatch_binary(explicit: Optional[str] = None) -> str:
    """Locate the ``gemlatch`` CLI executable without hardcoded machine paths."""
    names = ("gemlatch.exe", "gemlatch") if os.name == "nt" else ("gemlatch",)

    if explicit:
        explicit_path = Path(explicit).expanduser()
        if explicit_path.is_file():
            return str(explicit_path.resolve())
        found = shutil.which(explicit)
        if found:
            return found
        raise RuntimeError(f"GemLatch binary not found at explicit path: {explicit}")

    env_bin = os.environ.get("GEMLATCH_BIN", "").strip()
    if env_bin:
        env_path = Path(env_bin).expanduser()
        if env_path.is_file():
            return str(env_path.resolve())
        found = shutil.which(env_bin)
        if found:
            return found
        raise RuntimeError(f"GEMLATCH_BIN={env_bin} does not point to an executable file.")

    for name in ("gemlatch", *names):
        found = shutil.which(name)
        if found:
            return found

    search_dirs = (
        Path.home() / ".cargo" / "bin",
        Path.home() / ".local" / "bin",
        Path.home() / "bin",
    )
    for directory in search_dirs:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return str(candidate.resolve())

    raise RuntimeError(
        "Unable to locate the 'gemlatch' executable. "
        "Add it to PATH, pass --gemlatch-bin, or set GEMLATCH_BIN."
    )
