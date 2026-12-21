"""Polymorphic Agent session router dispatching MTU vs. bridge-capable engines."""

from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.engines.registry import get_engine
from cli_anything.manga_translator.translators.agent import translator as mtu_agent_translator


def _is_pid_alive(pid: int) -> bool:
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_int <= 0:
        return False
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel32.OpenProcess(0x1000, False, pid_int)
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong(0)
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return int(exit_code.value) == 259  # STILL_ACTIVE
                return False
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid_int, 0)
        return True
    except OSError:
        return False


def _koharu_session_alive(session_path: Path) -> bool:
    try:
        data = json.loads(session_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return False
        pid = data.get("pid")
        if pid is None:
            return True
        return _is_pid_alive(int(pid))
    except Exception:
        return False


def _project_work_dir(project: dict[str, Any]) -> Path:
    pages = project.get("pages") or []
    if pages and pages[0].get("image_path"):
        return Path(pages[0]["image_path"]).expanduser().resolve().parent / "manga_translator_work"
    proj_path = project.get("project_path")
    if proj_path:
        return Path(proj_path).expanduser().resolve().parent
    return Path.cwd() / "manga_translator_work"


def _resolve_session_engine(project: dict[str, Any]) -> str:
    work_dir = _project_work_dir(project)
    koharu_session_path = work_dir / "koharu_agent_session.json"
    mtu_session_path = work_dir / "agent_session.json"
    has_koharu = koharu_session_path.is_file()
    has_mtu = mtu_session_path.is_file()

    if has_koharu and not has_mtu:
        return "koharu"
    if has_koharu and has_mtu:
        if not _koharu_session_alive(koharu_session_path):
            pass  # Fall through to active MTU / legacy session
        else:
            try:
                if koharu_session_path.stat().st_mtime >= mtu_session_path.stat().st_mtime:
                    return "koharu"
            except OSError:
                return "koharu"

    if not has_mtu:
        return "mtu"
    try:
        data = json.loads(mtu_session_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            eng = str(data.get("engine") or "mtu").strip().lower()
            return eng or "mtu"
    except Exception:
        pass
    return "mtu"


def get_current_agent_batch(project: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """Return the active batch descriptor for the project's Agent session."""
    engine_name = _resolve_session_engine(project)
    if engine_name == "mtu":
        return mtu_agent_translator.get_current_agent_batch(project, **kwargs)
    engine_backend = get_engine(engine_name)
    return engine_backend.get_agent_bridge_batch(project)


def submit_agent_batch(
    project: dict[str, Any],
    raw_text: str,
    *,
    skip_missing: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Submit Agent-translated output for the active batch and advance."""
    engine_name = _resolve_session_engine(project)
    if engine_name == "mtu":
        return mtu_agent_translator.submit_agent_batch(
            project,
            raw_text,
            skip_missing=skip_missing,
            **kwargs,
        )
    engine_backend = get_engine(engine_name)
    return engine_backend.submit_agent_bridge_batch(
        project,
        raw_text,
        skip_missing=skip_missing,
    )


def get_agent_status(project: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """Return live progress and daemon status for the active Agent session."""
    engine_name = _resolve_session_engine(project)
    if engine_name == "mtu":
        return mtu_agent_translator.get_agent_status(project, **kwargs)
    engine_backend = get_engine(engine_name)
    return engine_backend.get_agent_bridge_status(project)


def abort_agent_session(
    project: dict[str, Any],
    *,
    save_glossary_override: Optional[bool] = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Abort the active Agent session and clean up temporary state."""
    engine_name = _resolve_session_engine(project)
    if engine_name == "mtu":
        return mtu_agent_translator.abort_agent_session(
            project,
            save_glossary_override=save_glossary_override,
            **kwargs,
        )
    engine_backend = get_engine(engine_name)
    return engine_backend.abort_agent_bridge_session(
        project,
        save_glossary_override=save_glossary_override,
    )


__all__ = [
    "abort_agent_session",
    "get_agent_status",
    "get_current_agent_batch",
    "submit_agent_batch",
]
