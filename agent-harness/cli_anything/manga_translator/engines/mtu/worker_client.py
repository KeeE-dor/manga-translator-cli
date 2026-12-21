"""Subprocess worker client and environment discovery for the MTU engine."""

from __future__ import annotations

import importlib.util
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.infra.paths import (
    _is_repo_root,
    _walk_up_for_repo_root,
    deep_merge_dict,
    find_repo_root,
)

_VALID_STAGES = frozenset({"extract", "inpaint", "render", "translate_builtin"})
_WORKER_JSON_PREFIX = "__MT_WORKER_JSON__:"
WORKER_RUNTIME_PATH = Path(__file__).with_name("worker_runtime.py")
_RUNNER_SCRIPT = WORKER_RUNTIME_PATH.read_text(encoding="utf-8")


class PersistentBackendWorker:
    """Long-lived single-process GPU worker reusing one MangaTranslator instance."""

    def __init__(
        self,
        *,
        repo_root: Optional[Path] = None,
        backend_python: Optional[str] = None,
    ) -> None:
        self.repo_root = repo_root or find_repo_root()
        self.backend_python = backend_python or find_backend_python(self.repo_root)
        self._lock = threading.Lock()
        self._tmp_dir: Optional[Path] = None
        self._script_path = WORKER_RUNTIME_PATH
        env_log_dir = os.environ.get("MANGA_TRANSLATOR_LOG_DIR", "").strip()
        log_dir = Path(env_log_dir).expanduser() if env_log_dir else (self.repo_root / "result")
        self._log_file = log_dir / f"cli_worker_{time.strftime('%Y%m%d_%H%M%S')}.log"
        self._log_file.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_handle = open(self._log_file, "a", encoding="utf-8", buffering=1)
        self._proc: Optional[subprocess.Popen[str]] = None
        try:
            self._spawn_proc()
        except Exception:
            try:
                self._stderr_handle.close()
            except Exception:
                pass
            raise

    def _spawn_proc(self) -> None:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        python_path_entries = [str(self.repo_root)]
        if env.get("PYTHONPATH"):
            python_path_entries.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(python_path_entries)

        self._proc = subprocess.Popen(
            [
                self.backend_python,
                str(self._script_path),
                "--persistent",
                "--repo-root",
                str(self.repo_root),
            ],
            cwd=str(self.repo_root),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_handle,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )

    def __enter__(self) -> "PersistentBackendWorker":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def run_stage(
        self,
        stage: str,
        image_paths: list[str],
        *,
        config_overrides: Optional[dict[str, Any]] = None,
        output_dir: Optional[str] = None,
        save_to_chinese_dir: Optional[bool] = None,
        overwrite: bool = True,
        output_format: Optional[str] = None,
        timeout_sec: int = 3600,
    ) -> dict[str, Any]:
        if stage not in _VALID_STAGES:
            raise ValueError(f"Unsupported backend stage '{stage}'.")
        resolved_images = [str(Path(p).expanduser().resolve()) for p in image_paths]
        if not resolved_images:
            return {
                "ok": True,
                "stage": stage,
                "processed": 0,
                "succeeded": 0,
                "skipped": 0,
                "failed": 0,
                "log_file": str(self._log_file),
                "items": [],
            }
        req = {
            "stage": stage,
            "image_paths": resolved_images,
            "config_overrides": config_overrides or {},
            "output_dir": str(Path(output_dir).expanduser().resolve()) if output_dir else None,
            "save_to_chinese_dir": save_to_chinese_dir,
            "overwrite": bool(overwrite),
            "output_format": output_format,
        }
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._spawn_proc()
            if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
                raise RuntimeError("PersistentBackendWorker pipes are closed.")
            self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()

            result_queue: queue.Queue[Optional[str]] = queue.Queue(maxsize=1)
            active_proc = self._proc

            def _reader() -> None:
                try:
                    while True:
                        raw = active_proc.stdout.readline()
                        if not raw:
                            result_queue.put(None)
                            return
                        stripped = raw.strip()
                        if stripped.startswith(_WORKER_JSON_PREFIX):
                            result_queue.put(stripped[len(_WORKER_JSON_PREFIX) :])
                            return
                except Exception:
                    result_queue.put(None)

            reader_thread = threading.Thread(target=_reader, daemon=True)
            reader_thread.start()
            try:
                raw_json = result_queue.get(timeout=timeout_sec)
            except queue.Empty:
                # Terminate poisoned worker and close pipes so subsequent calls respawn cleanly.
                proc = self._proc
                self._proc = None
                if proc is not None:
                    try:
                        proc.kill()
                        proc.wait(timeout=3.0)
                    except Exception:
                        pass
                    for pipe in (getattr(proc, "stdin", None), getattr(proc, "stdout", None)):
                        if pipe is not None:
                            try:
                                pipe.close()
                            except Exception:
                                pass
                return {
                    "ok": False,
                    "stage": stage,
                    "processed": 0,
                    "succeeded": 0,
                    "skipped": 0,
                    "failed": len(resolved_images),
                    "log_file": str(self._log_file),
                    "error": f"Worker stage '{stage}' timed out after {timeout_sec}s",
                    "items": [],
                }
            if raw_json is None:
                return {
                    "ok": False,
                    "stage": stage,
                    "processed": 0,
                    "succeeded": 0,
                    "skipped": 0,
                    "failed": len(resolved_images),
                    "log_file": str(self._log_file),
                    "error": f"Worker exited unexpectedly during stage '{stage}'. See {self._log_file}",
                    "items": [],
                }
            data = json.loads(raw_json)
            if isinstance(data, dict):
                data.setdefault("log_file", str(self._log_file))
                return data
            return {
                "ok": False,
                "stage": stage,
                "processed": 0,
                "succeeded": 0,
                "skipped": 0,
                "failed": len(resolved_images),
                "log_file": str(self._log_file),
                "error": "Invalid worker response payload",
                "items": [],
            }

    def close(self) -> None:
        with self._lock:
            if getattr(self, "_proc", None) is not None and self._proc.poll() is None:
                try:
                    if self._proc.stdin is not None:
                        self._proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                        self._proc.stdin.flush()
                        self._proc.stdin.close()
                except Exception:
                    pass
                try:
                    self._proc.wait(timeout=10)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
            if getattr(self, "_stderr_handle", None) is not None:
                try:
                    self._stderr_handle.close()
                except Exception:
                    pass
            if getattr(self, "_tmp_dir", None) is not None:
                shutil.rmtree(self._tmp_dir, ignore_errors=True)


def _conda_env_python(env_dir: Path) -> Optional[Path]:
    """Return the Python executable inside a Conda environment directory if present."""
    for rel in (Path("python.exe"), Path("bin") / "python"):
        exe = env_dir / rel
        if exe.is_file():
            return exe
    return None


def _current_env_has_backend(repo_root: Optional[Path]) -> bool:
    """Return True if the active Python interpreter appears able to run MangaTranslator."""
    if importlib.util.find_spec("manga_translator") is not None:
        return True
    if repo_root is not None and _is_repo_root(repo_root):
        has_deps = all(
            importlib.util.find_spec(pkg) is not None for pkg in ("torch", "cv2", "pydantic")
        )
        return has_deps
    return False


def _probe_conda_manga_env() -> Optional[str]:
    """Probe Conda metadata and common home directories for an environment named ``manga-env``."""
    env_name = "manga-env"
    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    if conda_prefix:
        prefix_path = Path(conda_prefix)
        if prefix_path.name == env_name:
            py = _conda_env_python(prefix_path)
            if py is not None:
                return str(py)
        sibling = prefix_path.parent / env_name
        if sibling.is_dir():
            py = _conda_env_python(sibling)
            if py is not None:
                return str(py)
        nested = prefix_path / "envs" / env_name
        if nested.is_dir():
            py = _conda_env_python(nested)
            if py is not None:
                return str(py)

    conda_candidates: list[str] = []
    conda_exe = os.environ.get("CONDA_EXE", "").strip()
    if conda_exe:
        conda_candidates.append(conda_exe)
    which_conda = shutil.which("conda")
    if which_conda and which_conda not in conda_candidates:
        conda_candidates.append(which_conda)

    for exe_str in conda_candidates:
        exe_path = Path(exe_str).resolve()
        for ancestor in exe_path.parents[:3]:
            env_dir = ancestor / "envs" / env_name
            py = _conda_env_python(env_dir)
            if py is not None:
                return str(py)
        try:
            proc = subprocess.run(
                [exe_str, "info", "--base"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                base_dir = Path(proc.stdout.strip())
                py = _conda_env_python(base_dir / "envs" / env_name)
                if py is not None:
                    return str(py)
        except (OSError, subprocess.SubprocessError):
            continue

    home = Path.home()
    for folder in ("miniconda3", "anaconda3", "mambaforge", "miniforge3"):
        py = _conda_env_python(home / folder / "envs" / env_name)
        if py is not None:
            return str(py)

    return None


def find_backend_python(repo_root: Optional[Path] = None) -> str:
    """Locate the Python executable capable of running the MangaTranslator engine.

    Resolution order:
    1. ``MANGA_TRANSLATOR_PYTHON`` environment variable.
    2. ``repo_root/packaging/python/python.exe`` (or POSIX ``bin/python``).
    3. ``repo_root/.venv/Scripts/python.exe`` (or POSIX ``.venv/bin/python``).
    4. Current ``sys.executable`` if backend dependencies/package are importable.
    5. Conda environment ``manga-env`` discovered via ``CONDA_PREFIX`` / ``CONDA_EXE`` / ``conda``.
    """
    env_python = os.environ.get("MANGA_TRANSLATOR_PYTHON", "").strip()
    if env_python:
        candidate = Path(env_python).expanduser()
        if candidate.is_file():
            return str(candidate.resolve())
        resolved = shutil.which(env_python)
        if resolved:
            return resolved
        raise RuntimeError(f"MANGA_TRANSLATOR_PYTHON={env_python} does not exist.")

    root = repo_root
    if root is None:
        try:
            root = find_repo_root()
        except RuntimeError:
            root = None

    if root is not None:
        rel_candidates = (
            Path("packaging") / "python" / "python.exe",
            Path("packaging") / "python" / "bin" / "python",
            Path(".venv") / "Scripts" / "python.exe",
            Path(".venv") / "bin" / "python",
        )
        for rel in rel_candidates:
            candidate = root / rel
            if candidate.is_file():
                return str(candidate)

    if _current_env_has_backend(root):
        return sys.executable

    conda_py = _probe_conda_manga_env()
    if conda_py:
        return conda_py

    raise RuntimeError(
        "Unable to locate a backend Python environment with MangaTranslator dependencies. "
        "Set MANGA_TRANSLATOR_PYTHON to the path of your manga-env Python executable."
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


def run_backend_stage(
    stage: str,
    image_paths: list[str],
    *,
    config_overrides: Optional[dict[str, Any]] = None,
    output_dir: Optional[str] = None,
    save_to_chinese_dir: Optional[bool] = None,
    overwrite: bool = True,
    output_format: Optional[str] = None,
    timeout_sec: int = 3600,
    repo_root: Optional[Path] = None,
    backend_python: Optional[str] = None,
) -> dict[str, Any]:
    """Run one MangaTranslator stage in an isolated subprocess to guarantee VRAM release."""
    if stage not in _VALID_STAGES:
        raise ValueError(f"Unsupported backend stage '{stage}'. Expected one of {sorted(_VALID_STAGES)}.")

    resolved_images = [str(Path(p).expanduser().resolve()) for p in image_paths]
    if not resolved_images:
        return {
            "ok": True,
            "stage": stage,
            "processed": 0,
            "succeeded": 0,
            "skipped": 0,
            "failed": 0,
            "log_file": "",
            "items": [],
        }

    resolved_root = repo_root or find_repo_root()
    resolved_python = backend_python or find_backend_python(resolved_root)
    ts = time.strftime("%Y%m%d_%H%M%S")
    env_log_dir = os.environ.get("MANGA_TRANSLATOR_LOG_DIR", "").strip()
    log_dir = Path(env_log_dir).expanduser() if env_log_dir else (resolved_root / "result")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"cli_backend_{stage}_{ts}.log"

    with tempfile.TemporaryDirectory(prefix="mt_cli_stage_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        payload_path = tmp_dir / "payload.json"
        result_path = tmp_dir / "result.json"

        payload = {
            "repo_root": str(resolved_root),
            "stage": stage,
            "image_paths": resolved_images,
            "config_overrides": config_overrides or {},
            "output_dir": str(Path(output_dir).expanduser().resolve()) if output_dir else None,
            "save_to_chinese_dir": save_to_chinese_dir,
            "overwrite": bool(overwrite),
            "output_format": output_format,
            "log_file": str(log_file),
        }
        payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        python_path_entries = [str(resolved_root)]
        if env.get("PYTHONPATH"):
            python_path_entries.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(python_path_entries)

        try:
            proc = subprocess.run(
                [
                    resolved_python,
                    str(WORKER_RUNTIME_PATH),
                    "--stage",
                    "--payload",
                    str(payload_path),
                    "--result",
                    str(result_path),
                ],
                cwd=str(resolved_root),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "ok": False,
                "stage": stage,
                "processed": 0,
                "succeeded": 0,
                "skipped": 0,
                "failed": len(resolved_images),
                "log_file": str(log_file),
                "error": f"Backend stage '{stage}' timed out after {timeout_sec}s: {exc}",
                "items": [],
            }

        if result_path.is_file():
            with open(result_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, dict):
                data.setdefault("log_file", str(log_file))
                data.setdefault("exit_code", proc.returncode)
                return data

        return {
            "ok": False,
            "stage": stage,
            "processed": 0,
            "succeeded": 0,
            "skipped": 0,
            "failed": len(resolved_images),
            "log_file": str(log_file),
            "exit_code": proc.returncode,
            "error": (
                f"Backend subprocess exited with code {proc.returncode} without producing a result file. "
                f"Inspect log: {log_file}"
            ),
            "items": [],
        }


__all__ = [
    "PersistentBackendWorker",
    "WORKER_RUNTIME_PATH",
    "_RUNNER_SCRIPT",
    "_VALID_STAGES",
    "_WORKER_JSON_PREFIX",
    "_conda_env_python",
    "_current_env_has_backend",
    "_is_repo_root",
    "_probe_conda_manga_env",
    "_walk_up_for_repo_root",
    "deep_merge_dict",
    "find_backend_python",
    "find_gemlatch_binary",
    "find_repo_root",
    "run_backend_stage",
]
