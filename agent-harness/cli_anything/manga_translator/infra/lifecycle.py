"""Shared lifecycle primitives. Callers hold their own queue or bridge locks."""
import ctypes
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


def write_state(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    tmp = None
    try:
        with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(content)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


class Heartbeat:
    def __init__(self):
        self.touch()

    def touch(self) -> None:
        self.last = time.monotonic()

    def elapsed(self) -> float:
        return max(0.0, time.monotonic() - self.last)

    def expired(self, timeout: float, *, busy: bool = False) -> bool:
        return timeout > 0 and not busy and self.elapsed() >= timeout


def is_pid_alive(pid: int) -> bool:
    """Return True if a process with ``pid`` is currently running."""
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_int <= 0:
        return False
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_ACCESS_DENIED = 5
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid_int)
        if not handle:
            err = kernel32.GetLastError()
            return err == ERROR_ACCESS_DENIED
        try:
            exit_code = ctypes.c_ulong(0)
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            return bool(ok) and int(exit_code.value) == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid_int, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def wait_pid_exit(pid: int, timeout: float = 5.0) -> bool:
    """Poll until ``pid`` exits or ``timeout`` seconds elapse. Returns True if exited."""
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return True
    if pid_int <= 0:
        return True
    deadline = time.monotonic() + max(0.0, float(timeout))
    while is_pid_alive(pid_int):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


def terminate_pid(pid: int) -> None:
    """Best-effort force-terminate ``pid`` across Windows and POSIX."""
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return
    if pid_int <= 0 or pid_int == os.getpid() or not is_pid_alive(pid_int):
        return
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.windll.kernel32
            PROCESS_TERMINATE = 0x0001
            handle = kernel32.OpenProcess(PROCESS_TERMINATE, False, pid_int)
            if handle:
                try:
                    if kernel32.TerminateProcess(handle, 1):
                        return
                finally:
                    kernel32.CloseHandle(handle)
        except Exception:
            pass
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid_int), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
                check=False,
            )
        except Exception:
            pass
        return

    try:
        os.kill(pid_int, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        return
    if not wait_pid_exit(pid_int, timeout=1.0):
        try:
            os.kill(pid_int, getattr(signal, "SIGKILL", signal.SIGTERM))
        except (ProcessLookupError, PermissionError, OSError):
            pass


