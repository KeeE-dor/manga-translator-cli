"""Cross-platform advisory file locking and safe JSON persistence."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

if os.name == "nt":
    import msvcrt
else:
    import fcntl


def _acquire_file_lock(handle: Any, timeout_sec: float = 5.0) -> None:
    """Acquire an exclusive advisory lock on an open file handle."""
    if os.name == "nt":
        deadline = time.monotonic() + timeout_sec
        while True:
            try:
                handle.seek(0)
                if os.fstat(handle.fileno()).st_size == 0:
                    handle.write(" ")
                    handle.flush()
                    handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except (OSError, PermissionError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.03)
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)


def _release_file_lock(handle: Any) -> None:
    """Release an exclusive advisory lock acquired via ``_acquire_file_lock``."""
    if os.name == "nt":
        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _locked_save_json(path: str | Path, data: Any, **dump_kwargs: Any) -> None:
    """Save JSON to ``path`` safely using ``r+`` mode under an exclusive file lock.

    Opens without truncating prior to lock acquisition, then performs ``seek(0)``,
    writes serialized UTF-8 content, calls ``truncate()``, ``flush()``, and ``fsync()``.
    """
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    if not target.exists():
        # Create atomically only if absent so concurrent writers never truncate an existing file.
        try:
            fd = os.open(str(target), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o666)
            os.close(fd)
        except FileExistsError:
            pass

    kwargs = {"ensure_ascii": False, "indent": 2}
    kwargs.update(dump_kwargs)
    serialized = json.dumps(data, **kwargs)

    with open(target, "r+", encoding="utf-8") as handle:
        _acquire_file_lock(handle)
        try:
            handle.seek(0)
            handle.write(serialized)
            handle.truncate()
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            _release_file_lock(handle)
