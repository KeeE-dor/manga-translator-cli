"""Subprocess command translator passing TSV prompts on stdin and reading stdout."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Optional, Sequence, Union

from cli_anything.manga_translator.contracts.errors import MangaCliError
from cli_anything.manga_translator.contracts.models import (
    HealthStatus,
    TranslateReply,
    TranslatorCapabilities,
)


def run_utf8_command(command: Any, prompt: str, *, env: Optional[dict[str, str]] = None,
                     **kwargs: Any) -> subprocess.CompletedProcess:
    """Decode stdout here so Windows pipe reader threads cannot swallow codec errors."""
    child_env = os.environ.copy()
    child_env.setdefault("PYTHONIOENCODING", "utf-8")
    child_env.update(env or {})
    result = subprocess.run(command, input=prompt.encode("utf-8"), capture_output=True,
                            env=child_env, **kwargs)
    result.stderr = result.stderr.decode("utf-8", errors="replace")
    result.stdout = result.stdout.decode("utf-8", errors="replace" if result.returncode else "strict")
    return result


class CmdTranslateError(MangaCliError):
    """Structured error raised when an external command translator fails."""

    def __init__(
        self,
        message: str,
        *,
        error: str = "cmd_translator_error",
        exit_code: int = 2,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message, exit_code=exit_code, error=error, details=details)


def _extract_executable(command: Union[str, Sequence[str]]) -> Optional[str]:
    if isinstance(command, str):
        raw = command.strip()
        if not raw:
            return None
        try:
            tokens = shlex.split(raw, posix=(os.name != "nt"))
        except ValueError:
            tokens = raw.split()
        if not tokens:
            return None
        return tokens[0].strip('"').strip("'")
    tokens = [str(part) for part in command if str(part)]
    return tokens[0] if tokens else None


class CmdTranslator:
    """External command translator implementing ``contracts.protocols.TranslatorBackend``."""

    name: str = "cmd"

    def __init__(
        self,
        command: Union[str, Sequence[str], None] = None,
        *,
        cwd: Optional[Union[str, Path]] = None,
        env: Optional[dict[str, str]] = None,
        shell: bool = False,
    ) -> None:
        self.command = command
        self.cwd = str(cwd) if cwd is not None else None
        self.env = dict(env) if env is not None else None
        self.shell = bool(shell)
        self._capabilities = TranslatorCapabilities(
            name=self.name,
            supports_continue_chat=False,
            supports_multimodal=False,
            supports_delete_old_chat=False,
            preferred_idle_flush_sec=1.5,
            requires_gateway=False,
            requires_browser=False,
        )

    def capabilities(self) -> TranslatorCapabilities:
        """Return advertised capabilities for this external command translator backend."""
        return self._capabilities

    def health_check(self) -> HealthStatus:
        """Verify that a command is configured and its executable can be resolved."""
        if not self.command:
            return HealthStatus(
                ok=False,
                backend=self.name,
                detail="No external translator command configured.",
                error="cmd_not_configured",
                exit_code=2,
            )
        exe = _extract_executable(self.command)
        if not exe:
            return HealthStatus(
                ok=False,
                backend=self.name,
                detail="External translator command is empty.",
                error="cmd_not_configured",
                exit_code=2,
            )
        resolved = exe if Path(exe).is_file() else shutil.which(exe)
        if resolved:
            return HealthStatus(
                ok=True,
                backend=self.name,
                detail=str(resolved),
                exit_code=0,
            )
        return HealthStatus(
            ok=False,
            backend=self.name,
            detail=f"Executable not found: {exe}",
            error="cmd_executable_not_found",
            exit_code=2,
        )

    check_health = health_check

    def translate_batch(
        self,
        prompt: str,
        *,
        attachments: Optional[list[str]] = None,
        continue_chat: bool = False,
        timeout_sec: int = 600,
        command: Union[str, Sequence[str], None] = None,
        **kwargs: Any,
    ) -> TranslateReply:
        """Pass ``prompt`` via stdin to the external command and wrap stdout in ``TranslateReply``."""
        _ = (attachments, continue_chat, kwargs)
        cmd = self.command if command is None else command
        if not cmd:
            raise CmdTranslateError(
                "No external translator command configured.",
                error="cmd_not_configured",
                exit_code=2,
            )

        use_shell = self.shell
        if isinstance(cmd, str):
            exec_cmd: Any = cmd if (use_shell or os.name == "nt") else shlex.split(cmd)
        else:
            exec_cmd = [str(part) for part in cmd]

        t0 = time.monotonic()
        try:
            proc = run_utf8_command(
                exec_cmd, prompt,
                timeout=max(1, int(timeout_sec)),
                cwd=self.cwd,
                env=self.env,
                shell=use_shell,
            )
        except UnicodeDecodeError as exc:
            raise CmdTranslateError("Translator stdout must be UTF-8.", error="cmd_encoding_error") from exc
        except subprocess.TimeoutExpired as exc:
            raise CmdTranslateError(
                f"External translator command timed out after {timeout_sec}s.",
                error="cmd_timeout",
                exit_code=124,
                details={"timeout_sec": int(timeout_sec)},
            ) from exc
        except OSError as exc:
            raise CmdTranslateError(
                f"Failed to execute external translator command: {exc}",
                error="cmd_exec_error",
                exit_code=2,
                details={"command": cmd},
            ) from exc

        elapsed_ms = int(round((time.monotonic() - t0) * 1000.0))
        if proc.returncode != 0:
            raise CmdTranslateError(
                f"External translator command exited with code {proc.returncode}: {(proc.stderr or '').strip()[:400]}",
                error="cmd_nonzero_exit",
                exit_code=int(proc.returncode) if proc.returncode else 1,
                details={
                    "returncode": int(proc.returncode),
                    "stderr": (proc.stderr or "")[:1000],
                },
            )

        return TranslateReply(
            text=proc.stdout,
            raw_payload={
                "returncode": int(proc.returncode),
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            },
            provider=self.name,
            elapsed_ms=elapsed_ms,
        )

    send_batch = translate_batch


__all__ = [
    "CmdTranslateError",
    "CmdTranslator",
]
