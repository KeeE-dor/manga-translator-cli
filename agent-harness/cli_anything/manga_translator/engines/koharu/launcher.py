"""Zero-click Koharu launcher, config.toml overlay, and MCP readiness helpers."""

from __future__ import annotations

import atexit
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.parse
from pathlib import Path
from typing import Any, Optional

DEFAULT_KOHARU_BRIDGE_MODEL_ID: str = "manga-translator-bridge"
DEFAULT_KOHARU_MCP_PORT: int = 7878

_LANG_TO_BCP47: dict[str, str] = {
    "chs": "zh-CN",
    "zh": "zh-CN",
    "zh-cn": "zh-CN",
    "zh_cn": "zh-CN",
    "zh-hans": "zh-CN",
    "zh_hans": "zh-CN",
    "cht": "zh-TW",
    "zh-tw": "zh-TW",
    "zh_tw": "zh-TW",
    "zh-hant": "zh-TW",
    "zh_hant": "zh-TW",
    "eng": "en",
    "en": "en",
    "jpn": "ja",
    "ja": "ja",
    "kor": "ko",
    "ko": "ko",
}

_SECTION_HEADER_RE = re.compile(r"^\s*\[(\[)?\s*(.+?)\s*(\])?\]\s*(?:#.*)?$")
_KEY_ASSIGN_RE = re.compile(r"""^(\s*)([A-Za-z0-9_-]+|"[^"]+"|'[^']+')\s*=""")


def map_target_lang_to_bcp47(target_lang: str) -> str:
    """Map manga-translator target language codes (e.g. ``CHS``) to BCP-47 tags."""
    raw = str(target_lang or "").strip()
    if not raw:
        return "zh-CN"
    mapped = _LANG_TO_BCP47.get(raw.lower())
    if mapped is not None:
        return mapped
    return raw


def _resolve_candidate_binary(raw: Optional[str | Path]) -> Optional[Path]:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    p = Path(text).expanduser()
    if p.is_file():
        return p.resolve()
    if p.is_dir():
        for name in ("koharu.exe", "koharu"):
            cand = p / name
            if cand.is_file():
                return cand.resolve()
    return None


def find_koharu_binary(explicit: Optional[str] = None) -> Optional[Path]:
    """Locate the Koharu executable across explicit arg, env var, PATH, and standard install dirs."""
    for candidate in (explicit, os.environ.get("KOHARU_BIN")):
        resolved = _resolve_candidate_binary(candidate)
        if resolved is not None:
            return resolved

    for cmd_name in ("koharu", "koharu.exe"):
        found = shutil.which(cmd_name)
        if found:
            resolved = _resolve_candidate_binary(found)
            if resolved is not None:
                return resolved

    home = Path.home()
    common_paths = [
        home / "AppData" / "Local" / "Koharu" / "koharu.exe",
        home / "AppData" / "Local" / "Programs" / "Koharu" / "koharu.exe",
        Path(r"C:\Program Files\Koharu\koharu.exe"),
        Path(r"C:\Program Files (x86)\Koharu\koharu.exe"),
        Path("/Applications/Koharu.app/Contents/MacOS/koharu"),
        home / "Applications" / "Koharu.app" / "Contents" / "MacOS" / "koharu",
        Path("/usr/local/bin/koharu"),
        Path("/usr/bin/koharu"),
        home / ".local" / "bin" / "koharu",
    ]
    for path in common_paths:
        if path.is_file():
            return path.resolve()
    return None


def _normalize_toml_table_name(raw_header: str) -> str:
    """Normalize dotted TOML table header segments (stripping optional quotes/spaces)."""
    parts: list[str] = []
    cur: list[str] = []
    in_quote: Optional[str] = None
    for ch in raw_header:
        if in_quote:
            cur.append(ch)
            if ch == in_quote:
                in_quote = None
        elif ch in ('"', "'"):
            in_quote = ch
            cur.append(ch)
        elif ch == ".":
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())

    cleaned: list[str] = []
    for seg in parts:
        if len(seg) >= 2 and seg[0] == seg[-1] and seg[0] in ('"', "'"):
            seg = seg[1:-1]
        cleaned.append(seg)
    return ".".join(cleaned)


def _normalize_toml_key(raw_key: str) -> str:
    seg = raw_key.strip()
    if len(seg) >= 2 and seg[0] == seg[-1] and seg[0] in ('"', "'"):
        return seg[1:-1]
    return seg


def _toml_str(value: str) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return _toml_str(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, dict):
        items = [f"{k} = {_toml_value(v)}" for k, v in value.items()]
        return "{ " + ", ".join(items) + " }"
    return _toml_str(str(value))


def _section_has_key(lines: list[str], section_name: str, target_key: str) -> bool:
    target_norm = _normalize_toml_table_name(section_name)
    in_section = False
    for line in lines:
        m = _SECTION_HEADER_RE.match(line)
        if m:
            is_array = bool(m.group(1) and m.group(3))
            if in_section:
                break
            if not is_array and _normalize_toml_table_name(m.group(2)) == target_norm:
                in_section = True
            continue
        if in_section:
            km = _KEY_ASSIGN_RE.match(line)
            if km and _normalize_toml_key(km.group(2)) == target_key:
                return True
    return False


def _upsert_toml_section(
    lines: list[str],
    section_name: str,
    updates: dict[str, str],
) -> list[str]:
    """Update or insert keys inside a TOML ``[section_name]`` table while preserving comments/layout."""
    target_norm = _normalize_toml_table_name(section_name)
    header_idx: Optional[int] = None
    section_end = len(lines)

    for idx, line in enumerate(lines):
        m = _SECTION_HEADER_RE.match(line)
        if not m:
            continue
        is_array = bool(m.group(1) and m.group(3))
        if header_idx is None:
            if not is_array and _normalize_toml_table_name(m.group(2)) == target_norm:
                header_idx = idx
        else:
            section_end = idx
            break

    if header_idx is None:
        out = list(lines)
        while out and out[-1].strip() == "":
            out.pop()
        if out:
            out.append("")
        out.append(f"[{section_name}]")
        for key, literal in updates.items():
            out.append(f"{key} = {literal}")
        return out

    out = list(lines)
    replaced_keys: set[str] = set()
    last_content_idx = header_idx

    for idx in range(header_idx + 1, section_end):
        stripped = out[idx].strip()
        if stripped and not stripped.startswith("#"):
            last_content_idx = idx
        km = _KEY_ASSIGN_RE.match(out[idx])
        if not km:
            continue
        indent = km.group(1)
        key_name = _normalize_toml_key(km.group(2))
        if key_name in updates and key_name not in replaced_keys:
            out[idx] = f"{indent}{key_name} = {updates[key_name]}"
            replaced_keys.add(key_name)

    missing_lines = [
        f"{key} = {literal}"
        for key, literal in updates.items()
        if key not in replaced_keys
    ]
    if missing_lines:
        insert_at = last_content_idx + 1
        out[insert_at:insert_at] = missing_lines
    return out


def patch_koharu_config_toml(
    raw_text: str,
    *,
    bridge_port: int,
    model_id: str = DEFAULT_KOHARU_BRIDGE_MODEL_ID,
    target_lang: str = "CHS",
) -> str:
    """Patch Koharu's ``config.toml`` to route translation to the local OpenAI-compatible bridge.

    Preserves existing comments, formatting, and unrelated sections/keys, and validates the
    resulting document with standard-library ``tomllib.loads``.
    """
    text = str(raw_text or "")
    if text.startswith("\ufeff"):
        text = text[1:]

    port = int(bridge_port)
    clean_model_id = str(model_id or DEFAULT_KOHARU_BRIDGE_MODEL_ID).strip() or DEFAULT_KOHARU_BRIDGE_MODEL_ID
    expected_model = f"openai-compatible/{clean_model_id}"
    expected_target = map_target_lang_to_bcp47(target_lang)
    expected_base_url = f"http://127.0.0.1:{port}/v1"

    lines = text.splitlines()
    pipeline = tomllib.loads(text).get("pipeline", {})
    translation = pipeline.get("translation", {})
    modern = isinstance(translation.get("model"), dict) or "target_language" in translation
    if modern:
        has_inline_model = _section_has_key(lines, "pipeline.translation", "model")
        if has_inline_model:
            merged_model = dict(translation.get("model") or {}) if isinstance(translation.get("model"), dict) else {}
            merged_model["provider"] = "openai-compatible"
            merged_model["model"] = clean_model_id
            lines = _upsert_toml_section(
                lines,
                "pipeline.translation",
                {
                    "target_language": _toml_str(expected_target),
                    "model": _toml_value(merged_model),
                },
            )
        else:
            lines = _upsert_toml_section(
                lines, "pipeline.translation", {"target_language": _toml_str(expected_target)}
            )
            lines = _upsert_toml_section(
                lines,
                "pipeline.translation.model",
                {"provider": _toml_str("openai-compatible"), "model": _toml_str(clean_model_id)},
            )
    else:
        lines = _upsert_toml_section(
            lines, "pipeline.translator",
            {"model": _toml_str(expected_model), "target": _toml_str(expected_target)},
        )
    lines = _upsert_toml_section(
        lines,
        "providers.openai-compatible",
        {
            "base_url": _toml_str(expected_base_url),
        },
    )

    patched = "\n".join(lines).rstrip("\n") + "\n"

    try:
        parsed = tomllib.loads(patched)
    except Exception as exc:
        raise ValueError(f"Patched Koharu config.toml failed TOML validation: {exc}") from exc

    if modern:
        tr_sec = parsed["pipeline"]["translation"]
        model = tr_sec.get("model", {})
        valid = (model.get("model") == clean_model_id
                 and model.get("provider") == "openai-compatible"
                 and tr_sec.get("target_language") == expected_target)
    else:
        tr_sec = parsed["pipeline"]["translator"]
        valid = tr_sec.get("model") == expected_model and tr_sec.get("target") == expected_target
    if not valid:
        raise ValueError("Patched Koharu translation configuration failed verification.")
    prov_sec = parsed["providers"]["openai-compatible"]
    if not isinstance(prov_sec, dict) or prov_sec.get("base_url") != expected_base_url:
        raise ValueError(
            "Patched Koharu config.toml failed [providers.openai-compatible] verification."
        )

    return patched


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Windows mkstemp retries PermissionError as a name collision for existing
    # directories. Exclusive creation fails immediately on a read-only profile.
    tmp_path = path.with_name(f".{path.name}.{secrets.token_hex(16)}.tmp")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(str(tmp_path), str(path))
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


_NONEXISTENT_BACKUP_MARKER: bytes = b'{"__koharu_bridge_existed__": false}'


def get_backup_path(config_path: Path) -> Path:
    """Return the sidecar backup path used to recover ``config.toml`` after an abrupt crash."""
    return config_path.parent / f".{config_path.name}.bridge_backup"


_backup_path_for = get_backup_path


def recover_koharu_config_backup(config_path: Optional[Path] = None) -> bool:
    """Restore ``config.toml`` from an orphaned ``.config.toml.bridge_backup`` if present."""
    cfg_path = (
        Path(config_path).expanduser()
        if config_path is not None
        else (Path.home() / ".koharu" / "config.toml")
    )
    backup_path = get_backup_path(cfg_path)
    if not backup_path.is_file():
        return False
    backup_bytes = backup_path.read_bytes()
    is_nonexistent_marker = False
    try:
        parsed = json.loads(backup_bytes.decode("utf-8"))
        if isinstance(parsed, dict) and parsed.get("__koharu_bridge_existed__") is False:
            is_nonexistent_marker = True
    except Exception:
        is_nonexistent_marker = False

    if is_nonexistent_marker:
        if cfg_path.exists():
            cfg_path.unlink()
    else:
        _atomic_write_bytes(cfg_path, backup_bytes)
    try:
        backup_path.unlink()
    except OSError:
        pass
    return True


class KoharuConfigOverlay:
    """Context manager that temporarily overlays ``~/.koharu/config.toml`` and restores exact bytes."""

    def __init__(
        self,
        config_path: Optional[Path] = None,
        *,
        bridge_port: int = 18787,
        model_id: str = DEFAULT_KOHARU_BRIDGE_MODEL_ID,
        target_lang: str = "CHS",
        enabled: bool = True,
    ) -> None:
        self.config_path: Path = (
            Path(config_path).expanduser()
            if config_path is not None
            else (Path.home() / ".koharu" / "config.toml")
        )
        self.backup_path: Path = get_backup_path(self.config_path)
        self.bridge_port: int = int(bridge_port)
        self.model_id: str = str(model_id or DEFAULT_KOHARU_BRIDGE_MODEL_ID)
        self.target_lang: str = str(target_lang or "CHS")
        self.enabled: bool = bool(enabled)

        self.existed: bool = False
        self.original_bytes: Optional[bytes] = None
        self.changed: bool = False
        self.restored: bool = False
        self._active: bool = False
        self._atexit_registered: bool = False

    def restore(self) -> None:
        """Restore the original ``config.toml`` bytes (idempotent)."""
        if not self._active:
            return
        try:
            if self.existed and self.original_bytes is not None:
                _atomic_write_bytes(self.config_path, self.original_bytes)
            else:
                if self.config_path.exists():
                    self.config_path.unlink()
            if self.backup_path.exists():
                try:
                    self.backup_path.unlink()
                except OSError:
                    pass
            self.restored = True
        finally:
            self._active = False
            if self._atexit_registered:
                try:
                    atexit.unregister(self.restore)
                except Exception:
                    pass
                self._atexit_registered = False

    def __enter__(self) -> "KoharuConfigOverlay":
        if not self.enabled:
            return self

        recover_koharu_config_backup(self.config_path)

        if self.config_path.exists():
            self.existed = True
            self.original_bytes = self.config_path.read_bytes()
            _atomic_write_bytes(self.backup_path, self.original_bytes)
            raw_text = self.original_bytes.decode("utf-8")
        else:
            self.existed = False
            self.original_bytes = None
            _atomic_write_bytes(self.backup_path, _NONEXISTENT_BACKUP_MARKER)
            raw_text = ""

        patched_text = patch_koharu_config_toml(
            raw_text,
            bridge_port=self.bridge_port,
            model_id=self.model_id,
            target_lang=self.target_lang,
        )
        patched_bytes = patched_text.encode("utf-8")
        self.changed = (not self.existed) or (patched_bytes != self.original_bytes)
        _atomic_write_bytes(self.config_path, patched_bytes)
        self._active = True
        atexit.register(self.restore)
        self._atexit_registered = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.restore()
        return False


def is_default_koharu_mcp_url(mcp_url: str) -> bool:
    """Return True when ``mcp_url`` points to Koharu's default local port (127.0.0.1/localhost:7878)."""
    parsed = urllib.parse.urlparse(str(mcp_url or "").strip())
    host = (parsed.hostname or "").lower()
    port = parsed.port
    return host in {"127.0.0.1", "localhost"} and port == DEFAULT_KOHARU_MCP_PORT


def _extract_mcp_host_port(mcp_client: Any) -> tuple[str, int]:
    raw_url = (
        getattr(mcp_client, "mcp_url", None)
        or getattr(mcp_client, "endpoint", None)
        or getattr(mcp_client, "url", None)
        or f"http://127.0.0.1:{DEFAULT_KOHARU_MCP_PORT}/mcp"
    )
    parsed = urllib.parse.urlparse(str(raw_url).strip())
    host = (parsed.hostname or "127.0.0.1").lower()
    port = int(parsed.port or DEFAULT_KOHARU_MCP_PORT)
    return host, port


def _reset_mcp_session(mcp_client: Any) -> None:
    """Clear cached MCP session state so a restarted Koharu server gets a fresh handshake."""
    if hasattr(mcp_client, "_initialized"):
        try:
            setattr(mcp_client, "_initialized", False)
        except Exception:
            pass
    if hasattr(mcp_client, "session_id"):
        try:
            setattr(mcp_client, "session_id", None)
        except Exception:
            pass


def _is_tcp_port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def preflight_mcp_launch(client: Any) -> None:
    """Check the desktop listener before touching any config or starting a process."""
    _check_mcp_bind(*_extract_mcp_host_port(client))


def _check_mcp_bind(host: str, port: int) -> None:
    """Match the IPv4 loopback listener used by Koharu Desktop 0.127.2."""
    if host not in {"127.0.0.1", "localhost"} or port != DEFAULT_KOHARU_MCP_PORT:
        return
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", port))
    except OSError as exc:
        code = getattr(exc, "winerror", None) or exc.errno
        if isinstance(exc, PermissionError) or code == 10013:
            reason = "bind denied; check Windows excluded TCP port ranges and local permissions"
        else:
            reason = "bind failed; check for another listener or a starting Koharu instance"
        raise RuntimeError(
            f"Koharu MCP 127.0.0.1:{port} {reason} (OS error {code}). "
            "Koharu Desktop 0.127.2 uses port 7878 in both bridge and external modes. "
            "Changing --koharu-mcp-url alone cannot move its listener."
        ) from exc


def _stop_local_koharu(host: str, port: int, wait_timeout_sec: float = 10.0) -> None:
    if host not in {"127.0.0.1", "localhost"}:
        return
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/IM", "koharu.exe", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=10,
        )
    else:
        subprocess.run(
            ["pkill", "-x", "koharu"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=10,
        )
    deadline = time.monotonic() + float(wait_timeout_sec)
    while time.monotonic() < deadline:
        if not _is_tcp_port_open(host, port, timeout=0.3):
            return
        time.sleep(0.25)


def _probe_koharu_mcp(
    mcp_client: Any,
    get_project_fn: Any,
    extract_page_ids_fn: Any,
) -> tuple[bool, bool, list[Any], Optional[str]]:
    try:
        mcp_client.health_check()
    except Exception as exc:
        _reset_mcp_session(mcp_client)
        return False, False, [], str(exc)

    try:
        proj = get_project_fn(mcp_client)
        page_ids = extract_page_ids_fn(proj)
        return True, True, list(page_ids), None
    except Exception as exc:
        return True, False, [], str(exc)


def ensure_koharu_ready(
    mcp_client: Any,
    image_paths: list[str],
    *,
    koharu_bin: Optional[Path] = None,
    restart_for_config: bool = False,
    startup_timeout_sec: float = 45.0,
    poll_interval_sec: float = 0.25,
) -> dict[str, Any]:
    """Ensure Koharu is running with an open project containing ``image_paths``.

    When Koharu is not running, has no open project, or ``restart_for_config=True`` requires
    reloading ``~/.koharu/config.toml``, this function launches/restarts ``koharu.exe`` with
    the absolute image paths on the command line and waits until MCP reports a ready project.
    """
    from cli_anything.koharu.core import project as koharu_project

    get_project_fn = koharu_project.get_project
    extract_page_ids_fn = koharu_project.extract_page_ids

    reachable, project_open, page_ids, last_err = _probe_koharu_mcp(
        mcp_client,
        get_project_fn,
        extract_page_ids_fn,
    )
    if not restart_for_config and reachable and project_open:
        return {
            "launched": False,
            "restarted": False,
            "opened_via_cli": False,
            "page_count": len(page_ids),
        }

    host, port = _extract_mcp_host_port(mcp_client)
    if not reachable:
        preflight_mcp_launch(mcp_client)

    resolved_bin = (
        _resolve_candidate_binary(koharu_bin)
        if koharu_bin is not None
        else find_koharu_binary()
    )
    if resolved_bin is None:
        raise FileNotFoundError(
            "Koharu executable not found. Install Koharu, "
            "set the KOHARU_BIN environment variable, or pass --koharu-bin <path>."
        )

    restarted = False
    if restart_for_config and reachable and host in {"127.0.0.1", "localhost"}:
        _stop_local_koharu(host, port, wait_timeout_sec=10.0)
        _reset_mcp_session(mcp_client)
        restarted = True

    abs_image_paths = [
        str(Path(p).expanduser().resolve())
        for p in (image_paths or [])
        if str(p or "").strip()
    ]
    # Koharu CLI accepts at most one positional path argument; remaining pages are imported via MCP.
    cmd = [str(resolved_bin), abs_image_paths[0]] if abs_image_paths else [str(resolved_bin)]
    launch_env = dict(os.environ)
    if not launch_env.get("HF_ENDPOINT"):
        launch_env["HF_ENDPOINT"] = "https://hf-mirror.com"
    # Keep diagnostics local. Never copy raw app output into CLI JSON.
    with tempfile.NamedTemporaryFile(prefix="koharu-start-", suffix=".log", delete=False) as log:
        try:
            process = subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT, env=launch_env,
            )
        except OSError as exc:
            raise RuntimeError(f"Cannot launch Koharu at {resolved_bin}: {exc}") from exc

    deadline = time.monotonic() + float(startup_timeout_sec)
    expected_pages = 1 if abs_image_paths else 0
    last_count = -1
    stable_since: Optional[float] = None
    while True:
        r, p_open, pids, last_err = _probe_koharu_mcp(
            mcp_client,
            get_project_fn,
            extract_page_ids_fn,
        )
        if r and p_open:
            cur_count = len(pids)
            if expected_pages == 0 or cur_count >= expected_pages:
                return {
                    "launched": True,
                    "restarted": restarted,
                    "opened_via_cli": bool(abs_image_paths),
                    "koharu_bin": str(resolved_bin),
                    "startup_log": log.name,
                    "page_count": cur_count,
                }
            if cur_count > 0:
                now = time.monotonic()
                if cur_count != last_count:
                    last_count = cur_count
                    stable_since = now
                elif stable_since is not None and (now - stable_since) >= 1.5:
                    return {
                        "launched": True,
                        "restarted": restarted,
                        "opened_via_cli": bool(abs_image_paths),
                        "koharu_bin": str(resolved_bin),
                        "startup_log": log.name,
                        "page_count": cur_count,
                    }
        exit_code = process.poll()
        if exit_code and not r:
            raise RuntimeError(
                f"Koharu exited with code {exit_code} before MCP was ready at {host}:{port}. "
                f"Startup log: {log.name}"
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(float(poll_interval_sec), remaining))

    raise TimeoutError(
        f"Timed out after {startup_timeout_sec:.1f}s waiting for Koharu MCP project to become ready "
        f"at {host}:{port} (MCP reachable={r}, project open={p_open}, last error: {last_err or 'no pages'}). "
        f"Startup log: {log.name}"
    )


__all__ = [
    "DEFAULT_KOHARU_BRIDGE_MODEL_ID",
    "DEFAULT_KOHARU_MCP_PORT",
    "KoharuConfigOverlay",
    "ensure_koharu_ready",
    "find_koharu_binary",
    "get_backup_path",
    "is_default_koharu_mcp_url",
    "map_target_lang_to_bcp47",
    "patch_koharu_config_toml",
    "recover_koharu_config_backup",
]
