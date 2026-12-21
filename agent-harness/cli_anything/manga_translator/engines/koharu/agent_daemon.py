"""Background daemon and bidirectional JSON/Compact-TSV bridge for Koharu `--via agent`."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.engines.koharu.launcher import (
    KoharuConfigOverlay,
    ensure_koharu_ready,
    is_default_koharu_mcp_url,
)
from cli_anything.manga_translator.engines.koharu.openai_bridge import (
    DEFAULT_KOHARU_BRIDGE_PORT,
    KoharuOpenAiBridge,
    extract_json_object_text,
)

_CODE_FENCE_RE = re.compile(r"```(?:json|JSON|tsv|TSV|text)?\s*(?P<body>.*?)\s*```", re.DOTALL)
_TRANSLATION_BLOCK_RE = re.compile(
    r"<<<TRANSLATIONS_START>>>\s*(?P<body>.*?)\s*<<<TRANSLATIONS_END>>>",
    re.DOTALL,
)


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)
    parts: list[str] = []
    for item in content:
        if isinstance(item, str):
            if item:
                parts.append(item)
        elif isinstance(item, dict):
            ptype = str(item.get("type") or "").strip().lower()
            if ptype in {"text", "input_text"} and item.get("text") is not None:
                parts.append(str(item["text"]))
    return "\n".join(parts)


def parse_koharu_source_json(
    messages: list[dict[str, Any]],
) -> tuple[dict[str, str], list[str], str]:
    """Extract numbered source JSON, ordered keys, and system prompt from Koharu messages."""
    msg_list = [m for m in (messages or []) if isinstance(m, dict)]
    system_parts: list[str] = []
    last_user_text = ""

    for msg in msg_list:
        role = str(msg.get("role") or "").strip().lower()
        text = _extract_message_text(msg.get("content")).strip()
        if not text:
            continue
        if role == "system":
            system_parts.append(text)
        elif role == "user":
            last_user_text = text

    system_prompt = "\n\n".join(system_parts)
    if not last_user_text:
        raise ValueError("No user message found in Koharu translation request.")

    json_text = extract_json_object_text(last_user_text)
    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse JSON object from Koharu user message: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("Koharu user message JSON payload must be an object.")

    key_order = [str(k) for k in parsed.keys()]
    source_obj = {str(k): ("" if v is None else str(v)) for k, v in parsed.items()}
    return source_obj, key_order, system_prompt


def _prompt_to_synthetic_messages(prompt: str) -> list[dict[str, Any]]:
    """Fallback parser converting formatted ``[SYSTEM]`` / ``[USER]`` prompt text into messages."""
    text = str(prompt or "").strip()
    if not text:
        return []
    messages: list[dict[str, Any]] = []
    if "[USER]" in text:
        before_user, after_user = text.rsplit("[USER]", 1)
        if "[SYSTEM]" in before_user:
            sys_body = before_user.split("[SYSTEM]", 1)[1].split("[HISTORY]", 1)[0].strip()
            if sys_body:
                messages.append({"role": "system", "content": sys_body})
        messages.append({"role": "user", "content": after_user.strip()})
        return messages
    return [{"role": "user", "content": text}]


def koharu_json_to_compact_tsv(
    page_index: int,
    source_obj: dict[str, str],
    key_order: list[str],
) -> str:
    """Convert Koharu numbered JSON object into Compact TSV (``#P<n>\\n0\\t...``)."""
    lines = [f"#P{int(page_index)}"]
    for idx, key in enumerate(key_order):
        raw_val = str(source_obj.get(key, "") or "")
        escaped = (
            raw_val.replace("\r\n", "\n")
            .replace("\r", "\n")
            .replace("\n", "[BR]")
            .replace("\t", " ")
        )
        lines.append(f"{idx}\t{escaped}")
    return "\n".join(lines) + "\n"


def _try_parse_json_reply(raw_text: str, key_order: list[str]) -> Optional[dict[str, str]]:
    text = str(raw_text or "").strip()
    if not text:
        return None

    has_json_hint = text.startswith("{") or "```json" in text.lower()
    candidates: list[str] = []
    for match in _CODE_FENCE_RE.finditer(text):
        body = match.group("body").strip()
        if body.startswith("{"):
            candidates.append(body)
    if text.startswith("{") or has_json_hint:
        extracted = extract_json_object_text(text)
        if extracted.startswith("{"):
            candidates.append(extracted)

    expected_set = set(key_order)
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            str_keys = {str(k) for k in obj.keys()}
            if not expected_set or (str_keys & expected_set) or has_json_hint:
                return {
                    str(k): ("" if v is None else str(v))
                    for k, v in obj.items()
                }
    return None


def _parse_tsv_reply(raw_text: str, key_order: list[str]) -> dict[str, str]:
    text = str(raw_text or "").strip()
    block_match = _TRANSLATION_BLOCK_RE.search(text)
    if block_match:
        text = block_match.group("body").strip()
    else:
        fence_match = _CODE_FENCE_RE.search(text)
        if fence_match:
            text = fence_match.group("body").strip()

    mapped: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "\t" not in line:
            continue
        idx_part, val_part = line.split("\t", 1)
        idx_str = idx_part.strip()
        if not idx_str.isdigit():
            continue
        idx = int(idx_str)
        if 0 <= idx < len(key_order):
            restored = val_part.replace("[BR]", "\n").strip()
            if restored:
                mapped[key_order[idx]] = restored
    return mapped


def agent_reply_to_koharu_json(
    raw_text: str,
    source_obj: dict[str, str],
    key_order: list[str],
    *,
    skip_missing: bool = False,
) -> tuple[Optional[dict[str, str]], list[str]]:
    """Convert an Agent reply (JSON or Compact TSV) back into Koharu's strict numbered JSON."""
    parsed_json = _try_parse_json_reply(raw_text, key_order)
    if parsed_json is not None:
        mapped = {
            k: parsed_json[k].strip()
            for k in key_order
            if k in parsed_json and str(parsed_json[k]).strip()
        }
    else:
        mapped = _parse_tsv_reply(raw_text, key_order)

    missing_keys = [k for k in key_order if not str(mapped.get(k, "")).strip()]
    if missing_keys:
        if not skip_missing:
            return None, missing_keys
        filled = {
            k: (mapped[k] if k in mapped and str(mapped[k]).strip() else str(source_obj.get(k, "")))
            for k in key_order
        }
        return filled, missing_keys

    ordered = {k: mapped[k] for k in key_order}
    return ordered, []


class KoharuAgentBridgeController:
    """Thread-safe controller coordinating Koharu's blocking translate callback with CLI agent calls."""

    def __init__(
        self,
        *,
        token: str,
        batches_dir: Path,
        total_pages: int = 0,
        idle_timeout_sec: float = 600.0,
    ) -> None:
        self.token: str = str(token)
        self.lock = threading.Lock()
        self.pending_task: Optional[dict[str, Any]] = None
        self.pending_event: Optional[threading.Event] = None
        self.submitted_json: Optional[str] = None
        self.aborted: bool = False
        self.idle_timeout_sec: float = max(1.0, float(idle_timeout_sec))
        self.batches_dir: Path = Path(batches_dir)
        self._batch_counter: int = 0
        self._active_messages: Optional[list[dict[str, Any]]] = None
        self._last_heartbeat_mono: float = time.monotonic()

        self.state: dict[str, Any] = {
            "status": "starting",
            "completed_pages": 0,
            "total_pages": int(total_pages),
            "batch_index": 0,
            "total_batches": int(total_pages),
            "page_ids": [],
            "exported_files": [],
            "error": None,
            "last_heartbeat_ts": time.time(),
            "batches_dir": str(self.batches_dir),
        }

    def set_active_messages(self, messages: Optional[list[dict[str, Any]]]) -> None:
        with self.lock:
            self._active_messages = list(messages) if messages is not None else None

    def _touch_heartbeat_locked(self) -> None:
        self._last_heartbeat_mono = time.monotonic()
        self.state["last_heartbeat_ts"] = time.time()

    def is_idle_expired(self) -> bool:
        with self.lock:
            return (time.monotonic() - self._last_heartbeat_mono) >= self.idle_timeout_sec

    def translate_fn(
        self,
        prompt: str,
        attachments: Optional[list[str]] = None,
        continue_chat: bool = False,
    ) -> str:
        """Blocking callback passed to ``KoharuOpenAiBridge`` for Koharu translate requests."""
        _ = continue_chat
        with self.lock:
            if self.aborted:
                raise RuntimeError("Koharu agent bridge session aborted.")
            active_messages = self._active_messages

        messages = active_messages if active_messages else _prompt_to_synthetic_messages(prompt)
        source_obj, key_order, system_prompt = parse_koharu_source_json(messages)

        self.batches_dir.mkdir(parents=True, exist_ok=True)
        with self.lock:
            if self.aborted:
                raise RuntimeError("Koharu agent bridge session aborted.")
            self._batch_counter += 1
            batch_idx = self._batch_counter
            page_idx = batch_idx - 1
            total_batches = max(int(self.state.get("total_pages") or 0), batch_idx)
            self.state["total_batches"] = total_batches

        task_id = f"koharu_batch_{batch_idx:03d}_{uuid.uuid4().hex[:8]}"
        source_tsv = koharu_json_to_compact_tsv(page_idx, source_obj, key_order)
        tsv_path = self.batches_dir / f"batch_{batch_idx:03d}.tsv"
        json_path = self.batches_dir / f"batch_{batch_idx:03d}.json"
        tsv_path.write_text(source_tsv, encoding="utf-8")
        json_path.write_text(
            json.dumps(source_obj, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        saved_attachments: list[str] = []
        if attachments:
            img_dir = self.batches_dir / f"batch_{batch_idx:03d}_images"
            img_dir.mkdir(parents=True, exist_ok=True)
            for src_file in attachments:
                src_p = Path(src_file)
                if src_p.is_file():
                    dst_p = img_dir / src_p.name
                    shutil.copy2(src_p, dst_p)
                    saved_attachments.append(str(dst_p))

        ev = threading.Event()
        with self.lock:
            if self.aborted:
                raise RuntimeError("Koharu agent bridge session aborted.")
            self.pending_event = ev
            self.submitted_json = None
            self.pending_task = {
                "task_id": task_id,
                "batch_index": batch_idx,
                "page_index": page_idx,
                "total_batches": total_batches,
                "source_tsv_file": str(tsv_path),
                "source_json_file": str(json_path),
                "source_tsv": source_tsv,
                "source_json": dict(source_obj),
                "expected_keys": list(key_order),
                "system_prompt": system_prompt,
                "attachments": saved_attachments,
            }
            self.state["status"] = "awaiting_agent_translation"
            self.state["batch_index"] = batch_idx
            self._touch_heartbeat_locked()

        while True:
            if ev.wait(timeout=0.25):
                break
            if self.aborted:
                raise RuntimeError("Koharu agent bridge session aborted.")
            if self.is_idle_expired():
                self.abort(reason="idle_timeout")
                raise TimeoutError("Koharu agent bridge idle timeout exceeded.")

        with self.lock:
            if self.aborted or self.submitted_json is None:
                raise RuntimeError("Koharu agent bridge session aborted.")
            result_json = self.submitted_json
            self.pending_task = None
            self.pending_event = None
            self.submitted_json = None
            self.state["completed_pages"] = int(self.state.get("completed_pages") or 0) + 1
            self.state["status"] = "running"
            self._touch_heartbeat_locked()

        return result_json

    def get_status(self) -> dict[str, Any]:
        with self.lock:
            self._touch_heartbeat_locked()
            out = dict(self.state)
            out["ok"] = True
            out["aborted"] = self.aborted
            out["has_pending"] = self.pending_task is not None
            out["pending_task_id"] = self.pending_task["task_id"] if self.pending_task else None
            return out

    def get_pending(self) -> dict[str, Any]:
        with self.lock:
            self._touch_heartbeat_locked()
            pending_copy = dict(self.pending_task) if self.pending_task is not None else None
            return {
                "ok": True,
                "status": self.state["status"],
                "pending": pending_copy,
                "batch_index": self.state["batch_index"],
                "total_batches": self.state["total_batches"],
                "completed_pages": self.state["completed_pages"],
                "total_pages": self.state["total_pages"],
                "exported_files": list(self.state.get("exported_files") or []),
                "error": self.state.get("error"),
                "aborted": self.aborted,
            }

    def submit(
        self,
        task_id: Optional[str],
        raw_text: str,
        skip_missing: bool = False,
    ) -> dict[str, Any]:
        with self.lock:
            self._touch_heartbeat_locked()
            if self.aborted:
                return {
                    "ok": False,
                    "status": "aborted",
                    "error": "session_aborted",
                    "message": "Koharu agent bridge session has been aborted.",
                }
            if self.pending_task is None or self.pending_event is None:
                return {
                    "ok": False,
                    "status": str(self.state.get("status") or "idle"),
                    "error": "no_pending_task",
                    "message": "No pending Koharu translation batch.",
                }
            expected_tid = self.pending_task["task_id"]
            if task_id and str(task_id) != expected_tid:
                return {
                    "ok": False,
                    "status": "task_id_mismatch",
                    "error": "task_id_mismatch",
                    "expected_task_id": expected_tid,
                    "message": f"Expected task_id '{expected_tid}', got '{task_id}'.",
                }

            parsed_obj, missing_keys = agent_reply_to_koharu_json(
                raw_text,
                self.pending_task["source_json"],
                self.pending_task["expected_keys"],
                skip_missing=bool(skip_missing),
            )
            if parsed_obj is None:
                return {
                    "ok": False,
                    "status": "missing_keys",
                    "error": "missing_keys",
                    "task_id": expected_tid,
                    "batch_index": self.pending_task["batch_index"],
                    "total_batches": self.pending_task["total_batches"],
                    "missing_keys": missing_keys,
                    "expected_keys": list(self.pending_task["expected_keys"]),
                    "message": f"Missing or empty translations for keys: {', '.join(missing_keys)}",
                }

            self.submitted_json = json.dumps(parsed_obj, ensure_ascii=False)
            ev = self.pending_event
            warning_msg: Optional[str] = None
            if skip_missing and missing_keys:
                warning_msg = (
                    f"Koharu agent submit (task_id={expected_tid}, batch={self.pending_task['batch_index']}): "
                    f"skip_missing=True filled {len(missing_keys)} missing key(s) with source text: "
                    f"{', '.join(missing_keys)}"
                )
                print(f"[koharu-agent] WARNING: {warning_msg}", file=sys.stderr, flush=True)
            resp = {
                "ok": True,
                "status": "accepted",
                "task_id": expected_tid,
                "batch_index": self.pending_task["batch_index"],
                "total_batches": self.pending_task["total_batches"],
                "filled_missing_keys": missing_keys,
                "warning": warning_msg,
            }
            ev.set()
            return resp

    def abort(self, *, reason: Optional[str] = None) -> dict[str, Any]:
        with self.lock:
            self._touch_heartbeat_locked()
            self.aborted = True
            self.state["status"] = "aborted"
            if reason:
                self.state["error"] = reason
            if self.pending_event is not None:
                self.pending_event.set()
            return {
                "ok": True,
                "status": "aborted",
                "aborted": True,
                "reason": reason,
            }


def _collect_exported_files(export_res: Any, dest_dir: Path, before_names: set[str]) -> list[str]:
    files: list[str] = []
    if isinstance(export_res, dict):
        for key in ("files", "exported_files", "paths", "outputs"):
            val = export_res.get(key)
            if isinstance(val, list):
                for item in val:
                    if isinstance(item, str) and item.strip():
                        files.append(item)
    if not files and dest_dir.is_dir():
        after_files = sorted(
            str(p)
            for p in dest_dir.iterdir()
            if p.is_file() and p.name not in before_names
        )
        if after_files:
            files = after_files
        else:
            files = sorted(str(p) for p in dest_dir.iterdir() if p.is_file())
    return files


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_daemon_main(config_path: Path) -> None:
    """Run the Koharu agent bridge daemon until completion, abort, or idle timeout."""
    from cli_anything.koharu.core import pipeline as koharu_pipeline
    from cli_anything.manga_translator.engines.koharu.engine import (
        DEFAULT_KOHARU_MCP_URL,
        _import_and_resolve_pages,
        _load_koharu_core,
        _norm_image_key,
    )

    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    mcp_url = str(cfg.get("mcp_url") or DEFAULT_KOHARU_MCP_URL).strip()
    bridge_port = int(cfg.get("bridge_port", DEFAULT_KOHARU_BRIDGE_PORT))
    token = str(cfg.get("token") or uuid.uuid4().hex)
    image_paths = [str(p) for p in (cfg.get("image_paths") or [])]
    norm_paths = [_norm_image_key(p) for p in image_paths]
    target_lang = str(cfg.get("target_lang") or "CHS")
    inpaint = bool(cfg.get("inpaint", True))
    no_render = bool(cfg.get("no_render", False))
    output_dir = cfg.get("output_dir")
    save_to_chinese_dir = bool(cfg.get("save_to_chinese_dir", True))
    output_format = str(cfg.get("output_format") or "png")
    timeout_sec = float(cfg.get("timeout_sec") or 3600.0)
    daemon_idle_timeout = float(cfg.get("daemon_idle_timeout") or 600.0)
    multimodal = bool(cfg.get("multimodal", False))
    auto_launch = bool(cfg.get("auto_launch", True))
    auto_configure_bridge = bool(cfg.get("auto_configure_bridge", True))
    koharu_bin = cfg.get("koharu_bin")
    koharu_config_path = Path(cfg["koharu_config_path"]) if cfg.get("koharu_config_path") else None
    batches_dir = Path(cfg["batches_dir"])
    log_path = Path(cfg["log_path"]) if cfg.get("log_path") else None
    ready_file = Path(cfg["ready_file"]) if cfg.get("ready_file") else None

    core = _load_koharu_core()
    stop_runs = koharu_pipeline.stop_runs

    ctrl = KoharuAgentBridgeController(
        token=token,
        batches_dir=batches_dir,
        total_pages=len(norm_paths),
        idle_timeout_sec=daemon_idle_timeout,
    )

    client = core["KoharuMcpClient"](mcp_url, timeout_sec=min(timeout_sec, 120.0))
    is_default_endpoint = is_default_koharu_mcp_url(mcp_url)

    probe_reachable = False
    probe_project_open = False
    if auto_launch or koharu_config_path is not None:
        try:
            client.health_check()
            probe_reachable = True
            try:
                core["get_project"](client)
                probe_project_open = True
            except Exception:
                probe_project_open = False
        except Exception:
            probe_reachable = False
            probe_project_open = False

    if not is_default_endpoint and probe_reachable and probe_project_open:
        overlay_enabled = bool(auto_configure_bridge and koharu_config_path is not None)
        should_launch = False
    else:
        overlay_enabled = bool(
            auto_configure_bridge and (is_default_endpoint or koharu_config_path is not None)
        )
        should_launch = bool(auto_launch)

    with KoharuOpenAiBridge(
        translate_fn=ctrl.translate_fn,
        port=bridge_port,
        supports_continue_chat=False,
        multimodal=multimodal,
        log_path=log_path,
        agent_controller=ctrl,
    ) as bridge:
        actual_port = bridge.port
        with KoharuConfigOverlay(
            config_path=koharu_config_path,
            bridge_port=actual_port,
            target_lang=target_lang,
            enabled=overlay_enabled,
        ) as overlay:
            if ready_file is not None:
                _write_json_atomic(
                    ready_file,
                    {
                        "ok": True,
                        "pid": os.getpid(),
                        "port": actual_port,
                        "bridge_url": f"http://127.0.0.1:{actual_port}",
                        "v1_url": bridge.base_url,
                        "config_patched": bool(overlay.enabled and overlay.changed),
                    },
                )

            def _worker() -> None:
                try:
                    opened_via_cli = False
                    if should_launch:
                        ready_info = ensure_koharu_ready(
                            client,
                            norm_paths,
                            koharu_bin=Path(koharu_bin) if koharu_bin else None,
                            restart_for_config=bool(overlay.enabled and overlay.changed),
                            startup_timeout_sec=min(timeout_sec, 45.0),
                        )
                        opened_via_cli = bool(ready_info.get("opened_via_cli"))
                    else:
                        client.health_check()

                    with ctrl.lock:
                        if ctrl.aborted:
                            return
                        ctrl.state["status"] = "running"

                    target_page_ids, _imported_count, _imported_res = _import_and_resolve_pages(
                        client,
                        core,
                        norm_paths,
                        chunk_size=50,
                        opened_via_cli=opened_via_cli,
                    )
                    with ctrl.lock:
                        ctrl.state["page_ids"] = list(target_page_ids)
                        ctrl.state["total_pages"] = len(target_page_ids)
                        ctrl.state["total_batches"] = len(target_page_ids)
                        if ctrl.aborted:
                            return

                    stages_list = ["detect", "recognize"] + (["inpaint"] if inpaint else []) + ["translate"]
                    run_res = core["run_stages"](
                        client,
                        stages_list,
                        target={"pages": target_page_ids},
                    )
                    run_id = run_res.get("run") if isinstance(run_res, dict) else None
                    if run_id is not None:
                        core["wait_run"](client, run_id, timeout_sec=timeout_sec)

                    if ctrl.aborted:
                        return

                    exported_files: list[str] = []
                    if not no_render:
                        if output_dir:
                            dest_dir = Path(output_dir).expanduser().resolve()
                        elif save_to_chinese_dir:
                            dest_dir = Path(norm_paths[0]).parent / "Chinese"
                        else:
                            dest_dir = Path(norm_paths[0]).parent
                        dest_dir.mkdir(parents=True, exist_ok=True)
                        before_names = {p.name for p in dest_dir.iterdir() if p.is_file()}
                        export_res = core["export_pages"](
                            client,
                            dest_dir,
                            fmt=output_format or "png",
                            pages=target_page_ids,
                        )
                        exported_files = _collect_exported_files(export_res, dest_dir, before_names)

                    with ctrl.lock:
                        if not ctrl.aborted:
                            ctrl.state["exported_files"] = exported_files
                            ctrl.state["status"] = "completed"
                except Exception as exc:
                    with ctrl.lock:
                        if not ctrl.aborted:
                            ctrl.state["status"] = "error"
                            ctrl.state["error"] = str(exc)

            worker = threading.Thread(target=_worker, name="koharu-agent-worker", daemon=True)
            worker.start()

            stop_sent = False
            while worker.is_alive():
                if ctrl.aborted:
                    if not stop_sent:
                        stop_sent = True
                        try:
                            stop_runs(client)
                        except Exception:
                            pass
                    worker.join(timeout=3.0)
                    break
                if ctrl.is_idle_expired():
                    ctrl.abort(reason="idle_timeout")
                    if not stop_sent:
                        stop_sent = True
                        try:
                            stop_runs(client)
                        except Exception:
                            pass
                    worker.join(timeout=3.0)
                    break
                time.sleep(0.05)

            if ctrl.aborted and not stop_sent:
                stop_sent = True
                try:
                    stop_runs(client)
                except Exception:
                    pass

            # Allow CLI to read final completed/error state before clean shutdown & config restore.
            time.sleep(1.5 if not ctrl.aborted else 0.3)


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
    if pid_int <= 0 or not is_pid_alive(pid_int):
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


def _is_loopback_port_available(port: int) -> bool:
    if port <= 0 or port > 65535:
        return False
    # Probe via connect_ex first so sockets bound with SO_REUSEADDR on Windows are detected as occupied.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.05)
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                return False
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
            if sys.platform == "win32" and exclusive is not None:
                try:
                    sock.setsockopt(socket.SOL_SOCKET, exclusive, 1)
                except OSError:
                    pass
            sock.bind(("127.0.0.1", port))
            return True
    except OSError:
        return False


def pick_available_loopback_port(preferred_port: int) -> int:
    """Return ``preferred_port`` if bindable on 127.0.0.1, else probe +1..+32, else 0."""
    port = int(preferred_port)
    if port <= 0:
        return 0
    if _is_loopback_port_available(port):
        return port
    for offset in range(1, 33):
        candidate = port + offset
        if candidate > 65535:
            break
        if _is_loopback_port_available(candidate):
            return candidate
    return 0


def spawn_koharu_agent_daemon(config_payload: dict[str, Any], work_dir: Path) -> int:
    """Spawn the detached Koharu agent bridge daemon process and return its PID."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = work_dir / "koharu_agent_daemon_config.json"
    _write_json_atomic(cfg_path, config_payload)

    cmd = [
        sys.executable,
        "-m",
        "cli_anything.manga_translator.engines.koharu.agent_daemon",
        "--config",
        str(cfg_path),
    ]
    log_file = work_dir / "koharu_agent_daemon.log"
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "close_fds": True,
    }
    if sys.platform == "win32":
        detached = getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        create_new_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
        base_flags = detached | create_no_window | create_new_group
        kwargs["creationflags"] = base_flags | breakaway
    else:
        kwargs["start_new_session"] = True

    with log_file.open("ab") as fh:
        kwargs["stdout"] = fh
        kwargs["stderr"] = fh
        try:
            proc = subprocess.Popen(cmd, **kwargs)
        except OSError:
            if sys.platform == "win32":
                kwargs["creationflags"] = base_flags
                proc = subprocess.Popen(cmd, **kwargs)
            else:
                raise
    return int(proc.pid)


def http_agent_request(
    bridge_url: str,
    path: str,
    token: str,
    method: str = "GET",
    payload: Optional[dict[str, Any]] = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Send a loopback HTTP request to the Koharu agent bridge daemon, bypassing system proxies."""
    url = f"{str(bridge_url).rstrip('/')}/{str(path).lstrip('/')}"
    data: Optional[bytes] = None
    headers: dict[str, str] = {
        "X-Agent-Token": str(token),
        "Accept": "application/json",
    }
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"

    req = urllib.request.Request(url, data=data, headers=headers, method=str(method).upper())
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=float(timeout)) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {"ok": True}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else ""
        if exc.code == 400 and raw.strip():
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        raise RuntimeError(f"Koharu agent daemon HTTP {exc.code} on {path}: {raw or exc.reason}") from exc


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Koharu --via agent bridge daemon")
    parser.add_argument("--config", required=True, help="Path to daemon JSON config file.")
    args = parser.parse_args(argv)
    run_daemon_main(Path(args.config))
    return 0


__all__ = [
    "KoharuAgentBridgeController",
    "agent_reply_to_koharu_json",
    "http_agent_request",
    "is_pid_alive",
    "koharu_json_to_compact_tsv",
    "parse_koharu_source_json",
    "pick_available_loopback_port",
    "run_daemon_main",
    "spawn_koharu_agent_daemon",
    "terminate_pid",
    "wait_pid_exit",
]


if __name__ == "__main__":
    raise SystemExit(main())
