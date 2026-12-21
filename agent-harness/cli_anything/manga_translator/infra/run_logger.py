"""Unified structured JSONL + human-readable run logging with strict secret redaction."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.infra.config_store import (
    load_cli_config,
    register_config_save_hook,
)
from cli_anything.manga_translator.infra.paths import find_repo_root

LOG_DETAIL_LEVELS = ("standard", "detailed", "full")

_LOG_LOCK = threading.Lock()
_LOG_SETTINGS_CACHE: dict[str, tuple[str, bool]] = {}

_SENSITIVE_KEY_SUBSTRINGS = (
    "api_key",
    "secret",
    "password",
    "authorization",
    "cookie",
    "credential",
)

# Non-secret token usage / limit counters that must NOT be redacted.
_NON_SENSITIVE_TOKEN_EXACT = frozenset(
    {
        "tokens",
        "token_count",
        "tokencount",
        "max_tokens",
        "max_output_tokens",
        "max_completion_tokens",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cached_tokens",
        "reasoning_tokens",
        "input_tokens",
        "output_tokens",
        "audio_tokens",
        "prompttokencount",
        "candidatestokencount",
        "totaltokencount",
        "thoughtstokencount",
        "cachedcontenttokencount",
        "tooluseprompttokencount",
    }
)

_BEARER_RE = re.compile(r"(?i)(bearer\s+)[^\s\"']+")
_QUERY_KEY_RE = re.compile(r"(?i)([?&]key=)[^&\s\"']+")
_URL_CREDS_RE = re.compile(r"(https?://)[^:@/\s]+:[^@/\s]+@")

_STANDARD_DROP_FIELDS = frozenset(
    {
        "prompt",
        "system_prompt",
        "user_prompt",
        "raw_reply",
        "source_tsv",
        "extracted_tsv",
        "translated_tsv",
        "translated_text",
        "translations",
        "config_snapshot",
        "previous_context",
    }
)

_DETAILED_TRUNCATE_FIELDS = frozenset(
    {
        "prompt",
        "system_prompt",
        "user_prompt",
        "raw_reply",
        "previous_context",
    }
)
_DETAILED_MAX_STR_LEN = 4000

_READABLE_BLOCK_FIELDS = frozenset(
    {
        "ts",
        "event",
        "prompt",
        "system_prompt",
        "user_prompt",
        "raw_reply",
        "reply_excerpt",
        "source_tsv",
        "extracted_tsv",
        "translated_tsv",
        "translated_text",
        "translations",
        "extracted_terms",
        "issues",
        "traceback",
        "config_snapshot",
        "previous_context",
        "slot_attempts",
        "missing_ids",
        "details",
        "matched_glossary",
        "multimodal_images",
        "page_results",
        "page_states",
    }
)

_READABLE_HEADER_ORDER = (
    "via",
    "concurrent",
    "stage",
    "batch",
    "total_batches",
    "attempt",
    "page",
    "pages",
    "batch_pages",
    "fallback_pages",
    "provider",
    "model",
    "slot",
    "slot_count",
    "ok",
    "skipped",
    "has_block",
    "regions",
    "regions_count",
    "region_count",
    "regions_updated",
    "missing_count",
    "refusal",
    "elapsed_ms",
    "inpaint_elapsed_ms",
    "render_elapsed_ms",
    "total_elapsed_ms",
    "avg_page_ms",
    "usage",
    "mode",
    "mask_is_refined",
    "inpainter",
    "solid_fill_pure_bubbles",
    "detector",
    "ocr",
    "image_size",
    "renderer",
    "layout_mode",
    "font_family",
    "context_pages",
    "context_chars",
    "continue_chat",
    "include_guidelines",
    "attachments",
    "delete_old_chat_ok",
    "deleted",
    "total_issues",
    "empty_count",
    "residual_kana_count",
    "extracted_pages",
    "translated_pages",
    "rendered_pages",
    "translated_regions",
    "translated_dedup",
    "cache_hits",
    "skipped_pages",
    "skipped_batches",
    "failed_pages",
    "extracted_terms_count",
    "output_path",
    "json_path",
    "inpainted_path",
    "saved_glossary_path",
    "worker_log_file",
    "exit_code",
    "reason",
    "error",
    "message",
)


def resolve_log_dir(repo_root: Optional[Path] = None) -> Path:
    """Resolve the active CLI log directory, preferring ``MANGA_TRANSLATOR_LOG_DIR``."""
    env_dir = os.environ.get("MANGA_TRANSLATOR_LOG_DIR", "").strip()
    if env_dir:
        log_dir = Path(env_dir).expanduser()
        log_dir.mkdir(parents=True, exist_ok=True)
        return log_dir
    root = Path(repo_root) if repo_root is not None else find_repo_root()
    log_dir = root / "result"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def create_run_log_path(
    prefix: str = "cli_run",
    repo_root: Optional[Path] = None,
) -> Optional[Path]:
    """Create a collision-free timestamped JSONL log path (best-effort)."""
    try:
        log_dir = resolve_log_dir(repo_root)
        ts = time.strftime("%Y%m%d_%H%M%S")
        return log_dir / f"{prefix}_{ts}_{os.getpid()}_{uuid.uuid4().hex[:6]}.jsonl"
    except Exception:
        return None


def get_readable_log_path(log_path: Optional[Path]) -> Optional[Path]:
    """Map a ``.jsonl`` log path to its sibling human-readable ``.log`` path."""
    if log_path is None:
        return None
    if isinstance(log_path, str):
        if not log_path.strip():
            return None
        path = Path(log_path)
    elif isinstance(log_path, Path):
        path = log_path
    else:
        return None
    if path.suffix.lower() == ".jsonl":
        return path.with_suffix(".log")
    if path.suffix.lower() == ".log":
        return path.with_name(f"{path.stem}_readable.log")
    return path.with_suffix(".log")


def _sanitize_str(text: str) -> str:
    masked = _BEARER_RE.sub(r"\1***REDACTED***", text)
    masked = _QUERY_KEY_RE.sub(r"\1***REDACTED***", masked)
    masked = _URL_CREDS_RE.sub(r"\1***REDACTED***@", masked)
    return masked


def _is_sensitive_key(key: Any) -> bool:
    lowered = str(key).strip().lower()
    if any(sub in lowered for sub in _SENSITIVE_KEY_SUBSTRINGS):
        return True
    if "token" in lowered:
        if lowered in _NON_SENSITIVE_TOKEN_EXACT:
            return False
        if lowered.endswith("_tokens") or lowered.endswith("tokencount") or lowered.endswith("_token_count"):
            return False
        return True
    return False


def sanitize_log_data(obj: Any) -> Any:
    """Recursively redact sensitive keys, bearer tokens, URL keys, and proxy credentials."""
    if isinstance(obj, dict):
        cleaned: dict[Any, Any] = {}
        for k, v in obj.items():
            if _is_sensitive_key(k):
                if v is None or v == "":
                    cleaned[k] = v
                else:
                    cleaned[k] = "***REDACTED***"
            else:
                cleaned[k] = sanitize_log_data(v)
        return cleaned
    if isinstance(obj, list):
        return [sanitize_log_data(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(sanitize_log_data(item) for item in obj)
    if isinstance(obj, str):
        return _sanitize_str(obj)
    return obj


def _read_engine_config_dict(repo_root: Optional[Path] = None) -> dict[str, Any]:
    try:
        root = Path(repo_root) if repo_root is not None else find_repo_root()
        cfg_dir = root / "config"
        for name in ("config.json", "config-example.json"):
            candidate = cfg_dir / name
            if candidate.is_file():
                loaded = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    return loaded
    except Exception:
        pass
    return {}


def build_config_snapshot(
    repo_root: Optional[Path] = None,
    engine_config: Optional[dict[str, Any]] = None,
    cli_config: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Collect a redacted snapshot of active CLI and engine configuration."""
    try:
        active_cli = dict(cli_config) if isinstance(cli_config, dict) else load_cli_config(repo_root)
    except Exception:
        active_cli = {}

    if isinstance(engine_config, dict):
        active_engine = dict(engine_config)
    else:
        active_engine = _read_engine_config_dict(repo_root)

    snapshot: dict[str, Any] = {"agent_cli": active_cli}
    for section in ("detector", "ocr", "inpainter", "render", "translator", "cli"):
        sec_val = active_engine.get(section)
        if isinstance(sec_val, dict):
            snapshot[section] = dict(sec_val)
    for root_key in ("force_simple_sort", "kernel_size", "mask_dilation_offset", "use_custom_api_params"):
        if root_key in active_engine:
            snapshot[root_key] = active_engine[root_key]
    return sanitize_log_data(snapshot)


def clear_log_settings_cache() -> None:
    """Clear the in-process cache for ``get_log_settings``."""
    with _LOG_LOCK:
        _LOG_SETTINGS_CACHE.clear()


def get_log_settings(repo_root: Optional[Path] = None, *, refresh: bool = False) -> tuple[str, bool]:
    """Read ``(log_detail, log_readable)`` from CLI config with in-process caching."""
    cache_key = str(Path(repo_root).resolve()) if repo_root is not None else "__default__"
    if not refresh:
        with _LOG_LOCK:
            cached = _LOG_SETTINGS_CACHE.get(cache_key)
            if cached is not None:
                return cached
    try:
        cfg = load_cli_config(repo_root)
        detail = str(cfg.get("log_detail") or "full").strip().lower()
        if detail not in LOG_DETAIL_LEVELS:
            detail = "full"
        raw_readable = cfg.get("log_readable", True)
        if isinstance(raw_readable, str):
            readable = raw_readable.strip().lower() not in {"false", "0", "no", "off"}
        else:
            readable = bool(raw_readable)
        result = (detail, readable)
    except Exception:
        result = ("full", True)
    with _LOG_LOCK:
        _LOG_SETTINGS_CACHE[cache_key] = result
    return result


def list_run_logs(repo_root: Optional[Path] = None) -> list[dict[str, Any]]:
    """List CLI run log files (`.jsonl` and `.log`) in the resolved log directory, newest first."""
    log_dir = resolve_log_dir(repo_root)
    entries: list[dict[str, Any]] = []
    if not log_dir.is_dir():
        return entries
    for p in log_dir.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() not in {".jsonl", ".log"}:
            continue
        if not p.name.startswith("cli_"):
            continue
        try:
            st = p.stat()
            entries.append(
                {
                    "name": p.name,
                    "path": str(p),
                    "size_bytes": int(st.st_size),
                    "mtime": float(st.st_mtime),
                    "modified": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
                }
            )
        except OSError:
            continue
    entries.sort(key=lambda item: item["mtime"], reverse=True)
    return entries


def clean_run_logs(
    repo_root: Optional[Path] = None,
    *,
    keep_latest: int = 20,
    max_age_days: Optional[int] = None,
    remove_all: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Delete old CLI log files from the resolved log directory."""
    log_dir = resolve_log_dir(repo_root)
    entries = list_run_logs(repo_root)
    now = time.time()
    cutoff = (now - float(max_age_days) * 86400.0) if max_age_days is not None else None
    keep_n = 0 if remove_all else max(0, int(keep_latest))

    deleted: list[str] = []
    freed_bytes = 0
    kept = 0
    for idx, item in enumerate(entries):
        should_delete = False
        if remove_all:
            should_delete = True
        else:
            if idx >= keep_n:
                should_delete = True
            if cutoff is not None and item["mtime"] < cutoff:
                should_delete = True
        if should_delete:
            if not dry_run:
                try:
                    Path(item["path"]).unlink(missing_ok=True)
                except OSError:
                    continue
            deleted.append(item["name"])
            freed_bytes += int(item["size_bytes"])
        else:
            kept += 1

    return {
        "ok": True,
        "log_dir": str(log_dir),
        "dry_run": bool(dry_run),
        "deleted_count": len(deleted),
        "kept_count": kept,
        "freed_bytes": freed_bytes,
        "deleted_files": deleted,
    }


def build_translation_pairs(
    batch: dict[str, Any],
    patch: Optional[dict[str, Any]],
) -> list[dict[str, str]]:
    """Pair source entries from ``batch`` with their translated strings in ``patch``."""
    if not isinstance(batch, dict) or not isinstance(patch, dict):
        return []
    pairs: list[dict[str, str]] = []
    patch_dedup = patch.get("dedup") or {}
    for did, src in (batch.get("dedup_entries") or {}).items():
        if did in patch_dedup:
            entry = patch_dedup[did]
            dst = str(entry.get("translation") if isinstance(entry, dict) else entry)
            pairs.append({"id": str(did), "src": str(src), "dst": dst})

    patch_pages = patch.get("pages") or {}
    for pidx_key, rows in sorted((batch.get("pages") or {}).items(), key=lambda kv: int(kv[0])):
        pidx = int(pidx_key)
        page_map = patch_pages.get(pidx) or patch_pages.get(str(pidx)) or {}
        if not isinstance(page_map, dict):
            continue
        for rid, src in rows:
            entry = page_map.get(rid)
            if entry is None:
                entry = page_map.get(str(rid))
            if entry is None:
                continue
            dst = str(entry.get("translation") if isinstance(entry, dict) else entry)
            pairs.append({"id": f"P{pidx}:{rid}", "src": str(src), "dst": dst})
    return pairs


def format_missing_ids(missing_info: Optional[dict[str, Any]]) -> list[str]:
    """Convert ``find_missing_entries`` output to compact human/JSON IDs."""
    if not isinstance(missing_info, dict):
        return []
    ids: list[str] = []
    for did in missing_info.get("missing_dedup") or []:
        ids.append(str(did))
    for item in missing_info.get("missing_regions") or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            ids.append(f"P{item[0]}:{item[1]}")
        elif isinstance(item, dict) and "page" in item and "index" in item:
            ids.append(f"P{item['page']}:{item['index']}")
        else:
            ids.append(str(item))
    return ids


def _apply_detail_level(event: dict[str, Any], detail_level: str) -> dict[str, Any]:
    if detail_level == "full":
        return event
    if detail_level == "standard":
        return {k: v for k, v in event.items() if k not in _STANDARD_DROP_FIELDS}
    # detailed: preserve structured details, truncate extra-long text fields > 4000 chars
    out: dict[str, Any] = {}
    for k, v in event.items():
        if k in _DETAILED_TRUNCATE_FIELDS and isinstance(v, str) and len(v) > _DETAILED_MAX_STR_LEN:
            out[k] = v[:_DETAILED_MAX_STR_LEN] + "...[truncated]"
        else:
            out[k] = v
    return out


def _compact_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=str)
    text = str(value).replace("\r", "").replace("\n", "\\n")
    if len(text) > 160:
        return text[:157] + "..."
    return text


def _format_readable_entry(record: dict[str, Any]) -> str:
    ts = record.get("ts", "")
    event_name = str(record.get("event") or "event").upper()
    parts: list[str] = []
    seen: set[str] = set()

    for key in _READABLE_HEADER_ORDER:
        if key in record and record[key] is not None and record[key] != "" and record[key] != {}:
            parts.append(f"{key}={_compact_scalar(record[key])}")
            seen.add(key)

    for key, val in record.items():
        if key in seen or key in _READABLE_BLOCK_FIELDS:
            continue
        if val is None or val == "" or val == {} or val == []:
            continue
        parts.append(f"{key}={_compact_scalar(val)}")

    header = f"[{ts}] [{event_name}]"
    if parts:
        header = f"{header} " + " ".join(parts)

    lines: list[str] = [header]

    translations = record.get("translations")
    if isinstance(translations, list) and translations:
        lines.append(f"  translations ({len(translations)}):")
        for item in translations:
            if isinstance(item, dict):
                tid = item.get("id", "?")
                src = str(item.get("src", "")).replace("\r", "").replace("\n", "\\n")
                dst = str(item.get("dst", "")).replace("\r", "").replace("\n", "\\n")
                lines.append(f"    [{tid}] {src} -> {dst}")

    missing_ids = record.get("missing_ids")
    if isinstance(missing_ids, list) and missing_ids:
        lines.append(f"  missing_ids ({len(missing_ids)}): {', '.join(str(x) for x in missing_ids)}")

    extracted_terms = record.get("extracted_terms")
    if isinstance(extracted_terms, list) and extracted_terms:
        lines.append(f"  extracted_terms ({len(extracted_terms)}):")
        for term in extracted_terms:
            if isinstance(term, dict):
                cat = term.get("category", "")
                orig = term.get("original", "")
                trans = term.get("translation", "")
                lines.append(f"    [{cat}] {orig} -> {trans}")
            else:
                lines.append(f"    {term}")

    slot_attempts = record.get("slot_attempts")
    if isinstance(slot_attempts, list) and slot_attempts:
        lines.append(f"  slot_attempts ({len(slot_attempts)}):")
        for sa in slot_attempts:
            lines.append(f"    {json.dumps(sa, ensure_ascii=False, default=str)}")

    issues = record.get("issues")
    if isinstance(issues, list) and issues:
        lines.append(f"  issues ({len(issues)}):")
        for issue in issues:
            lines.append(f"    {json.dumps(issue, ensure_ascii=False, default=str)}")

    page_results = record.get("page_results")
    if isinstance(page_results, list) and page_results:
        lines.append(f"  page_results ({len(page_results)}):")
        for pr in page_results:
            lines.append(f"    {json.dumps(pr, ensure_ascii=False, default=str)}")

    page_states = record.get("page_states")
    if isinstance(page_states, dict) and page_states:
        lines.append(f"  page_states: {json.dumps(page_states, ensure_ascii=False, default=str)}")

    config_snapshot = record.get("config_snapshot")
    if isinstance(config_snapshot, dict) and config_snapshot:
        lines.append("  config_snapshot:")
        for sec, val in config_snapshot.items():
            lines.append(f"    {sec}: {json.dumps(val, ensure_ascii=False, default=str)}")

    tb = record.get("traceback")
    if isinstance(tb, str) and tb.strip():
        lines.append("  traceback:")
        for tb_line in tb.rstrip().splitlines():
            lines.append(f"    {tb_line}")

    return "\n".join(lines) + "\n"


def append_run_log(
    log_path: Optional[Path],
    event: dict[str, Any],
    *,
    detail_level: Optional[str] = None,
    readable: Optional[bool] = None,
) -> None:
    """Append one redacted JSONL event and optional human-readable summary (thread-safe, best-effort)."""
    if log_path is None:
        return
    if isinstance(log_path, str):
        if not log_path.strip():
            return
        path = Path(log_path)
    elif isinstance(log_path, Path):
        path = log_path
    else:
        return

    try:
        if detail_level is None or readable is None:
            cfg_detail, cfg_readable = get_log_settings()
        else:
            cfg_detail, cfg_readable = "full", True
        eff_detail = str(detail_level or cfg_detail).strip().lower()
        if eff_detail not in LOG_DETAIL_LEVELS:
            eff_detail = "full"
        eff_readable = cfg_readable if readable is None else bool(readable)

        sanitized = sanitize_log_data(dict(event))
        filtered = _apply_detail_level(sanitized, eff_detail)
        record = {"ts": datetime.now().isoformat(timespec="milliseconds"), **filtered}
        line = json.dumps(record, ensure_ascii=False, default=str)
        readable_path = get_readable_log_path(path) if eff_readable else None
        readable_text = (
            _format_readable_entry(record)
            if readable_path is not None and readable_path != path
            else None
        )

        with _LOG_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
            if readable_text is not None and readable_path is not None:
                readable_path.parent.mkdir(parents=True, exist_ok=True)
                with open(readable_path, "a", encoding="utf-8") as rhandle:
                    rhandle.write(readable_text)
    except Exception:
        pass


register_config_save_hook(clear_log_settings_cache)
