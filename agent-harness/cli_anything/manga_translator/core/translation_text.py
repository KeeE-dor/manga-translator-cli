"""Translation text."""

from __future__ import annotations

import json
import unicodedata
from typing import Any, Optional

_LEXICAL_CATEGORIES = frozenset({"Lu", "Ll", "Lt", "Lo"})
_TRAILING_REMOVABLE_PUNCT_CHARS = ".。．｡︒﹒,，︐﹐‚„"
_TRAILING_CLOSERS = "\"'”’)]}）］】〉》」』"
_OPENCC_CACHE: dict[str, Any] = {}


def _split_text_tail(text: str) -> tuple[str, str]:
    value = str(text or "")
    end = len(value)
    while end > 0 and value[end - 1].isspace():
        end -= 1
    whitespace_suffix = value[end:]
    core = value[:end]
    close_start = len(core)
    while close_start > 0 and core[close_start - 1] in _TRAILING_CLOSERS:
        close_start -= 1
    return core[:close_start], core[close_start:] + whitespace_suffix


def _has_terminal_punctuation(text: str) -> bool:
    body, _suffix = _split_text_tail(text)
    if not body:
        return False
    last_char = body[-1]
    if last_char in _TRAILING_REMOVABLE_PUNCT_CHARS:
        return True
    return unicodedata.category(last_char).startswith("P")


def _remove_trailing_period(source_text: str, translation_text: str) -> str:
    translation = str(translation_text or "")
    if not translation or _has_terminal_punctuation(source_text):
        return translation
    body, suffix = _split_text_tail(translation)
    if not body or body[-1] not in _TRAILING_REMOVABLE_PUNCT_CHARS:
        return translation
    if len(body) >= 2 and body[-2] in _TRAILING_REMOVABLE_PUNCT_CHARS:
        return translation
    return body[:-1] + suffix


def _convert_zh_script(text: str, mode: str) -> str:
    if not text:
        return text
    converter = _OPENCC_CACHE.get(mode)
    if converter is None:
        try:
            import opencc  # type: ignore

            converter = opencc.OpenCC(mode)
            _OPENCC_CACHE[mode] = converter
        except Exception:
            return text
    try:
        return converter.convert(text)
    except Exception:
        return text


def _load_postprocess_flags() -> tuple[bool, bool, bool]:
    """Read (remove_trailing_period, convert_to_simplified, convert_to_traditional) from config.json."""
    try:
        from cli_anything.manga_translator.utils.manga_backend import find_repo_root

        repo_root = find_repo_root()
        cfg_path = repo_root / "config" / "config.json"
        if not cfg_path.is_file():
            cfg_path = repo_root / "config" / "config-example.json"
        if cfg_path.is_file():
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            tr = data.get("translator") if isinstance(data, dict) else {}
            if isinstance(tr, dict):
                return (
                    bool(tr.get("remove_trailing_period", False)),
                    bool(tr.get("convert_to_simplified", False)),
                    bool(tr.get("convert_to_traditional", False)),
                )
    except Exception:
        pass
    return (False, False, False)


def clean_translation_text(
    source_text: str,
    translation_text: str,
    *,
    remove_trailing_period: bool = False,
    convert_to_simplified: bool = False,
    convert_to_traditional: bool = False,
) -> str:
    """Apply configured post-translation cleanup (t2s/s2t and trailing period removal)."""
    result = str(translation_text or "")
    if convert_to_simplified and not convert_to_traditional:
        result = _convert_zh_script(result, "t2s")
    elif convert_to_traditional:
        result = _convert_zh_script(result, "s2t")
    if remove_trailing_period:
        result = _remove_trailing_period(source_text, result)
    return result


def is_punctuation_only(text: str) -> bool:
    """Return True if ``text`` has no lexical letters (CJK, Kana, Hangul, Latin, etc.).

    Whitespace, digits, punctuation, symbols, and prolonged sound marks alone
    (e.g. ``…``, ``！？``, ``♡``, ``——``, ``...``, ``01``, ``♪``, ``★``, ``!?``, ``・``)
    return True and are candidates for passthrough.
    """
    stripped = str(text or "").strip()
    if not stripped:
        return True
    for ch in stripped:
        if unicodedata.category(ch) in _LEXICAL_CATEGORIES:
            return False
    return True


def _normalize_source_text(text: str) -> str:
    """Normalize line endings and outer whitespace for cross-page deduplication."""
    return str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def escape_tsv_field(text: str) -> str:
    """Escape multiline text and tabs so every TSV row stays strictly single-line."""
    normalized = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    return normalized.replace("\t", " ").replace("\n", "\\n")


def unescape_tsv_field(text: str) -> str:
    """Restore literal ``\\n`` escapes back into newline characters."""
    return str(text or "").replace("\\n", "\n")


def format_compact_tsv(
    dedup_texts: dict[str, str],
    page_entries: dict[int, list[tuple[int, str]]],
    *,
    dedup_line_counts: Optional[dict[str, int]] = None,
    page_line_counts: Optional[dict[int, dict[int, int]]] = None,
) -> str:
    """Format deduplicated entries and per-page rows into Compact TSV text.

    When ``dedup_line_counts`` or ``page_line_counts`` is provided, emits an
    ``L<n>`` column indicating ``original_region_count`` for semantic ``[BR]``
    line-break guidance.
    """
    use_lines = dedup_line_counts is not None or page_line_counts is not None
    lines: list[str] = []
    if dedup_texts:
        lines.append("#D")
        for did, text in dedup_texts.items():
            if use_lines:
                lc = max(1, int((dedup_line_counts or {}).get(did, 1)))
                lines.append(f"{did}\tL{lc}\t{escape_tsv_field(text)}")
            else:
                lines.append(f"{did}\t{escape_tsv_field(text)}")
    for page_idx in sorted(page_entries.keys()):
        rows = page_entries[page_idx]
        if not rows:
            continue
        lines.append(f"#P{page_idx}")
        p_counts = (page_line_counts or {}).get(page_idx) or {}
        for region_id, text in rows:
            if use_lines:
                lc = max(1, int(p_counts.get(region_id, 1)))
                lines.append(f"{region_id}\tL{lc}\t{escape_tsv_field(text)}")
            else:
                lines.append(f"{region_id}\t{escape_tsv_field(text)}")
    return "\n".join(lines)
