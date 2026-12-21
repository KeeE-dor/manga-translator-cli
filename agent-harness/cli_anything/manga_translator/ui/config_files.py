"""Config files."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import yaml
from cli_anything.manga_translator.infra.paths import find_repo_root

_FONT_SCAN_CACHE: dict[tuple[str, int], list[dict[str, str]]] = {}
_AUX_FILE_SPECS: dict[str, tuple[str, bool]] = {
    "filter_list.json": ("过滤词列表（contains / exact）", True),
    "custom_api_params.json": ("自定义 API 附加参数", True),
    "translation_template.json": ("翻译提示模板文本", False),
}


def _read_font_family_name(font_path: Path) -> str:
    """Fast-read primary font family name via fontTools (falls back to file stem)."""
    try:
        from fontTools.ttLib import TTFont

        kw = {"fontNumber": 0} if font_path.suffix.lower() == ".ttc" else {}
        with TTFont(str(font_path), lazy=True, **kw) as tf:
            name_tbl = tf["name"]
            # Prefer Windows Unicode family name (nameID=1), then any nameID=1
            preferred = name_tbl.getName(1, 3, 1, 0x0804) or name_tbl.getName(1, 3, 1, 0x0409)
            if preferred:
                val = preferred.toUnicode().strip()
                if val:
                    return val
            for rec in name_tbl.names:
                if rec.nameID == 1:
                    try:
                        val = rec.toUnicode().strip()
                        if val:
                            return val
                    except Exception:
                        continue
    except Exception:
        pass
    return font_path.stem


def scan_local_fonts(repo_root: Optional[Path] = None) -> list[dict[str, str]]:
    """Scan ``<repo_root>/fonts/`` for font files and return unique family entries."""
    root = repo_root if repo_root is not None else find_repo_root()
    fonts_dir = root / "fonts"
    if not fonts_dir.is_dir():
        return []
    files = sorted(
        p for p in fonts_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".ttf", ".otf", ".ttc"}
    )
    cache_key = (str(fonts_dir.resolve()), len(files))
    cached = _FONT_SCAN_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)
    seen: dict[str, str] = {}
    for fpath in files:
        fam = _read_font_family_name(fpath)
        if fam not in seen:
            seen[fam] = fpath.name
    rows = [{"family": fam, "file": fname} for fam, fname in sorted(seen.items(), key=lambda x: x[0].lower())]
    _FONT_SCAN_CACHE[cache_key] = rows
    return list(rows)


def load_aux_files(repo_root: Optional[Path] = None) -> dict[str, dict[str, Any]]:
    """Load auxiliary config files under ``<repo_root>/config/``."""
    root = repo_root if repo_root is not None else find_repo_root()
    cfg_dir = root / "config"
    out: dict[str, dict[str, Any]] = {}
    for fname, (desc, is_json) in _AUX_FILE_SPECS.items():
        fpath = cfg_dir / fname
        content = fpath.read_text(encoding="utf-8") if fpath.is_file() else ("{}\n" if is_json else "")
        out[fname] = {
            "name": fname,
            "path": str(fpath),
            "description": desc,
            "is_json": is_json,
            "content": content,
        }
    return out


def save_aux_file(name: str, content: str, repo_root: Optional[Path] = None) -> Path:
    """Validate and atomically write an auxiliary config file under ``<repo_root>/config/``."""
    if name not in _AUX_FILE_SPECS:
        raise ValueError(f"Unsupported aux config file: {name!r}")
    _desc, is_json = _AUX_FILE_SPECS[name]
    text = str(content or "")
    if is_json:
        try:
            parsed = json.loads(text)
        except Exception as exc:
            raise ValueError(f"{name} 不是合法 JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"{name} 根节点必须是 JSON 对象")
        text = json.dumps(parsed, ensure_ascii=False, indent=2) + "\n"
    root = repo_root if repo_root is not None else find_repo_root()
    target = root / "config" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(target)
    return target


def _safe_glossary_filename(name: str) -> str:
    clean = Path(str(name or "").strip()).name
    if not clean or clean in {".", ".."}:
        raise ValueError("术语表文件名不能为空")
    if not clean.lower().endswith((".yaml", ".yml")):
        clean += ".yaml"
    if not re.match(r"^[\w.\-\u4e00-\u9fff()\[\] ]+$", clean):
        raise ValueError(f"术语表文件名包含非法字符: {clean!r}")
    return clean


def load_ui_glossaries(repo_root: Optional[Path] = None) -> list[dict[str, str]]:
    """List YAML glossary files under ``<repo_root>/dict/glossaries/``."""
    root = repo_root if repo_root is not None else find_repo_root()
    gdir = root / "dict" / "glossaries"
    if not gdir.is_dir():
        return []
    rows: list[dict[str, str]] = []
    for p in sorted(gdir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".yaml", ".yml"}:
            try:
                content = p.read_text(encoding="utf-8")
            except Exception:
                content = ""
            rows.append({"name": p.name, "path": str(p), "content": content})
    return rows


def save_ui_glossary(name: str, content: str, repo_root: Optional[Path] = None) -> Path:
    """Validate YAML syntax and save ``<repo_root>/dict/glossaries/<name>``."""
    fname = _safe_glossary_filename(name)
    text = str(content or "")
    try:
        yaml.safe_load(text)
    except Exception as exc:
        raise ValueError(f"YAML 语法错误: {exc}") from exc
    root = repo_root if repo_root is not None else find_repo_root()
    target = root / "dict" / "glossaries" / fname
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def delete_ui_glossary(name: str, repo_root: Optional[Path] = None) -> bool:
    """Delete a glossary YAML file under ``<repo_root>/dict/glossaries/``."""
    fname = _safe_glossary_filename(name)
    root = repo_root if repo_root is not None else find_repo_root()
    target = root / "dict" / "glossaries" / fname
    if target.is_file():
        target.unlink()
        return True
    return False


def _empty_rules_doc() -> dict[str, list[dict[str, Any]]]:
    return {"common": [], "horizontal": [], "vertical": []}


def _normalize_rules_doc(raw: Any) -> dict[str, list[dict[str, Any]]]:
    out = _empty_rules_doc()
    if not isinstance(raw, dict):
        return out
    for key in ("common", "horizontal", "vertical"):
        items = raw.get(key)
        if isinstance(items, list):
            out[key] = [dict(item) for item in items if isinstance(item, dict)]
    return out


def load_ui_rules(repo_root: Optional[Path] = None) -> dict[str, Any]:
    """Load ``config/text_replacements.yaml`` and ``config/rich_text_rules.yaml``."""
    root = repo_root if repo_root is not None else find_repo_root()
    cfg_dir = root / "config"
    result: dict[str, Any] = {}
    for kind, fname in (
        ("text_replacements", "text_replacements.yaml"),
        ("rich_text_rules", "rich_text_rules.yaml"),
    ):
        fpath = cfg_dir / fname
        loaded: Any = None
        if fpath.is_file():
            try:
                loaded = yaml.safe_load(fpath.read_text(encoding="utf-8"))
            except Exception:
                loaded = None
        result[kind] = {
            "path": str(fpath),
            "data": _normalize_rules_doc(loaded),
        }
    return result


def save_ui_rules(
    kind: str,
    data: dict[str, Any],
    repo_root: Optional[Path] = None,
) -> Path:
    """Validate and atomically write ``text_replacements.yaml`` or ``rich_text_rules.yaml``."""
    if kind not in {"text_replacements", "rich_text_rules"}:
        raise ValueError(f"Unsupported rules kind: {kind!r}")
    if not isinstance(data, dict):
        raise ValueError("规则数据必须是对象")
    normalized = _normalize_rules_doc(data)
    for group_name, items in normalized.items():
        for idx, rule in enumerate(items):
            pattern = str(rule.get("pattern") or "")
            if rule.get("regex") and pattern:
                try:
                    re.compile(pattern)
                except re.error as exc:
                    raise ValueError(f"{group_name}[{idx}] 正则表达式无效 ({pattern!r}): {exc}") from exc
    root = repo_root if repo_root is not None else find_repo_root()
    fname = "text_replacements.yaml" if kind == "text_replacements" else "rich_text_rules.yaml"
    target = root / "config" / fname
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".yaml.tmp")
    tmp.write_text(
        yaml.safe_dump(normalized, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    tmp.replace(target)
    if kind == "rich_text_rules":
        try:
            from manga_translator.rendering.rich_text_rules import (
                invalidate_rich_text_rules_cache,
            )

            invalidate_rich_text_rules_cache()
        except Exception:
            pass
    return target
