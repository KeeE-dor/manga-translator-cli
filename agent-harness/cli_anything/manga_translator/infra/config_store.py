"""Unified CLI preferences and engine parameter configuration store."""

from __future__ import annotations

import json
import re
import sys
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union, get_args, get_origin

from pydantic import BaseModel
from pydantic.fields import FieldInfo

from cli_anything.manga_translator.infra.paths import deep_merge_dict, find_repo_root

# ---------------------------------------------------------------------------
# Callback registry (avoids config_store <-> run_logger circular imports)
# ---------------------------------------------------------------------------

_CONFIG_SAVE_HOOKS: list[Callable[[], None]] = []


def register_config_save_hook(callback: Callable[[], None]) -> None:
    """Register a no-arg callback invoked after ``save_cli_config`` writes disk."""
    if callback not in _CONFIG_SAVE_HOOKS:
        _CONFIG_SAVE_HOOKS.append(callback)


# ---------------------------------------------------------------------------
# CLI preferences (config/config.json["agent_cli"] + legacy fallback)
# ---------------------------------------------------------------------------

CLI_CONFIG_FILENAME = "config.json"
CLI_CONFIG_EXAMPLE_FILENAME = "config-example.json"
LEGACY_CLI_CONFIG_FILENAME = "cli_config.json"
LEGACY_CLI_CONFIG_EXAMPLE_FILENAME = "cli_config.example.json"

# Keys that live solely in engine config sections (single source of truth).
# Any legacy duplicates inside agent_cli are stripped on load/save.
DEPRECATED_AGENT_CLI_KEYS: frozenset[str] = frozenset(
    {
        "self_translate",
        "target_lang",
        "semantic_linebreak",
        "extract_glossary",
        "overwrite",
        "context_size",
    }
)

DEFAULT_CLI_CONFIG: dict[str, Any] = {
    "engine": "mtu",
    "via": "agent",
    "concurrent": True,
    "prompt_file": None,
    "batch_pages": 5,
    "batch_regions": 150,
    "max_retries": 3,
    "prompt_refresh_every": 30,
    "skip_on_refusal": True,
    "multimodal": False,
    "multimodal_max_size": 1280,
    "delete_old_chat": True,
    "glossary": None,
    "save_glossary": False,
    "save_glossary_name": None,
    "preset": "chinese_png",
    "inpaint": True,
    "render": True,
    "port": 3006,
    "cdp_port": 9333,
    "cdp_site": "auto",
    "cdp_url": None,
    "mention": "Gemlatch",
    "web_model": None,
    "ui_mode": None,
    "gemlatch_bin": None,
    "timeout_sec": 3600,
    "gemlatch_timeout_sec": 600,
    "daemon_idle_timeout": 600,
    "api_provider": None,
    "api_model": None,
    "api_base": None,
    "log_detail": "full",
    "log_readable": True,
    "koharu_mcp_url": "http://127.0.0.1:7878/mcp",
    "koharu_mode": "bridge",
    "koharu_bridge_port": 18787,
    "koharu_bin": None,
    "koharu_auto_launch": True,
    "roundtrip_detector": "auto",
}

GEMLATCH_ONLY_OPTIONS = frozenset(
    {
        "port",
        "cdp_port",
        "mention",
        "web_model",
        "ui_mode",
        "gemlatch_bin",
        "delete_old_chat",
        "gemlatch_timeout_sec",
    }
)


def get_cli_config_paths(repo_root: Optional[Path] = None) -> tuple[Path, Path]:
    """Return ``(user_config_path, example_config_path)`` under ``<repo_root>/config/``."""
    root = repo_root if repo_root is not None else find_repo_root()
    cfg_dir = root / "config"
    return cfg_dir / CLI_CONFIG_FILENAME, cfg_dir / CLI_CONFIG_EXAMPLE_FILENAME


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            return loaded
    except Exception:
        pass
    return {}


def load_cli_config(repo_root: Optional[Path] = None) -> dict[str, Any]:
    """Load merged CLI config: DEFAULT_CLI_CONFIG <- config-example.json["agent_cli"] <- legacy cli_config.* <- config.json["agent_cli"]."""
    merged = dict(DEFAULT_CLI_CONFIG)
    try:
        user_path, example_path = get_cli_config_paths(repo_root)
    except Exception:
        return merged

    cfg_dir = user_path.parent
    example_data = _read_json_dict(example_path)
    if isinstance(example_data.get("agent_cli"), dict):
        merged.update(example_data["agent_cli"])

    legacy_example = _read_json_dict(cfg_dir / LEGACY_CLI_CONFIG_EXAMPLE_FILENAME)
    if legacy_example:
        merged.update(legacy_example)

    legacy_user = _read_json_dict(cfg_dir / LEGACY_CLI_CONFIG_FILENAME)
    if legacy_user:
        merged.update(legacy_user)

    user_data = _read_json_dict(user_path)
    if isinstance(user_data.get("agent_cli"), dict):
        merged.update(user_data["agent_cli"])
    for deprecated in DEPRECATED_AGENT_CLI_KEYS:
        merged.pop(deprecated, None)
    return merged


def save_cli_config(config_data: dict[str, Any], repo_root: Optional[Path] = None) -> Path:
    """Atomically write user CLI preferences into config/config.json["agent_cli"]."""
    user_path, example_path = get_cli_config_paths(repo_root)
    user_path.parent.mkdir(parents=True, exist_ok=True)
    full_cfg = _read_json_dict(user_path)
    if not full_cfg:
        full_cfg = _read_json_dict(example_path)
    cleaned = dict(config_data)
    for deprecated in DEPRECATED_AGENT_CLI_KEYS:
        cleaned.pop(deprecated, None)
    full_cfg["agent_cli"] = cleaned
    tmp_path = user_path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(full_cfg, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(user_path)
    for hook in list(_CONFIG_SAVE_HOOKS):
        try:
            hook()
        except Exception:
            pass
    return user_path


def validate_cli_mode_exclusivity(
    *,
    via: str,
    self_translate: bool,
    via_from_cli: bool,
    self_translate_from_cli: bool,
    explicit_gemlatch_opts: Optional[list[str]] = None,
    allowed_modes: tuple[str, ...] = ("gemlatch", "cdp", "agent", "api", "cmd", "builtin", "manual"),
) -> tuple[str, bool]:
    """Resolve effective ``(via, self_translate)`` while enforcing strict mutual exclusion.

    Raises:
        ValueError: When Agent self-translation and GemLatch outsourcing are requested together.
    """
    norm_via = str(via or "gemlatch").strip().lower()
    if norm_via not in allowed_modes:
        raise ValueError(
            f"Unsupported --via mode '{via}'. Expected agent, gemlatch, cdp, api, cmd, or builtin."
        )
    explicit_gl = list(explicit_gemlatch_opts or [])

    if norm_via in {"api", "cdp"}:
        mode_label = "Direct API mode (--via api)" if norm_via == "api" else "Direct CDP mode (--via cdp)"
        if self_translate and (self_translate_from_cli or not via_from_cli):
            raise ValueError(
                f"--self-translate / self_translate=true cannot be combined with --via {norm_via}; {mode_label} and Agent self-translation are mutually exclusive."
            )
        if norm_via == "api" and explicit_gl:
            flags = ", ".join(f"--{k.replace('_', '-')}" for k in sorted(explicit_gl))
            raise ValueError(
                f"Direct API mode (--via api) is mutually exclusive with GemLatch-only option(s): {flags}."
            )
        return norm_via, False

    # Both flags explicitly passed on the command line in conflict
    if via_from_cli and self_translate_from_cli:
        if self_translate and norm_via != "agent":
            raise ValueError(
                f"--self-translate cannot be combined with --via {norm_via}; "
                "Agent self-translation and GemLatch outsourcing are mutually exclusive."
            )
        if not self_translate and norm_via == "agent":
            raise ValueError(
                "--no-self-translate cannot be combined with --via agent."
            )

    # Single CLI flag overrides config file cleanly
    if self_translate_from_cli and not via_from_cli:
        if self_translate:
            norm_via = "agent"
        elif norm_via == "agent":
            norm_via = "gemlatch"
    elif via_from_cli and not self_translate_from_cli:
        self_translate = norm_via == "agent"
    else:
        # Both came from config file: enforce consistency
        if self_translate and norm_via != "agent":
            raise ValueError(
                f"Invalid CLI config: 'via': '{norm_via}' and 'self_translate': true are mutually exclusive. "
                "Set either via='agent' + self_translate=true, or via='gemlatch' + self_translate=false."
            )
        if norm_via == "agent":
            self_translate = True

    if norm_via == "agent" and explicit_gl:
        flags = ", ".join(f"--{k.replace('_', '-')}" for k in sorted(explicit_gl))
        raise ValueError(
            f"Agent self-translation mode (--via agent / --self-translate) is mutually exclusive "
            f"with GemLatch-only option(s): {flags}."
        )

    return norm_via, bool(self_translate)


# ---------------------------------------------------------------------------
# Engine parameter introspection, CLI override parsing & config/config.json
# ---------------------------------------------------------------------------

def _import_engine_config() -> tuple[Any, Any]:
    """Lazily import ``manga_translator.config`` so lightweight CLI commands never pull heavy deps."""
    repo_root = find_repo_root()
    repo_str = str(repo_root)
    if sys.path[:1] != [repo_str]:
        if repo_str in sys.path:
            sys.path.remove(repo_str)
        sys.path.insert(0, repo_str)
    existing = sys.modules.get("manga_translator")
    if existing is not None:
        mod_file = str(getattr(existing, "__file__", "") or "")
        expected_pkg = str((repo_root / "manga_translator").resolve())
        if mod_file and not str(Path(mod_file).resolve()).startswith(expected_pkg):
            sys.modules.pop("manga_translator", None)
    try:
        from manga_translator.config import Config, VALID_LAYOUT_MODES

        return Config, VALID_LAYOUT_MODES
    except ImportError as exc:
        raise RuntimeError(
            "Engine configuration schema requires manga_translator dependencies "
            f"(missing: {exc.name or exc})."
        ) from exc


SECTIONS: tuple[str, ...] = (
    "detector",
    "ocr",
    "inpainter",
    "render",
    "translator",
    "upscale",
    "colorizer",
    "cli",
)

ROOT_SCALAR_FIELDS: tuple[str, ...] = (
    "force_simple_sort",
    "kernel_size",
    "mask_dilation_offset",
    "use_custom_api_params",
)


def _unwrap_optional(tp: Any) -> tuple[Any, bool]:
    origin = get_origin(tp)
    if origin is Union:
        args = [a for a in get_args(tp) if a is not type(None)]
        has_none = len(args) != len(get_args(tp))
        if len(args) == 1:
            return args[0], has_none
        return tp, has_none
    return tp, False


def _type_label(tp: Any) -> str:
    inner, is_opt = _unwrap_optional(tp)
    if isinstance(inner, type) and issubclass(inner, Enum):
        label = f"enum({inner.__name__})"
    elif inner is bool:
        label = "bool"
    elif inner is int:
        label = "int"
    elif inner is float:
        label = "float"
    elif inner is str:
        label = "str"
    else:
        label = str(inner)
    return f"Optional[{label}]" if is_opt else label


def _choices_for_field(section: Optional[str], name: str, tp: Any) -> Optional[list[str]]:
    if section == "render" and name == "layout_mode":
        _cfg_cls, valid_layout_modes = _import_engine_config()
        return sorted(valid_layout_modes)
    inner, _ = _unwrap_optional(tp)
    if isinstance(inner, type) and issubclass(inner, Enum):
        seen: list[str] = []
        for member in inner:
            val = str(member.value)
            if val not in seen:
                seen.append(val)
        return seen
    return None


def _coerce_scalar(raw: str, tp: Any) -> Any:
    text = raw.strip()
    if text.lower() in {"none", "null", ""}:
        return None
    inner, _ = _unwrap_optional(tp)

    if isinstance(inner, type) and issubclass(inner, Enum):
        for member in inner:
            if text == str(member.value) or text.lower() == str(member.value).lower():
                return member.value
        upper = text.upper()
        if upper in inner.__members__:
            return inner[upper].value
        try:
            return inner(text).value
        except Exception as exc:
            valid = [str(m.value) for m in inner]
            raise ValueError(f"Invalid value {raw!r} for {inner.__name__}. Valid choices: {valid}") from exc

    if inner is bool:
        low = text.lower()
        if low in {"1", "true", "yes", "on"}:
            return True
        if low in {"0", "false", "no", "off"}:
            return False
        raise ValueError(f"Invalid boolean value: {raw!r}")

    if inner is int:
        try:
            return int(text)
        except ValueError as exc:
            raise ValueError(f"Invalid integer value: {raw!r}") from exc

    if inner is float:
        try:
            return float(text)
        except ValueError as exc:
            raise ValueError(f"Invalid float value: {raw!r}") from exc

    if get_origin(inner) is Union:
        for arg in get_args(inner):
            if arg is type(None):
                continue
            try:
                return _coerce_scalar(text, arg)
            except ValueError:
                continue
        return text

    if text.startswith("{") or text.startswith("["):
        try:
            return json.loads(text)
        except Exception:
            pass
    return text


def _field_type_map() -> dict[str, tuple[str, Any, FieldInfo]]:
    config_cls, _ = _import_engine_config()
    mapping: dict[str, tuple[str, Any, FieldInfo]] = {}
    for name, finfo in config_cls.model_fields.items():
        if name in ROOT_SCALAR_FIELDS:
            mapping[name] = ("root", finfo.annotation, finfo)
        elif name in SECTIONS:
            sub_cls = _unwrap_optional(finfo.annotation)[0]
            if isinstance(sub_cls, type) and issubclass(sub_cls, BaseModel):
                for fname, sub_finfo in sub_cls.model_fields.items():
                    mapping[f"{name}.{fname}"] = (name, sub_finfo.annotation, sub_finfo)
    return mapping


def parse_set_override(expr: str) -> tuple[str, Any]:
    """Parse ``section.key=value`` (or root ``key=value``) into ``(dotted_key, coerced_value)``."""
    if not isinstance(expr, str) or "=" not in expr:
        raise ValueError(f"Invalid --set expression {expr!r}. Expected 'section.key=value' or 'key=value'.")
    key_part, raw_val = expr.split("=", 1)
    key = key_part.strip()
    if not key or not re.match(r"^[A-Za-z0-9_.-]+$", key):
        raise ValueError(f"Invalid parameter key in --set expression: {expr!r}")

    field_map = _field_type_map()
    if key in field_map:
        _sec, tp, _finfo = field_map[key]
        return key, _coerce_scalar(raw_val, tp)

    text = raw_val.strip()
    if text.lower() in {"true", "false"}:
        return key, text.lower() == "true"
    if text.lower() in {"none", "null"}:
        return key, None
    try:
        return key, int(text)
    except ValueError:
        pass
    try:
        return key, float(text)
    except ValueError:
        pass
    return key, raw_val


def _set_nested(target: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = [p for p in dotted_key.split(".") if p]
    if not parts:
        return
    cur = target
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def build_engine_overrides(
    flag_values: dict[str, Any],
    set_exprs: Sequence[str] = (),
) -> dict[str, Any]:
    """Build nested config_overrides dict from non-None CLI flags and ``--set`` expressions."""
    overrides: dict[str, Any] = {}
    for dotted_key, val in (flag_values or {}).items():
        if val is None:
            continue
        _set_nested(overrides, str(dotted_key), val)
    for expr in set_exprs or ():
        key, val = parse_set_override(str(expr))
        _set_nested(overrides, key, val)
    return overrides


def validate_engine_overrides(overrides: dict[str, Any]) -> dict[str, Any]:
    """Validate overrides against Pydantic ``Config``; raise ``ValueError`` on invalid keys/values."""
    if not isinstance(overrides, dict):
        raise ValueError("Engine overrides must be a dictionary.")
    if not overrides:
        return {}

    allowed_top = set(SECTIONS) | set(ROOT_SCALAR_FIELDS)
    for k in overrides:
        if k not in allowed_top:
            raise ValueError(f"Unknown config section or root parameter: {k!r}")

    config_cls, _ = _import_engine_config()
    for sec in SECTIONS:
        if sec in overrides:
            sec_val = overrides[sec]
            if not isinstance(sec_val, dict):
                raise ValueError(f"Config section {sec!r} must be a dict, got {type(sec_val).__name__}")
            sub_cls = _unwrap_optional(config_cls.model_fields[sec].annotation)[0]
            allowed_fields = set(sub_cls.model_fields.keys())
            unknown = sorted(set(sec_val.keys()) - allowed_fields)
            if unknown:
                raise ValueError(f"Unknown parameter(s) in section {sec!r}: {', '.join(unknown)}")

    base = config_cls().model_dump(mode="python")
    merged = deep_merge_dict(base, overrides)
    try:
        validated = config_cls.model_validate(merged)
    except Exception as exc:
        raise ValueError(f"Invalid engine config overrides: {exc}") from exc

    validated_dump = validated.model_dump(mode="json")
    result: dict[str, Any] = {}
    for k, v in overrides.items():
        if k in ROOT_SCALAR_FIELDS:
            result[k] = validated_dump[k]
        elif isinstance(v, dict):
            sec_out: dict[str, Any] = {}
            for fk in v:
                sec_out[fk] = validated_dump[k][fk]
            result[k] = sec_out
    return result


def _resolve_config_paths(repo_root: Optional[Path] = None) -> tuple[Path, Path]:
    root = Path(repo_root).resolve() if repo_root is not None else find_repo_root()
    cfg_path = root / "config" / "config.json"
    example_path = root / "config" / "config-example.json"
    return cfg_path, example_path


def _strip_agent_cli(data: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in data.items() if k != "agent_cli"}


def load_engine_config(repo_root: Optional[Path] = None) -> dict[str, Any]:
    """Load ``config/config.json`` engine sections (excluding ``agent_cli``)."""
    cfg_path, example_path = _resolve_config_paths(repo_root)
    for candidate in (cfg_path, example_path):
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return _strip_agent_cli(data)
            except Exception:
                pass
    config_cls, _ = _import_engine_config()
    return config_cls().model_dump(mode="json")


def save_engine_config(data: dict[str, Any], repo_root: Optional[Path] = None) -> Path:
    """Validate and persist engine config to ``config/config.json`` while preserving ``agent_cli``."""
    cfg_path, _example_path = _resolve_config_paths(repo_root)
    existing_agent_cli: Optional[Any] = None
    if cfg_path.is_file():
        try:
            existing_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(existing_raw, dict) and "agent_cli" in existing_raw:
                existing_agent_cli = existing_raw["agent_cli"]
        except Exception:
            pass
    config_cls, _ = _import_engine_config()
    cleaned_data = _strip_agent_cli(data or {})
    base = config_cls().model_dump(mode="python")
    merged = deep_merge_dict(base, cleaned_data)
    try:
        validated = config_cls.model_validate(merged)
    except Exception as exc:
        raise ValueError(f"Invalid engine config: {exc}") from exc
    out_payload = validated.model_dump(mode="json")
    if existing_agent_cli is not None:
        out_payload["agent_cli"] = existing_agent_cli
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        json.dumps(out_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return cfg_path


def set_engine_param(dotted_key: str, raw_value: str, repo_root: Optional[Path] = None) -> dict[str, Any]:
    """Set a single ``section.key`` (or root key) in ``config/config.json`` and return updated dict."""
    key, coerced = parse_set_override(f"{dotted_key}={raw_value}")
    patch: dict[str, Any] = {}
    _set_nested(patch, key, coerced)
    validated_patch = validate_engine_overrides(patch)
    current = load_engine_config(repo_root)
    merged = deep_merge_dict(current, validated_patch)
    save_engine_config(merged, repo_root)
    return load_engine_config(repo_root)


def reset_engine_config(repo_root: Optional[Path] = None) -> Path:
    """Reset ``config/config.json`` engine sections from ``config/config-example.json`` while preserving ``agent_cli``."""
    cfg_path, example_path = _resolve_config_paths(repo_root)
    existing_agent_cli: Optional[Any] = None
    if cfg_path.is_file():
        try:
            existing_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(existing_raw, dict) and "agent_cli" in existing_raw:
                existing_agent_cli = existing_raw["agent_cli"]
        except Exception:
            pass
    config_cls, _ = _import_engine_config()
    example_agent_cli: Optional[Any] = None
    engine_data: dict[str, Any] = config_cls().model_dump(mode="json")
    if example_path.is_file():
        loaded = json.loads(example_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            if "agent_cli" in loaded:
                example_agent_cli = loaded["agent_cli"]
            engine_data = _strip_agent_cli(loaded)
    saved_path = save_engine_config(engine_data, repo_root)
    if existing_agent_cli is None and example_agent_cli is not None:
        current_full = json.loads(saved_path.read_text(encoding="utf-8"))
        current_full["agent_cli"] = example_agent_cli
        saved_path.write_text(
            json.dumps(current_full, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return saved_path


def list_engine_params(
    section: Optional[str] = None,
    repo_root: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Return metadata for all Config parameters (optionally filtered by section)."""
    config_cls, _ = _import_engine_config()
    defaults = config_cls().model_dump(mode="json")
    current = load_engine_config(repo_root)
    rows: list[dict[str, Any]] = []

    target_sections = [section] if section and section != "root" else list(SECTIONS)
    if section is None or section == "root":
        for name in ROOT_SCALAR_FIELDS:
            finfo = config_cls.model_fields[name]
            rows.append(
                {
                    "name": name,
                    "section": "root",
                    "type": _type_label(finfo.annotation),
                    "choices": _choices_for_field(None, name, finfo.annotation),
                    "default": defaults.get(name),
                    "current_value": current.get(name, defaults.get(name)),
                    "description": str(finfo.description or ""),
                }
            )

    for sec in target_sections:
        if sec not in config_cls.model_fields:
            continue
        sub_cls = _unwrap_optional(config_cls.model_fields[sec].annotation)[0]
        if not (isinstance(sub_cls, type) and issubclass(sub_cls, BaseModel)):
            continue
        sec_defaults = defaults.get(sec) or {}
        sec_current = current.get(sec) if isinstance(current.get(sec), dict) else {}
        for fname, finfo in sub_cls.model_fields.items():
            rows.append(
                {
                    "name": f"{sec}.{fname}",
                    "section": sec,
                    "type": _type_label(finfo.annotation),
                    "choices": _choices_for_field(sec, fname, finfo.annotation),
                    "default": sec_defaults.get(fname),
                    "current_value": sec_current.get(fname, sec_defaults.get(fname)),
                    "description": str(finfo.description or ""),
                }
            )

    return rows


# ---------------------------------------------------------------------------
# Reusable Click options for first-class engine parameters + --set
# ---------------------------------------------------------------------------

# Maps Click kwarg name -> dotted Config path
ENGINE_FLAG_MAP: dict[str, str] = {
    # Detector
    "eng_detector": "detector.detector",
    "eng_detection_size": "detector.detection_size",
    "eng_text_threshold": "detector.text_threshold",
    "eng_box_threshold": "detector.box_threshold",
    "eng_unclip_ratio": "detector.unclip_ratio",
    "eng_min_box_area_ratio": "detector.min_box_area_ratio",
    "eng_use_yolo_obb": "detector.use_yolo_obb",
    "eng_use_sfx_filter": "detector.use_sfx_filter",
    "eng_yolo_obb_conf": "detector.yolo_obb_conf",
    # OCR
    "eng_ocr": "ocr.ocr",
    "eng_use_hybrid_ocr": "ocr.use_hybrid_ocr",
    "eng_secondary_ocr": "ocr.secondary_ocr",
    "eng_min_text_length": "ocr.min_text_length",
    "eng_ignore_bubble": "ocr.ignore_bubble",
    "eng_use_model_bubble_filter": "ocr.use_model_bubble_filter",
    "eng_merge_gamma": "ocr.merge_gamma",
    "eng_merge_sigma": "ocr.merge_sigma",
    # Mask & Inpainter
    "eng_inpainter": "inpainter.inpainter",
    "eng_inpainting_size": "inpainter.inpainting_size",
    "eng_inpainting_precision": "inpainter.inpainting_precision",
    "eng_mask_dilation_offset": "mask_dilation_offset",
    "eng_kernel_size": "kernel_size",
    "eng_per_block_inpainting": "inpainter.per_block_inpainting",
    "eng_solid_fill_pure_bubbles": "inpainter.solid_fill_pure_bubbles",
    "eng_force_use_torch_inpainting": "inpainter.force_use_torch_inpainting",
    "eng_blur_radius": "inpainter.blur_radius",
    # Render
    "eng_renderer": "render.renderer",
    "eng_layout_mode": "render.layout_mode",
    "eng_alignment": "render.alignment",
    "eng_direction": "render.direction",
    "eng_font_family": "render.font_family",
    "eng_font_color": "render.font_color",
    "eng_font_size": "render.font_size",
    "eng_font_size_offset": "render.font_size_offset",
    "eng_font_size_minimum": "render.font_size_minimum",
    "eng_max_font_size": "render.max_font_size",
    "eng_font_scale_ratio": "render.font_scale_ratio",
    "eng_line_spacing": "render.line_spacing",
    "eng_letter_spacing": "render.letter_spacing",
    "eng_stroke_width": "render.stroke_width",
    "eng_disable_font_border": "render.disable_font_border",
    "eng_center_text_in_bubble": "render.center_text_in_bubble",
    "eng_optimize_line_breaks": "render.optimize_line_breaks",
    "eng_remove_linebreak_punctuation": "render.remove_linebreak_punctuation",
    "eng_strict_smart_scaling": "render.strict_smart_scaling",
    "eng_rtl": "render.rtl",
    "eng_uppercase": "render.uppercase",
    "eng_lowercase": "render.lowercase",
    # Post-processing & Hardware
    "eng_keep_lang": "translator.keep_lang",
    "eng_skip_lang": "translator.skip_lang",
    "eng_no_text_lang_skip": "translator.no_text_lang_skip",
    "eng_convert_to_traditional": "translator.convert_to_traditional",
    "eng_convert_to_simplified": "translator.convert_to_simplified",
    "eng_remove_trailing_period": "translator.remove_trailing_period",
    "eng_use_gpu": "cli.use_gpu",
    "eng_disable_onnx_gpu": "cli.disable_onnx_gpu",
    "eng_save_quality": "cli.save_quality",
    # Upscale & Colorize
    "eng_upscaler": "upscale.upscaler",
    "eng_upscale_ratio": "upscale.upscale_ratio",
    "eng_revert_upscaling": "upscale.revert_upscaling",
    "eng_colorizer": "colorizer.colorizer",
    "eng_colorization_size": "colorizer.colorization_size",
}


def add_engine_param_options(func):
    """Click decorator attaching first-class MTU engine options and repeatable ``--set``."""
    import click

    options = [
        # Universal --set
        click.option("--set", "eng_set_exprs", multiple=True, metavar="KEY=VALUE", help="Override any engine Config parameter (e.g. --set detector.yolo_obb_conf=0.35). Repeatable."),
        # Upscale & Colorize
        click.option("--colorization-size", "eng_colorization_size", type=int, default=None, help="Colorizer resolution (-1 for full image)."),
        click.option("--colorizer", "eng_colorizer", default=None, help="Colorizer model (none|mc2|openai_colorizer|gemini_colorizer)."),
        click.option("--revert-upscaling/--no-revert-upscaling", "eng_revert_upscaling", default=None, help="Downscale back to original size after upscaled translation."),
        click.option("--upscale-ratio", "eng_upscale_ratio", default=None, help="Upscale ratio (e.g. 2, 4, x2, x4)."),
        click.option("--upscaler", "eng_upscaler", default=None, help="Upscaler model (waifu2x|esrgan|4xultrasharp|realcugan|mangajanai)."),
        # Hardware & Post-processing
        click.option("--save-quality", "eng_save_quality", type=int, default=None, help="Output image save quality (1-100)."),
        click.option("--disable-onnx-gpu/--no-disable-onnx-gpu", "eng_disable_onnx_gpu", default=None, help="Force CPU execution provider for ONNX Runtime."),
        click.option("--use-gpu/--cpu", "eng_use_gpu", default=None, help="Use GPU (--use-gpu) or force CPU (--cpu) for vision models."),
        click.option("--remove-trailing-period/--no-remove-trailing-period", "eng_remove_trailing_period", default=None, help="Strip trailing period when source text has none."),
        click.option("--convert-to-simplified/--no-convert-to-simplified", "eng_convert_to_simplified", default=None, help="Convert Traditional Chinese to Simplified (OpenCC t2s)."),
        click.option("--convert-to-traditional/--no-convert-to-traditional", "eng_convert_to_traditional", default=None, help="Convert Simplified Chinese to Traditional (OpenCC s2twp)."),
        click.option("--no-text-lang-skip/--text-lang-skip", "eng_no_text_lang_skip", default=None, help="Do not skip regions already in target language."),
        click.option("--skip-lang", "eng_skip_lang", default=None, help="Comma-separated source languages to skip (e.g. JPN,ENG)."),
        click.option("--keep-lang", "eng_keep_lang", default=None, help="Keep only regions matching this source language ('none' to disable)."),
        # Render
        click.option("--lowercase/--no-lowercase", "eng_lowercase", default=None, help="Render text in lowercase."),
        click.option("--uppercase/--no-uppercase", "eng_uppercase", default=None, help="Render text in uppercase."),
        click.option("--rtl/--ltr", "eng_rtl", default=None, help="Right-to-left (--rtl) or left-to-right (--ltr) reading order."),
        click.option("--strict-smart-scaling/--no-strict-smart-scaling", "eng_strict_smart_scaling", default=None, help="Prevent text box expansion in smart_scaling mode."),
        click.option("--remove-linebreak-punctuation/--no-remove-linebreak-punctuation", "eng_remove_linebreak_punctuation", default=None, help="Strip punctuation adjacent to [BR] markers."),
        click.option("--optimize-line-breaks/--no-optimize-line-breaks", "eng_optimize_line_breaks", default=None, help="Auto-optimize line breaks for best font size."),
        click.option("--center-text-in-bubble/--no-center-text-in-bubble", "eng_center_text_in_bubble", default=None, help="Center text vertically inside speech bubbles."),
        click.option("--disable-font-border/--no-disable-font-border", "eng_disable_font_border", default=None, help="Disable font stroke/outline border."),
        click.option("--stroke-width", "eng_stroke_width", type=float, default=None, help="Font stroke width ratio relative to font size (default 0.07)."),
        click.option("--letter-spacing", "eng_letter_spacing", type=float, default=None, help="Letter spacing multiplier."),
        click.option("--line-spacing", "eng_line_spacing", type=float, default=None, help="Line spacing multiplier."),
        click.option("--font-scale-ratio", "eng_font_scale_ratio", type=float, default=None, help="Base font scale multiplier."),
        click.option("--max-font-size", "eng_max_font_size", type=int, default=None, help="Maximum font size (0 = unlimited)."),
        click.option("--font-size-minimum", "eng_font_size_minimum", type=int, default=None, help="Minimum base font size (-1 = disabled)."),
        click.option("--font-size-offset", "eng_font_size_offset", type=int, default=None, help="Additive offset to computed font size."),
        click.option("--font-size", "eng_font_size", type=int, default=None, help="Override automatic base font size."),
        click.option("--font-color", "eng_font_color", default=None, help="Override font hex color (e.g. FFFFFF or FFFFFF:000000)."),
        click.option("--font-family", "eng_font_family", default=None, help="Qt font family name for rendering."),
        click.option("--direction", "eng_direction", default=None, help="Text direction (auto|horizontal|vertical)."),
        click.option("--alignment", "eng_alignment", default=None, help="Text alignment (auto|left|center|right)."),
        click.option("--layout-mode", "eng_layout_mode", default=None, help="Render layout mode (smart_scaling|strict|balloon_fill)."),
        click.option("--renderer", "eng_renderer", default=None, help="Renderer backend (default|openai_renderer|gemini_renderer|none)."),
        # Mask & Inpainter
        click.option("--blur-radius", "eng_blur_radius", type=int, default=None, help="Blur radius for blur inpainter (0-200)."),
        click.option("--force-use-torch-inpainting/--no-force-use-torch-inpainting", "eng_force_use_torch_inpainting", default=None, help="Force PyTorch backend for inpainting instead of ONNX."),
        click.option("--solid-fill-pure-bubbles/--no-solid-fill-pure-bubbles", "eng_solid_fill_pure_bubbles", default=None, help="Solid-fill pure-color speech bubbles."),
        click.option("--per-block-inpainting/--no-per-block-inpainting", "eng_per_block_inpainting", default=None, help="Inpaint each isolated mask component in a 2x crop."),
        click.option("--kernel-size", "eng_kernel_size", type=int, default=None, help="Mask erasure convolution kernel size."),
        click.option("--mask-dilation-offset", "eng_mask_dilation_offset", type=int, default=None, help="Text mask dilation offset in pixels."),
        click.option("--inpainting-precision", "eng_inpainting_precision", default=None, help="Inpainting precision (fp32|fp16|bf16)."),
        click.option("--inpainting-size", "eng_inpainting_size", type=int, default=None, help="Inpainting max resolution (e.g. 2048)."),
        click.option("--inpainter", "eng_inpainter", default=None, help="Inpainting model (lama_large|lama_mpe|flux2-klein|sd|default|blur|original|none)."),
        # OCR
        click.option("--merge-sigma", "eng_merge_sigma", type=float, default=None, help="Textline merge deviation tolerance."),
        click.option("--merge-gamma", "eng_merge_gamma", type=float, default=None, help="Textline merge distance tolerance."),
        click.option("--use-model-bubble-filter/--no-use-model-bubble-filter", "eng_use_model_bubble_filter", default=None, help="Filter regions outside model-detected bubbles."),
        click.option("--ignore-bubble", "eng_ignore_bubble", type=float, default=None, help="Threshold for ignoring non-bubble text (0-1)."),
        click.option("--min-text-length", "eng_min_text_length", type=int, default=None, help="Minimum OCR text length."),
        click.option("--secondary-ocr", "eng_secondary_ocr", default=None, help="Secondary OCR engine when --use-hybrid-ocr is enabled."),
        click.option("--use-hybrid-ocr/--no-use-hybrid-ocr", "eng_use_hybrid_ocr", default=None, help="Enable hybrid OCR fallback."),
        click.option("--ocr", "eng_ocr", default=None, help="OCR engine (hayai_ocr|48px|48px_ctc|32px|mocr|paddleocr|paddleocr_vl|...)."),
        # Detector
        click.option("--yolo-obb-conf", "eng_yolo_obb_conf", type=float, default=None, help="YOLO OBB auxiliary detector confidence threshold."),
        click.option("--use-sfx-filter/--no-use-sfx-filter", "eng_use_sfx_filter", default=None, help="Enable YOLO-based SFX filtering."),
        click.option("--use-yolo-obb/--no-use-yolo-obb", "eng_use_yolo_obb", default=None, help="Enable YOLO OBB hybrid auxiliary detector."),
        click.option("--min-box-area-ratio", "eng_min_box_area_ratio", type=float, default=None, help="Minimum text box area ratio."),
        click.option("--unclip-ratio", "eng_unclip_ratio", type=float, default=None, help="Detection bbox unclip expansion ratio."),
        click.option("--box-threshold", "eng_box_threshold", type=float, default=None, help="Detection bbox threshold."),
        click.option("--text-threshold", "eng_text_threshold", type=float, default=None, help="Text detection score threshold."),
        click.option("--detection-size", "eng_detection_size", type=int, default=None, help="Detection image resolution (e.g. 2048)."),
        click.option("--detector", "eng_detector", default=None, help="Text detector (default|dbconvnext|ctd|craft|koharu_layout_highres|none)."),
    ]
    for opt in options:
        func = opt(func)
    return func


def extract_engine_overrides(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Pop ``eng_*`` keys from Click kwargs, build and validate nested engine overrides."""
    flag_values: dict[str, Any] = {}
    for kw_name, dotted_key in ENGINE_FLAG_MAP.items():
        val = kwargs.pop(kw_name, None)
        if val is not None:
            flag_values[dotted_key] = val
    set_exprs = kwargs.pop("eng_set_exprs", ()) or ()
    overrides = build_engine_overrides(flag_values, set_exprs)
    return validate_engine_overrides(overrides) if overrides else {}
