"""Global CLI preferences loader/saver (config/config.json[\"agent_cli\"] + legacy fallback)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.utils.manga_backend import find_repo_root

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
    try:
        from cli_anything.manga_translator.core.run_logger import clear_log_settings_cache

        clear_log_settings_cache()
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
) -> tuple[str, bool]:
    """Resolve effective ``(via, self_translate)`` while enforcing strict mutual exclusion.

    Raises:
        ValueError: When Agent self-translation and GemLatch outsourcing are requested together.
    """
    norm_via = str(via or "gemlatch").strip().lower()
    if norm_via not in {"agent", "gemlatch", "cdp", "api", "cmd", "builtin"}:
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
