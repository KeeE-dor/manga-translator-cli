"""Environment diagnostics (`manga-translator-cli doctor`).

Performs read-only checks on Python/Conda runtime, repository layout,
required/optional packages, PyTorch/CUDA GPU readiness, CLI & desktop configs,
registered vision/inpaint/render engine health, sanitized API credentials,
models directory, and optional GemLatch/CDP gateways.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.engines.registry import get_engine, list_engines
from cli_anything.manga_translator.infra.config_store import (
    get_cli_config_paths,
    load_cli_config,
    load_engine_config,
)
from cli_anything.manga_translator.infra.paths import find_gemlatch_binary, find_repo_root
from cli_anything.manga_translator.translators.api import inspect_api_config
from cli_anything.manga_translator.translators.gemlatch import check_gemlatch_health


def _make_check(
    name: str,
    status: str,
    summary: str,
    *,
    details: Optional[dict[str, Any]] = None,
    fix_hint: str = "",
) -> dict[str, Any]:
    return {
        "name": name,
        "status": status,  # "ok" | "warn" | "error"
        "summary": summary,
        "details": details or {},
        "fix_hint": fix_hint,
    }


def _check_python() -> dict[str, Any]:
    ver = sys.version_info
    ver_str = f"{ver.major}.{ver.minor}.{ver.micro}"
    conda_env = os.environ.get("CONDA_DEFAULT_ENV") or ""
    details = {
        "version": ver_str,
        "executable": sys.executable,
        "platform": platform.platform(),
        "conda_env": conda_env,
    }
    if (ver.major, ver.minor) < (3, 10):
        return _make_check(
            "python",
            "error",
            f"Python {ver_str} is below required >=3.10",
            details=details,
            fix_hint="Install Python 3.12 (recommended via Conda: conda create -n manga-env python=3.12 -y).",
        )
    env_label = f" (conda: {conda_env})" if conda_env else ""
    return _make_check("python", "ok", f"Python {ver_str}{env_label}", details=details)


def _check_repo_root(repo_root: Optional[Path] = None) -> tuple[dict[str, Any], Optional[Path]]:
    try:
        root = repo_root if repo_root is not None else find_repo_root()
    except Exception as exc:
        return (
            _make_check(
                "repo_root",
                "error",
                f"Failed to locate manga-translator-cli repository root: {exc}",
                fix_hint="Run inside the manga-translator-cli directory or set MANGA_TRANSLATOR_HOME.",
            ),
            None,
        )
    has_pkg = (root / "manga_translator").is_dir()
    has_cfg = (root / "config").is_dir()
    has_harness = (root / "agent-harness").is_dir()
    details = {
        "path": str(root),
        "has_manga_translator": has_pkg,
        "has_config_dir": has_cfg,
        "has_agent_harness": has_harness,
    }
    if not has_pkg or not has_cfg:
        return (
            _make_check(
                "repo_root",
                "error",
                f"Repository root incomplete at {root}",
                details=details,
                fix_hint="Ensure manga_translator/ and config/ exist in the repository root.",
            ),
            root,
        )
    return _make_check("repo_root", "ok", str(root), details=details), root


def _check_packages() -> dict[str, Any]:
    required = ["click", "prompt_toolkit"]
    recommended = ["yaml", "PIL", "numpy", "cv2"]
    installed: dict[str, bool] = {}
    for mod in required + recommended:
        installed[mod] = importlib.util.find_spec(mod) is not None

    missing_req = [m for m in required if not installed[m]]
    missing_rec = [m for m in recommended if not installed[m]]
    details = {
        "installed": installed,
        "missing_required": missing_req,
        "missing_recommended": missing_rec,
    }
    if missing_req:
        return _make_check(
            "packages",
            "error",
            f"Missing required CLI packages: {', '.join(missing_req)}",
            details=details,
            fix_hint="Run: pip install -e ./agent-harness",
        )
    if missing_rec:
        return _make_check(
            "packages",
            "warn",
            f"Core CLI OK; optional vision/YAML packages missing: {', '.join(missing_rec)}",
            details=details,
            fix_hint="Run: pip install pyyaml pillow numpy opencv-python",
        )
    return _make_check("packages", "ok", "All required and recommended packages available", details=details)


def _check_torch_cuda() -> dict[str, Any]:
    if importlib.util.find_spec("torch") is None:
        return _make_check(
            "torch_cuda",
            "warn",
            "PyTorch not installed (CLI-only / remote API mode only; local OCR/inpaint requires PyTorch)",
            details={"installed": False, "cuda_available": False},
            fix_hint="Install PyTorch with CUDA: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124",
        )
    try:
        import torch  # type: ignore

        version = str(getattr(torch, "__version__", "unknown"))
        cuda_ok = bool(torch.cuda.is_available())
        details: dict[str, Any] = {
            "installed": True,
            "version": version,
            "cuda_available": cuda_ok,
            "cuda_version": getattr(torch.version, "cuda", None),
        }
        if cuda_ok:
            dev_count = int(torch.cuda.device_count())
            if dev_count > 0:
                gpu_name = str(torch.cuda.get_device_name(0))
                props = torch.cuda.get_device_properties(0)
                vram_gb = round(float(props.total_memory) / (1024 ** 3), 2)
                details.update({"device_count": dev_count, "gpu_name": gpu_name, "vram_gb": vram_gb})
                return _make_check(
                    "torch_cuda",
                    "ok",
                    f"PyTorch {version} + CUDA {details['cuda_version']} ({gpu_name}, {vram_gb} GB VRAM)",
                    details=details,
                )
        return _make_check(
            "torch_cuda",
            "warn",
            f"PyTorch {version} installed (CPU-only; CUDA unavailable)",
            details=details,
            fix_hint="Install CUDA-enabled PyTorch if you have an NVIDIA GPU, or run with CPU.",
        )
    except Exception as exc:
        return _make_check(
            "torch_cuda",
            "warn",
            f"PyTorch import failed: {exc}",
            details={"installed": True, "error": str(exc)},
            fix_hint="Reinstall PyTorch matching your Python/CUDA version.",
        )


def _check_configs(root: Optional[Path]) -> tuple[dict[str, Any], dict[str, Any]]:
    if root is None:
        return (
            _make_check("configs", "error", "Skipped (repo root unavailable)"),
            {},
        )
    cli_cfg_path, example_path = get_cli_config_paths(repo_root=root)
    engine_cfg_path = root / "config" / "config.json"
    details: dict[str, Any] = {
        "config_path": str(engine_cfg_path),
        "config_exists": engine_cfg_path.is_file(),
        "config_example_exists": example_path.is_file(),
        "cli_config_path": str(cli_cfg_path),
        "cli_config_exists": cli_cfg_path.is_file(),
        "cli_config_example_exists": example_path.is_file(),
    }
    try:
        cli_cfg = load_cli_config(repo_root=root)
        details["effective_via"] = cli_cfg.get("via")
        details["engine"] = cli_cfg.get("engine") or "mtu"
        details["concurrent"] = cli_cfg.get("concurrent")
    except Exception as exc:
        return (
            _make_check(
                "configs",
                "error",
                f"Invalid CLI config: {exc}",
                details=details,
                fix_hint=f"Fix or recreate {cli_cfg_path} from {example_path}.",
            ),
            {},
        )

    if engine_cfg_path.is_file():
        try:
            json.loads(engine_cfg_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return (
                _make_check(
                    "configs",
                    "error",
                    f"config/config.json is invalid JSON: {exc}",
                    details=details,
                    fix_hint="Repair config/config.json or copy from config/config-example.json.",
                ),
                cli_cfg,
            )

    if not engine_cfg_path.is_file():
        return (
            _make_check(
                "configs",
                "warn",
                f"config/config.json not created yet (effective_via={cli_cfg.get('via')}, engine={details['engine']})",
                details=details,
                fix_hint="Run: manga-translator-cli config cli-reset",
            ),
            cli_cfg,
        )
    return (
        _make_check(
            "configs",
            "ok",
            f"Config OK (effective_via={cli_cfg.get('via')}, engine={details['engine']}, concurrent={cli_cfg.get('concurrent')})",
            details=details,
        ),
        cli_cfg,
    )


def _check_engine(root: Optional[Path], cli_cfg: dict[str, Any]) -> dict[str, Any]:
    """Query ``engines.registry`` for the active ``agent_cli.engine`` and run its health check."""
    engine_name = str(cli_cfg.get("engine") or "mtu").strip().lower() or "mtu"
    available = list_engines()
    koharu_mcp_url = cli_cfg.get("koharu_mcp_url")
    try:
        try:
            if koharu_mcp_url and engine_name != "mtu":
                try:
                    engine = get_engine(engine_name, mcp_url=koharu_mcp_url)
                except TypeError:
                    engine = get_engine(engine_name, repo_root=root)
            else:
                engine = get_engine(engine_name, repo_root=root)
        except TypeError:
            engine = get_engine(engine_name)
    except KeyError:
        return _make_check(
            "engine",
            "error",
            f"Unknown engine backend '{engine_name}' (available: {', '.join(available)})",
            details={"engine": engine_name, "available_engines": available},
            fix_hint="Set agent_cli.engine to a registered engine (e.g. `manga-translator-cli config cli-set engine mtu`).",
        )
    except Exception as exc:
        return _make_check(
            "engine",
            "error",
            f"Failed to initialize engine '{engine_name}': {exc}",
            details={"engine": engine_name, "available_engines": available, "error": str(exc)},
            fix_hint=f"Check installation and configuration for engine '{engine_name}'.",
        )

    try:
        if hasattr(engine, "check_health"):
            health = engine.check_health()
        else:
            health = engine.health_check()
    except Exception as exc:
        return _make_check(
            "engine",
            "error",
            f"Engine '{engine_name}' health check failed: {exc}",
            details={"engine": engine_name, "available_engines": available, "error": str(exc)},
            fix_hint=f"Inspect backend dependencies for engine '{engine_name}'.",
        )

    if isinstance(health, dict):
        ok = bool(health.get("ok"))
        detail = str(health.get("detail") or "")
        error = str(health.get("error") or "")
        extra = dict(health.get("extra") or {})
    else:
        ok = bool(getattr(health, "ok", False))
        detail = str(getattr(health, "detail", "") or "")
        error = str(getattr(health, "error", "") or "")
        extra = dict(getattr(health, "extra", None) or {})

    details: dict[str, Any] = {
        "engine": engine_name,
        "available_engines": available,
        "ok": ok,
        "detail": detail,
        **extra,
    }
    if error:
        details["error"] = error

    if ok:
        summary = f"Engine '{engine_name}' ready ({detail})" if detail else f"Engine '{engine_name}' ready"
        return _make_check("engine", "ok", summary, details=details)

    if engine_name == "koharu":
        if error == "koharu_harness_missing":
            hint = "Install the Koharu harness with `pip install -e ./koharu-harness` or switch via `config cli-set engine mtu`."
            return _make_check(
                "engine",
                "error",
                f"Engine 'koharu' missing required package: {error}",
                details=details,
                fix_hint=hint,
            )
        auto_launch_enabled = bool(cli_cfg.get("koharu_auto_launch", True))
        mcp_hint_url = str(extra.get("mcp_url") or koharu_mcp_url or "http://127.0.0.1:7878/mcp")
        if auto_launch_enabled:
            hint = (
                f"Koharu MCP is not running at {mcp_hint_url} (auto-launch is enabled and will start Koharu on demand), "
                "or start Koharu 0.127.x manually / switch via `config cli-set engine mtu`."
            )
            status = "warn"
        else:
            hint = (
                f"Start Koharu 0.127.x with MCP enabled at {mcp_hint_url}, "
                "enable `koharu_auto_launch`, or switch via `config cli-set engine mtu`."
            )
            status = "error"
        return _make_check(
            "engine",
            status,
            f"Engine 'koharu' not reachable: {error or detail or 'MCP unavailable'}",
            details=details,
            fix_hint=hint,
        )

    return _make_check(
        "engine",
        "error",
        f"Engine '{engine_name}' unhealthy: {error or detail or 'unknown error'}",
        details=details,
        fix_hint=f"Verify runtime environment for engine '{engine_name}' or switch via `config cli-set engine mtu`.",
    )


def _check_models(root: Optional[Path]) -> dict[str, Any]:
    if root is None:
        return _make_check("models", "warn", "Skipped (repo root unavailable)")
    models_dir = root / "models"
    if not models_dir.is_dir():
        return _make_check(
            "models",
            "warn",
            f"Models directory not found at {models_dir} (models will download on first run)",
            details={"path": str(models_dir), "exists": False, "file_count": 0},
            fix_hint="Models auto-download on first extraction/inpainting run; set HF_ENDPOINT=https://hf-mirror.com in China.",
        )
    file_count = sum(1 for p in models_dir.rglob("*") if p.is_file())
    details = {"path": str(models_dir), "exists": True, "file_count": file_count}
    if file_count == 0:
        return _make_check(
            "models",
            "warn",
            f"Models directory exists at {models_dir} but is empty (will download on first run)",
            details=details,
            fix_hint="Set HF_ENDPOINT=https://hf-mirror.com if HuggingFace downloads are slow.",
        )
    return _make_check("models", "ok", f"Models directory ready ({file_count} files)", details=details)


def _check_api(root: Optional[Path]) -> dict[str, Any]:
    try:
        info = inspect_api_config(repo_root=root)
    except Exception as exc:
        return _make_check(
            "api",
            "warn",
            f"API inspection failed: {exc}",
            details={"error": str(exc)},
            fix_hint="Configure .env and config/config.json if you plan to use --via api.",
        )
    ok = bool(info.get("ok"))
    provider = info.get("provider") or "unknown"
    model = info.get("model") or "unset"
    slots = info.get("slot_count", 0)
    if ok:
        return _make_check(
            "api",
            "ok",
            f"API ready (provider={provider}, model={model}, slots={slots})",
            details=info,
        )
    return _make_check(
        "api",
        "warn",
        f"API not ready (provider={provider}, model={model}, slots={slots})",
        details=info,
        fix_hint="Set API keys in .env or config/config.json if you want to use --via api.",
    )


def _check_gemlatch(cli_cfg: dict[str, Any]) -> dict[str, Any]:
    effective_via = str(cli_cfg.get("via") or "agent").strip().lower()
    try:
        port = int(cli_cfg.get("port") or 3006)
    except (TypeError, ValueError):
        port = 3006
    try:
        cdp_port = int(cli_cfg.get("cdp_port") or 9333)
    except (TypeError, ValueError):
        cdp_port = 9333
    gemlatch_bin = cli_cfg.get("gemlatch_bin")
    try:
        binary = find_gemlatch_binary(gemlatch_bin)
    except Exception:
        binary = None
    if not binary:
        status = "warn"
        msg = (
            "GemLatch binary not found (optional unless using --via gemlatch)"
            if effective_via != "gemlatch"
            else "GemLatch binary not found while default via=gemlatch"
        )
        return _make_check(
            "gemlatch",
            status,
            msg,
            details={"binary": None, "effective_via": effective_via},
            fix_hint="Install gemlatch or switch default mode with: manga-translator-cli config cli-set via agent",
        )
    try:
        health = check_gemlatch_health(port=port)
        if health.get("ok"):
            return _make_check(
                "gemlatch",
                "ok",
                f"GemLatch reachable (port={port}, cdp_port={cdp_port})",
                details={"binary": binary, **health},
            )
        return _make_check(
            "gemlatch",
            "warn",
            f"GemLatch gateway not reachable (port={port}): {health.get('error') or 'offline'}",
            details={"binary": binary, **health},
            fix_hint="Start the GemLatch gateway or switch to --via agent / --via api.",
        )
    except Exception as exc:
        return _make_check(
            "gemlatch",
            "warn",
            f"GemLatch check failed: {exc}",
            details={"binary": binary, "error": str(exc)},
            fix_hint="Start the GemLatch gateway or switch to --via agent / --via api.",
        )


def _resolve_config_file_path(raw_path: str, root: Optional[Path]) -> Path:
    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute() or root is None:
        return candidate
    return root / candidate


def _check_active_config_deps(root: Optional[Path], cli_cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate dependencies and file paths referenced by the active config/config.json."""
    engine_cfg = load_engine_config(repo_root=root)
    errors: list[str] = []
    warnings: list[str] = []
    hints: list[str] = []
    details: dict[str, Any] = {}

    detector_name = str((engine_cfg.get("detector") or {}).get("detector") or "default")
    details["detector"] = detector_name
    if detector_name == "koharu_layout_highres":
        missing_pkgs = [
            pkg
            for pkg in ("rfdetr", "deprecate", "supervision", "defusedxml")
            if importlib.util.find_spec(pkg) is None
        ]
        details["rfdetr_missing"] = missing_pkgs
        if missing_pkgs:
            errors.append(f"detector='koharu_layout_highres' missing module(s): {', '.join(missing_pkgs)}")
            hints.append(
                'Install with: pip install "rfdetr==1.7.0" "defusedxml==0.7.1" "pyDeprecate==0.7.0" "supervision==0.28.0" '
                "OR switch detector.detector to 'default'."
            )

    prompt_checks: list[tuple[str, Any]] = [
        ("agent_cli.prompt_file", cli_cfg.get("prompt_file")),
        ("translator.high_quality_prompt_path", (engine_cfg.get("translator") or {}).get("high_quality_prompt_path")),
    ]
    missing_prompts: list[str] = []
    for key_name, raw_val in prompt_checks:
        text = str(raw_val or "").strip()
        if not text:
            continue
        resolved = _resolve_config_file_path(text, root)
        if not resolved.is_file():
            missing_prompts.append(f"{key_name}={text}")
            errors.append(f"Missing prompt file for {key_name}: {resolved}")
            hints.append(f"Set {key_name} to null (default system_prompt_hq.yaml) or copy the file to {resolved}.")
    details["missing_prompts"] = missing_prompts

    # Also verify default built-in prompt files exist when no custom override is set
    if root is not None:
        if not str(cli_cfg.get("prompt_file") or "").strip():
            default_hq = root / "dict" / "system_prompt_hq.yaml"
            if not default_hq.is_file():
                errors.append(f"Missing default prompt file: {default_hq}")
                hints.append("Restore dict/system_prompt_hq.yaml from the repository.")
        if bool((engine_cfg.get("render") or {}).get("semantic_linebreak", False)):
            default_lb = root / "dict" / "system_prompt_line_break.yaml"
            if not default_lb.is_file():
                errors.append(f"Missing default line-break prompt file: {default_lb}")
                hints.append("Restore dict/system_prompt_line_break.yaml or disable render.semantic_linebreak.")

    tr_cfg = engine_cfg.get("translator") or {}
    if tr_cfg.get("convert_to_traditional") and tr_cfg.get("convert_to_simplified"):
        errors.append("translator.convert_to_traditional and convert_to_simplified cannot both be true")
        hints.append("Disable one of them in config/config.json or `manga-translator-cli config ui`.")

    font_family = str((engine_cfg.get("render") or {}).get("font_family") or "").strip()
    details["font_family"] = font_family or None
    if root is not None and not font_family:
        warnings.append("render.font_family is empty (will fall back to default/system font)")
    elif root is not None and font_family:
        font_found = False
        font_dirs: list[Path] = [root / "fonts"]
        if sys.platform == "win32":
            win_dir = os.environ.get("WINDIR") or r"C:\Windows"
            font_dirs.append(Path(win_dir) / "Fonts")
            local_app = os.environ.get("LOCALAPPDATA")
            if local_app:
                font_dirs.append(Path(local_app) / "Microsoft" / "Windows" / "Fonts")
        else:
            font_dirs.extend([Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), Path.home() / ".local" / "share" / "fonts"])

        target_low = font_family.lower()
        target_compact = target_low.replace(" ", "").replace("_", "").replace("-", "")
        font_exts = {".ttf", ".otf", ".ttc", ".woff", ".woff2"}
        for fdir in font_dirs:
            if not fdir.is_dir():
                continue
            try:
                for p in fdir.rglob("*"):
                    if p.suffix.lower() not in font_exts:
                        continue
                    stem_low = p.stem.lower()
                    stem_compact = stem_low.replace(" ", "").replace("_", "").replace("-", "")
                    if target_low in stem_low or target_compact in stem_compact:
                        font_found = True
                        break
            except OSError:
                continue
            if font_found:
                break
        if not font_found and sys.platform == "win32":
            try:
                import winreg

                for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
                    try:
                        with winreg.OpenKey(hive, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts") as reg_key:
                            idx = 0
                            while True:
                                try:
                                    reg_name, reg_val, _ = winreg.EnumValue(reg_key, idx)
                                except OSError:
                                    break
                                idx += 1
                                for candidate in (str(reg_name), str(reg_val)):
                                    c_low = candidate.lower()
                                    c_compact = c_low.replace(" ", "").replace("_", "").replace("-", "")
                                    if target_low in c_low or target_compact in c_compact:
                                        font_found = True
                                        break
                                if font_found:
                                    break
                    except OSError:
                        continue
                    if font_found:
                        break
            except Exception:
                pass
        if not font_found and (root / "fonts").is_dir():
            try:
                from cli_anything.manga_translator.ui.config_ui import scan_local_fonts

                local_families = {str(f.get("family") or "").lower() for f in scan_local_fonts(root)}
                if target_low in local_families:
                    font_found = True
            except Exception:
                pass
        details["font_found"] = font_found
        if not font_found:
            warnings.append(
                f"render.font_family={font_family!r} not found in fonts/ or system font directories (may fall back to system default)"
            )
            hints.append(f"Place {font_family} (.ttf/.otf) into {root / 'fonts'} or switch render.font_family.")

    if errors:
        return _make_check(
            "config_deps",
            "error",
            "; ".join(errors),
            details=details,
            fix_hint=" | ".join(dict.fromkeys(hints)),
        )
    if warnings:
        return _make_check(
            "config_deps",
            "warn",
            "; ".join(warnings),
            details=details,
            fix_hint="Set render.font_family in config/config.json or `manga-translator-cli config ui`.",
        )
    return _make_check(
        "config_deps",
        "ok",
        f"Active config dependencies OK (detector={detector_name}, font={font_family or 'default'})",
        details=details,
    )


def _check_cdp(cli_cfg: dict[str, Any]) -> dict[str, Any]:
    from cli_anything.manga_translator.translators.cdp import check_cdp_health

    try:
        cdp_port = int(cli_cfg.get("cdp_port") or 9333)
    except (TypeError, ValueError):
        cdp_port = 9333
    cdp_url = cli_cfg.get("cdp_url")
    health = check_cdp_health(cdp_port=cdp_port, cdp_url=cdp_url)
    if health.get("ok"):
        sites = health.get("detected_sites") or []
        site_text = ", ".join(sites) if sites else "none detected"
        return _make_check(
            "cdp",
            "ok",
            f"CDP reachable ({health.get('url')}, sites={site_text})",
            details=health,
        )
    err_code = str(health.get("error") or "cdp_unreachable")
    if err_code == "cdp_remote_forbidden":
        return _make_check(
            "cdp",
            "warn",
            f"CDP endpoint forbidden ({health.get('url')}): {health.get('detail') or err_code}",
            details=health,
            fix_hint="Use a loopback CDP URL or set MANGA_TRANSLATOR_ALLOW_REMOTE_CDP=1 to allow remote CDP.",
        )
    return _make_check(
        "cdp",
        "warn",
        f"CDP endpoint not reachable ({health.get('url')}) - optional unless using --via cdp",
        details=health,
        fix_hint=f"Launch Chromium with --remote-debugging-port={cdp_port} if you want to use --via cdp.",
    )


def run_doctor(
    *,
    repo_root: Optional[Path] = None,
    check_api: bool = True,
    check_gemlatch: bool = True,
) -> dict[str, Any]:
    """Run all environment checks and return a structured diagnostic report."""
    checks: list[dict[str, Any]] = []
    checks.append(_check_python())
    repo_check, resolved_root = _check_repo_root(repo_root=repo_root)
    checks.append(repo_check)
    checks.append(_check_packages())
    checks.append(_check_torch_cuda())
    cfg_check, cli_cfg = _check_configs(resolved_root)
    checks.append(cfg_check)
    checks.append(_check_engine(resolved_root, cli_cfg))
    checks.append(_check_active_config_deps(resolved_root, cli_cfg))
    checks.append(_check_models(resolved_root))
    effective_via = str(cli_cfg.get("via") or "agent").strip().lower()
    if check_api:
        checks.append(_check_api(resolved_root))
    if check_gemlatch and effective_via != "cdp":
        checks.append(_check_gemlatch(cli_cfg))
    if effective_via == "cdp" or check_gemlatch:
        checks.append(_check_cdp(cli_cfg))

    ok_count = sum(1 for c in checks if c["status"] == "ok")
    warn_count = sum(1 for c in checks if c["status"] == "warn")
    error_count = sum(1 for c in checks if c["status"] == "error")

    return {
        "ok": error_count == 0,
        "summary": {
            "ok": ok_count,
            "warn": warn_count,
            "error": error_count,
            "total": len(checks),
        },
        "checks": checks,
    }


def format_doctor_report(report: dict[str, Any]) -> str:
    """Render a human-readable summary table for terminal output."""
    icons = {"ok": "[OK]  ", "warn": "[WARN]", "error": "[ERR] "}
    lines: list[str] = ["manga-translator-cli doctor", "-" * 48]
    for item in report.get("checks") or []:
        tag = icons.get(item.get("status", ""), "[INFO]")
        lines.append(f"{tag} {item.get('name', ''):12s} {item.get('summary', '')}")
        hint = str(item.get("fix_hint") or "").strip()
        if hint and item.get("status") != "ok":
            lines.append(f"       -> Hint: {hint}")
    s = report.get("summary") or {}
    lines.append("-" * 48)
    lines.append(
        f"Result: {'HEALTHY' if report.get('ok') else 'NEEDS ATTENTION'} "
        f"(ok={s.get('ok', 0)}, warn={s.get('warn', 0)}, error={s.get('error', 0)})"
    )
    return "\n".join(lines)
