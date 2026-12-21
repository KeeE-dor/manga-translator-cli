"""Channel setup and reply adapters for concurrent translation."""

from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol

from cli_anything.manga_translator.infra.paths import deep_merge_dict
from cli_anything.manga_translator.translators.gemlatch import (
    GemlatchError,
    _invoke_gemlatch,
    check_gemlatch_health,
    find_gemlatch_binary,
)
from cli_anything.manga_translator.translators.registry import get_translator

from .batch_executor import _make_cdp_invoke_adapter


class TransportOptions(Protocol):
    project: dict[str, Any]
    cdp_port: int
    cdp_site: str
    cdp_url: Optional[str]
    port: int
    gemlatch_bin: Optional[str]
    gemlatch_timeout_sec: int
    api_provider: Optional[str]
    api_model: Optional[str]
    api_base: Optional[str]
    api_call_fn: Any
    invoke_gemlatch_fn: Any
    config_overrides: Optional[dict[str, Any]]


@dataclass(frozen=True)
class Transport:
    invoke: Callable[..., dict[str, Any]]
    binary: str = ""
    build_api_prompts: Callable[..., Any] | None = None
    can_delete_chat: bool = False
    clean_up_chat: bool = False

    def send(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        return self.invoke(self.binary, prompt, **kwargs)


def connect(name: str, options: TransportOptions) -> Transport:
    setup = {"api": _api, "cdp": _cdp, "gemlatch": _gateway}.get(name)
    return setup(options) if setup else Transport(registered_transport(name))


def _api(options: TransportOptions) -> Transport:
    from cli_anything.manga_translator.translators.api import (
        ApiTranslateError,
        build_api_prompts,
        call_api_translate,
        resolve_api_runtime_settings,
    )

    merged_api_overrides = deep_merge_dict(
        options.project.get("config_overrides")
        if isinstance(options.project.get("config_overrides"), dict)
        else {},
        options.config_overrides or {},
    )
    api_settings = resolve_api_runtime_settings(
        provider=options.api_provider,
        model=options.api_model,
        base_url=options.api_base,
        config_overrides=merged_api_overrides or None,
    )
    if options.api_call_fn is None and not api_settings.candidates:
        raise ApiTranslateError(
            f"No API key configured for provider '{api_settings.provider}'. "
            "Configure your API key in .env / config/config.json or pass --api-provider.",
            error="api_config_error",
            exit_code=2,
        )
    _api_caller = options.api_call_fn or call_api_translate

    def _invoke_api_adapter(_bin: str, _task_text: str, **kwargs: Any) -> dict[str, Any]:
        sys_p = str(kwargs.pop("_api_system_prompt", "") or "")
        usr_p = str(kwargs.pop("_api_user_prompt", "") or _task_text)
        ctx_turns = kwargs.pop("_api_context_turns", None)
        attach = kwargs.get("attach_files")
        t_sec = int(kwargs.get("timeout_sec") or options.gemlatch_timeout_sec or 180)
        try:
            return _api_caller(
                sys_p,
                usr_p,
                settings=api_settings,
                attach_files=attach,
                timeout_sec=t_sec,
                context_turns=ctx_turns,
            )
        except ApiTranslateError as exc:
            is_fatal = exc.error in {"api_config_error", "api_auth_error"}
            raise GemlatchError(
                str(exc),
                exit_code=10 if is_fatal else (15 if exc.error == "api_rate_limited" else 2),
                error=exc.error,
                details={"refusal": exc.refusal, **exc.details},
            ) from exc

    return Transport(_invoke_api_adapter, build_api_prompts=build_api_prompts)


def _cdp(options: TransportOptions) -> Transport:
    from cli_anything.manga_translator.translators.cdp.protocol import (
        check_cdp_health,
    )

    if options.invoke_gemlatch_fn is None:
        cdp_health = check_cdp_health(cdp_port=options.cdp_port, cdp_url=options.cdp_url, site=options.cdp_site)
        if not cdp_health.get("ok"):
            err_code = str(cdp_health.get("error") or "cdp_unreachable")
            err_exit = int(cdp_health.get("exit_code") or 12)
            msg = (
                f"{cdp_health.get('detail')}"
                if err_code == "cdp_remote_forbidden" and cdp_health.get("detail")
                else (
                    f"CDP endpoint not reachable at {cdp_health.get('url')}. "
                    f"Start Chromium/Edge with --remote-debugging-port={options.cdp_port}."
                )
            )
            raise GemlatchError(
                msg,
                exit_code=err_exit,
                error=err_code,
                details=cdp_health,
            )
    invoke = _make_cdp_invoke_adapter(
        cdp_port=options.cdp_port,
        cdp_url=options.cdp_url,
        cdp_site=options.cdp_site,
        default_timeout_sec=options.gemlatch_timeout_sec or 240,
        caller=options.invoke_gemlatch_fn,
    )

    return Transport(invoke, can_delete_chat=True)


def _gateway(options: TransportOptions) -> Transport:
    health = check_gemlatch_health(port=options.port)
    if not health.get("ok"):
        raise GemlatchError(
            f"GemLatch gateway unavailable at http://127.0.0.1:{options.port}/health "
            f"({health.get('error')}: {health.get('detail', '')}).",
            exit_code=10,
            error="gateway_unreachable",
            details=health,
        )
    binary = find_gemlatch_binary(options.gemlatch_bin)
    invoke = options.invoke_gemlatch_fn or _invoke_gemlatch
    return Transport(
        invoke, binary, can_delete_chat=invoke is _invoke_gemlatch, clean_up_chat=invoke is _invoke_gemlatch
    )


def registered_transport(name: str) -> Callable[..., dict[str, Any]]:
    backend = get_translator(name)
    health = backend.health_check()
    if not health.ok:
        raise RuntimeError(health.detail or health.error or f"{name} unavailable")

    def invoke(_binary: str, prompt: str, **options: Any) -> dict[str, Any]:
        reply = backend.translate_batch(
            prompt,
            attachments=options.get("attach_files"),
            continue_chat=bool(options.get("continue_chat")),
            timeout_sec=int(options.get("timeout_sec") or 600),
        )
        report = dict(reply.raw_payload)
        report["summary"] = reply.text
        for key in ("chat_url", "model", "provider", "usage", "elapsed_ms"):
            value = getattr(reply, key)
            if value is not None:
                report.setdefault(key, value)
        return report

    return invoke
