"""TranslatorBackend implementation backed by direct Chrome DevTools Protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.contracts.models import (
    HealthStatus,
    TranslateReply,
    TranslatorCapabilities,
)
from cli_anything.manga_translator.translators.cdp import protocol as _protocol


class CdpTranslator:
    """Direct browser CDP translator implementing ``contracts.protocols.TranslatorBackend``."""

    name: str = "cdp"

    def __init__(
        self,
        *,
        cdp_port: int = 9333,
        cdp_url: Optional[str] = None,
        cdp_site: str = "auto",
        repo_root: Optional[Path] = None,
        cooldown_range: Optional[tuple[float, float]] = None,
    ) -> None:
        self.cdp_port = int(cdp_port)
        self.cdp_url = cdp_url
        self.cdp_site = cdp_site
        self._route = _protocol.CdpRoute()
        self.repo_root = repo_root
        self.cooldown_range = cooldown_range
        self._capabilities = TranslatorCapabilities(
            name=self.name,
            supports_continue_chat=True,
            supports_multimodal=True,
            supports_delete_old_chat=True,
            preferred_idle_flush_sec=8.0,
            requires_gateway=False,
            requires_browser=True,
        )

    def capabilities(self) -> TranslatorCapabilities:
        """Return advertised capabilities for this CDP translator backend."""
        return self._capabilities

    def health_check(self, *, timeout_sec: float = 5.0) -> HealthStatus:
        """Check whether the configured CDP browser endpoint is reachable."""
        raw = _protocol.check_cdp_health(
            cdp_port=self.cdp_port,
            cdp_url=self.cdp_url,
            site=self.cdp_site,
            timeout_sec=timeout_sec,
        )
        ok = bool(raw.get("ok"))
        exit_code = int(raw.get("exit_code") or (0 if ok else 12))
        return HealthStatus(
            ok=ok,
            backend=self.name,
            detail=str(raw.get("detail") or raw.get("browser") or ""),
            error=raw.get("error"),
            exit_code=exit_code,
            extra=raw,
        )

    check_health = health_check

    def translate_batch(
        self,
        prompt: str,
        *,
        attachments: Optional[list[str]] = None,
        continue_chat: bool = False,
        timeout_sec: int = 240,
        delete_old_chat_url: Optional[str] = None,
        **kwargs: Any,
    ) -> TranslateReply:
        """Send one batch prompt over raw CDP and return a normalized ``TranslateReply``."""
        raw = _protocol.invoke_web_cdp(
            prompt,
            cdp_port=self.cdp_port,
            cdp_url=self.cdp_url,
            cdp_site=self.cdp_site,
            route=self._route,
            attach_files=attachments,
            timeout_sec=timeout_sec,
            continue_chat=continue_chat,
            delete_old_chat_url=delete_old_chat_url,
            repo_root=self.repo_root,
            cooldown_range=self.cooldown_range,
            **kwargs,
        )
        return TranslateReply(
            text=str(raw.get("summary") or ""),
            raw_payload=raw,
            chat_url=raw.get("chat_url"),
            provider=str(raw.get("cdp_site") or self.name),
            elapsed_ms=int(round(float(raw.get("elapsed_ms") or 0.0))),
        )

    send_batch = translate_batch


__all__ = ["CdpTranslator"]
