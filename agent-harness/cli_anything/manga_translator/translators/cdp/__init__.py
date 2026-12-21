"""Direct Chrome DevTools Protocol (CDP) translator package."""

from __future__ import annotations

from cli_anything.manga_translator.translators.cdp.profiles import (
    SITE_PROFILES,
    WebCdpError,
    _AUTO_SITE_PRIORITY,
    _THINKING_PLACEHOLDERS,
    _detect_rate_limit_or_captcha,
    detect_site_from_url,
    load_cdp_site_profile,
)
from cli_anything.manga_translator.translators.cdp.protocol import (
    _BATCH_COOLDOWN_RANGE,
    _LAST_CDP_FINISH_TS,
    _POLL_INTERVAL_SEC,
    _SEND_PRE_DELAY_RANGE,
    _CdpSession,
    _close_cdp_tab,
    _fetch_cdp_json,
    _resolve_cooldown_range,
    _run_cdp_interaction,
    _select_or_open_tab,
    check_cdp_health,
    invoke_web_cdp,
    list_cdp_tabs,
    resolve_cdp_endpoint,
)
from cli_anything.manga_translator.translators.cdp.translator import CdpTranslator

__all__ = [
    "CdpTranslator",
    "SITE_PROFILES",
    "WebCdpError",
    "_AUTO_SITE_PRIORITY",
    "_BATCH_COOLDOWN_RANGE",
    "_CdpSession",
    "_LAST_CDP_FINISH_TS",
    "_POLL_INTERVAL_SEC",
    "_SEND_PRE_DELAY_RANGE",
    "_THINKING_PLACEHOLDERS",
    "_close_cdp_tab",
    "_detect_rate_limit_or_captcha",
    "_fetch_cdp_json",
    "_resolve_cooldown_range",
    "_run_cdp_interaction",
    "_select_or_open_tab",
    "check_cdp_health",
    "detect_site_from_url",
    "invoke_web_cdp",
    "list_cdp_tabs",
    "load_cdp_site_profile",
    "resolve_cdp_endpoint",
]
