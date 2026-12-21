"""Compatibility re-export facade for ``translators.cdp.protocol``."""

from __future__ import annotations

import sys

from cli_anything.manga_translator.translators.cdp import protocol as _impl
from cli_anything.manga_translator.translators.cdp.protocol import (
    SITE_PROFILES,
    WebCdpError,
    _AUTO_SITE_PRIORITY,
    _BATCH_COOLDOWN_RANGE,
    _CdpSession,
    _LAST_CDP_FINISH_TS,
    _POLL_INTERVAL_SEC,
    _SEND_PRE_DELAY_RANGE,
    _THINKING_PLACEHOLDERS,
    _close_cdp_tab,
    _detect_rate_limit_or_captcha,
    _fetch_cdp_json,
    _resolve_cooldown_range,
    _run_cdp_interaction,
    _select_or_open_tab,
    check_cdp_health,
    detect_site_from_url,
    invoke_web_cdp,
    invoke_web_cdp_image,
    list_cdp_tabs,
    load_cdp_site_profile,
    resolve_cdp_endpoint,
)

__all__ = [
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
    "invoke_web_cdp_image",
    "list_cdp_tabs",
    "load_cdp_site_profile",
    "resolve_cdp_endpoint",
]

sys.modules[__name__] = _impl
