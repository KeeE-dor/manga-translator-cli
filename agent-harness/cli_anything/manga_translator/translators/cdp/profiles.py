"""Site selector profiles and rate-limit/captcha detectors for CDP web automation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.contracts.errors import MangaCliError
from cli_anything.manga_translator.infra.paths import find_repo_root


class WebCdpError(MangaCliError):
    """Structured error raised during CDP discovery or web-site automation."""

    def __init__(
        self,
        message: str,
        *,
        exit_code: int = 12,
        error: str = "cdp_error",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message, exit_code=exit_code, error=error, details=details)


SITE_PROFILES: dict[str, dict[str, Any]] = {
    "gemini": {
        "label": "Google Gemini",
        "url_patterns": ("gemini.google.com",),
        "default_url": "https://gemini.google.com/app",
        "login_markers": ("accounts.google.com", "ServiceLogin", "/signin"),
        "input_selectors": (
            'div.ql-editor[contenteditable="true"]',
            'rich-textarea [contenteditable="true"]',
            'div[role="textbox"][contenteditable="true"]',
            "rich-textarea textarea",
        ),
        "send_selectors": (
            'button[aria-label*="Send"]',
            'button[aria-label*="发送"]',
            'button[aria-label*="提交"]',
            'button[data-test-id="send-button"]',
            "button.send-button",
        ),
        "stop_selectors": (
            'button[aria-label*="Stop"]',
            'button[aria-label*="停止"]',
            'button[data-test-id="stop-button"]',
            "button.stop-button",
            'mat-icon[fonticon="stop"]',
        ),
        "response_selectors": (
            "model-response .markdown",
            "model-response message-content",
            '[data-test-id="message-content"]',
            "message-content",
            "model-response",
            '[data-test-id*="model-response"]',
            ".model-response-text",
        ),
        "file_input_selectors": (
            'input[type="file"][name="Filedata"]',
            'images-files-uploader input[type="file"]',
            'input[type="file"].hidden-file-input',
            'input[type="file"]',
        ),
        "attachment_preview_selectors": (
            "uploader-file-preview",
            '[data-test-id*="file-preview"]',
            ".file-preview-chip",
            "file-preview",
            "gem-media-attachment",
        ),
    },
    "chatgpt": {
        "label": "ChatGPT",
        "url_patterns": ("chatgpt.com", "chat.openai.com"),
        "default_url": "https://chatgpt.com/",
        "login_markers": ("auth.openai.com", "/auth/login"),
        "input_selectors": (
            "#prompt-textarea",
            'div[id="prompt-textarea"]',
            '[role="textbox"]',
            "textarea",
        ),
        "send_selectors": (
            'button[data-testid="send-button"]',
            'button[aria-label*="Send"]',
        ),
        "stop_selectors": (
            'button[data-testid="stop-button"]',
            'button[aria-label*="Stop"]',
        ),
        "response_selectors": (
            'div[data-message-author-role="assistant"] .markdown',
            'div[data-message-author-role="assistant"]',
            ".agent-turn",
        ),
        "file_input_selectors": ('input[type="file"]',),
        "attachment_preview_selectors": (),
    },
    "deepseek": {
        "label": "DeepSeek Chat",
        "url_patterns": ("chat.deepseek.com",),
        "default_url": "https://chat.deepseek.com/",
        "login_markers": ("/sign_in", "/login"),
        "input_selectors": (
            "#chat-input",
            "textarea",
            'div[contenteditable="true"]',
        ),
        "send_selectors": (
            'div[role="button"][aria-disabled="false"]',
            'button[type="submit"]',
        ),
        "stop_selectors": (
            'button[aria-label*="Stop"]',
            'button[aria-label*="停止"]',
        ),
        "response_selectors": (
            ".ds-markdown",
            '[class*="markdown"]',
        ),
        "file_input_selectors": ('input[type="file"]',),
        "attachment_preview_selectors": (),
    },
    "claude": {
        "label": "Claude",
        "url_patterns": ("claude.ai",),
        "default_url": "https://claude.ai/new",
        "login_markers": ("/login",),
        "input_selectors": (
            'div[contenteditable="true"].ProseMirror',
            'div[contenteditable="true"]',
        ),
        "send_selectors": (
            'button[aria-label*="Send"]',
            'button[aria-label*="发送"]',
        ),
        "stop_selectors": (
            'button[aria-label*="Stop"]',
            'button[aria-label*="停止"]',
        ),
        "response_selectors": (
            ".font-claude-message",
            'div[data-is-streaming="false"]',
        ),
        "file_input_selectors": ('input[type="file"]',),
        "attachment_preview_selectors": (),
    },
    "aistudio": {
        "label": "Google AI Studio",
        "url_patterns": ("aistudio.google.com",),
        "default_url": "https://aistudio.google.com/prompts/new_chat",
        "login_markers": ("accounts.google.com",),
        "input_selectors": (
            'textarea[aria-label*="prompt"]',
            "textarea",
        ),
        "send_selectors": (
            'button[aria-label*="Run"]',
            "button.run-button",
        ),
        "stop_selectors": (
            'button[aria-label*="Stop"]',
            'button[aria-label*="Cancel"]',
        ),
        "response_selectors": (
            "ms-chat-turn .model-prompt-container",
            ".turn-content",
        ),
        "file_input_selectors": ('input[type="file"]',),
        "attachment_preview_selectors": (),
    },
    "qwen": {
        "label": "Qwen Chat",
        "url_patterns": ("chat.qwen.ai", "qianwen.aliyun.com"),
        "default_url": "https://chat.qwen.ai/",
        "login_markers": ("/login",),
        "input_selectors": (
            "#chat-input",
            "textarea",
            'div[contenteditable="true"]',
        ),
        "send_selectors": (
            'button[type="submit"]',
            'button[aria-label*="Send"]',
        ),
        "stop_selectors": (
            'button[aria-label*="Stop"]',
            'button[aria-label*="停止"]',
        ),
        "response_selectors": (
            ".markdown-prose",
            ".qwen-chat-message-assistant",
        ),
        "file_input_selectors": ('input[type="file"]',),
        "attachment_preview_selectors": (),
    },
}

_THINKING_PLACEHOLDERS = frozenset(
    {"thinking...", "thinking…", "thinking", "思考中...", "思考中…", "思考中", "…", "..."}
)
_AUTO_SITE_PRIORITY = ("gemini", "chatgpt", "deepseek", "claude", "aistudio", "qwen")

_CAPTCHA_URL_MARKERS = ("/cdn-cgi/challenge-platform", "google.com/sorry", "/captcha")
_CAPTCHA_TEXT_MARKERS = (
    "verify you are human",
    "unusual traffic",
    "complete the captcha",
    "cloudflare turnstile",
    "are you a robot",
)
_RATE_LIMIT_TEXT_MARKERS = (
    "too many requests",
    "you've reached your limit",
    "reached your usage cap",
    "rate limit exceeded",
    "request limit reached",
    "请求过于频繁",
    "已达到使用上限",
)


def _detect_rate_limit_or_captcha(text: str, url: str) -> Optional[tuple[str, int]]:
    """Detect captcha/challenge pages or rate-limit responses without false positives on manga text."""
    low_url = str(url or "").lower()
    if any(marker in low_url for marker in _CAPTCHA_URL_MARKERS):
        return ("cdp_captcha_required", 4)
    raw_text = str(text or "")
    low_text = raw_text.lower()
    if (
        "<<<TRANSLATIONS_START>>>" not in raw_text
        and len(raw_text) <= 600
        and "\t" not in raw_text
        and "#p" not in low_text
        and "# page" not in low_text
    ):
        if any(marker in low_text for marker in _CAPTCHA_TEXT_MARKERS):
            return ("cdp_captcha_required", 4)
        if any(marker in low_text for marker in _RATE_LIMIT_TEXT_MARKERS):
            return ("cdp_rate_limited", 15)
    return None


def detect_site_from_url(url: str) -> Optional[str]:
    """Identify a supported site profile key from a tab URL."""
    low = str(url or "").lower()
    for site_key, profile in SITE_PROFILES.items():
        if any(pat in low for pat in profile.get("url_patterns", ())):
            return site_key
    return None


def load_cdp_site_profile(site: str = "gemini", repo_root: Optional[Path] = None) -> dict[str, Any]:
    """Load site selector profile, merging optional ``config/cdp_selectors.json`` overrides."""
    key = str(site or "gemini").strip().lower()
    if key not in SITE_PROFILES:
        raise WebCdpError(
            f"Unsupported cdp_site '{site}'. Expected auto or one of: {', '.join(sorted(SITE_PROFILES))}.",
            exit_code=13,
            error="invalid_cdp_site",
        )
    profile = dict(SITE_PROFILES[key])
    try:
        root = Path(repo_root) if repo_root is not None else find_repo_root()
        override_path = root / "config" / "cdp_selectors.json"
        if override_path.is_file():
            raw = json.loads(override_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get(key), dict):
                for field, val in raw[key].items():
                    if isinstance(val, list):
                        profile[field] = tuple(str(x) for x in val if x)
                    else:
                        profile[field] = val
    except Exception:
        pass
    return profile


__all__ = [
    "SITE_PROFILES",
    "WebCdpError",
    "_AUTO_SITE_PRIORITY",
    "_CAPTCHA_TEXT_MARKERS",
    "_CAPTCHA_URL_MARKERS",
    "_RATE_LIMIT_TEXT_MARKERS",
    "_THINKING_PLACEHOLDERS",
    "_detect_rate_limit_or_captcha",
    "detect_site_from_url",
    "load_cdp_site_profile",
]
