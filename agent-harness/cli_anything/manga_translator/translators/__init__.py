"""Modular translation backends and shared prompt/batch utilities."""

from __future__ import annotations

from cli_anything.manga_translator.translators.api import ApiTranslateError, ApiTranslator
from cli_anything.manga_translator.translators.cdp import CdpTranslator, WebCdpError
from cli_anything.manga_translator.translators.cmd import CmdTranslateError, CmdTranslator
from cli_anything.manga_translator.translators.gemlatch import GemlatchError, GemlatchTranslator
from cli_anything.manga_translator.translators.registry import (
    get_translator,
    get_translator_capabilities,
    list_translators,
    register_translator,
)

__all__ = [
    "ApiTranslateError",
    "ApiTranslator",
    "CdpTranslator",
    "CmdTranslateError",
    "CmdTranslator",
    "GemlatchError",
    "GemlatchTranslator",
    "WebCdpError",
    "get_translator",
    "get_translator_capabilities",
    "list_translators",
    "register_translator",
]
