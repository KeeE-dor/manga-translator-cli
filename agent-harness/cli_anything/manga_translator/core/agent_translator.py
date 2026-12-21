"""Compatibility re-export facade for ``translators.agent.translator``."""

from __future__ import annotations

import sys

from cli_anything.manga_translator.translators.agent import translator as _impl
from cli_anything.manga_translator.translators.agent.translator import *  # noqa: F401,F403

__all__ = list(_impl.__all__)

sys.modules[__name__] = _impl

