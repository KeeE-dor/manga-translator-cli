"""Compatibility re-export facade for ``translators.api``."""

from __future__ import annotations

import sys

from cli_anything.manga_translator.translators import api as _impl
from cli_anything.manga_translator.translators.api import *  # noqa: F401,F403

__all__ = list(_impl.__all__)

sys.modules[__name__] = _impl
