"""Compatibility re-export facade for ``translators.agent.daemon``."""

from __future__ import annotations

import sys

from cli_anything.manga_translator.translators.agent import daemon as _impl
from cli_anything.manga_translator.translators.agent.daemon import *  # noqa: F401,F403

__all__ = list(_impl.__all__)

if __name__ == "__main__":
    raise SystemExit(_impl.main())

sys.modules[__name__] = _impl

