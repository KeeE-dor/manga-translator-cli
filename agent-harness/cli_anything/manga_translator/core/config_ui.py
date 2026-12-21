"""Backward-compatible facade for the local config WebUI.

All implementation now lives in ``cli_anything.manga_translator.ui.config_ui``.
Rebinding ``sys.modules[__name__]`` preserves all test monkeypatches targeting
``cli_anything.manga_translator.core.config_ui.*``.
"""

from __future__ import annotations

import sys

from cli_anything.manga_translator.ui import config_ui as _impl
from cli_anything.manga_translator.ui.config_ui import *  # noqa: F401,F403

sys.modules[__name__] = _impl
