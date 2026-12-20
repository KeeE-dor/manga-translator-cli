"""Minimal CLI entrypoint delegating to ``manga-translator-ui-cli``."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")


def main() -> None:
    """Delegate ``python -m manga_translator`` to the standalone CLI harness."""
    from cli_anything.manga_translator.manga_translator_cli import main as cli_main

    cli_main()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTranslation cancelled by user.")
        sys.exit(0)
