"""Unified QA audit entry point for translated manga projects."""

from __future__ import annotations

from typing import Any, Optional

from cli_anything.manga_translator.core.manifest import (
    audit_project_translations as _manifest_audit_project_translations,
)


def audit_project_translations(
    project: dict[str, Any],
    *,
    target_lang: str = "CHS",
    page_indices: Optional[list[int]] = None,
) -> dict[str, Any]:
    """Audit translated project pages for empty regions or residual source kana."""
    return _manifest_audit_project_translations(
        project,
        target_lang=target_lang,
        page_indices=page_indices,
    )


__all__ = [
    "audit_project_translations",
]
