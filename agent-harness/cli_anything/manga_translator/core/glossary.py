"""Compatibility re-export facade for ``infra.glossary``."""

from __future__ import annotations

import sys

from cli_anything.manga_translator.infra import glossary as _impl
from cli_anything.manga_translator.infra.glossary import (
    GLOSSARIES_SUBDIR,
    NEW_TERMS_END_MARKER,
    NEW_TERMS_START_MARKER,
    STANDARD_CATEGORIES,
    SessionGlossary,
    empty_glossary_data,
    find_repo_root,
    list_glossary_files,
    load_extract_glossary_default,
    load_glossary_file,
    parse_new_terms_block,
    resolve_glossary_path,
    save_glossary_file,
)

__all__ = [
    "GLOSSARIES_SUBDIR",
    "NEW_TERMS_END_MARKER",
    "NEW_TERMS_START_MARKER",
    "STANDARD_CATEGORIES",
    "SessionGlossary",
    "empty_glossary_data",
    "find_repo_root",
    "list_glossary_files",
    "load_extract_glossary_default",
    "load_glossary_file",
    "parse_new_terms_block",
    "resolve_glossary_path",
    "save_glossary_file",
]

sys.modules[__name__] = _impl
