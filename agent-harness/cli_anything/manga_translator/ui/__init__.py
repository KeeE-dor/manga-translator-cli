"""Visual configuration UI package for manga-translator-cli."""

from __future__ import annotations

from cli_anything.manga_translator.ui.config_ui import (
    CLI_CHOICES,
    FIELD_META_ZH,
    QUICK_KEYS,
    SECTION_LABELS,
    apply_config_ui_payload,
    build_config_ui_schema,
    delete_ui_glossary,
    export_config_ui_html,
    load_aux_files,
    load_ui_glossaries,
    load_ui_rules,
    render_config_ui_html,
    save_aux_file,
    save_ui_glossary,
    save_ui_rules,
    scan_local_fonts,
    serve_config_ui,
)

__all__ = [
    "CLI_CHOICES",
    "FIELD_META_ZH",
    "QUICK_KEYS",
    "SECTION_LABELS",
    "apply_config_ui_payload",
    "build_config_ui_schema",
    "delete_ui_glossary",
    "export_config_ui_html",
    "load_aux_files",
    "load_ui_glossaries",
    "load_ui_rules",
    "render_config_ui_html",
    "save_aux_file",
    "save_ui_glossary",
    "save_ui_rules",
    "scan_local_fonts",
    "serve_config_ui",
]
