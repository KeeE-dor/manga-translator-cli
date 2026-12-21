from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pytest
from cli_anything.manga_translator.tests.helpers import (
    _start_fake_koharu_mcp_server,
    _write_dummy_image,
    _write_page_json,
)


def test_phase1_contracts_and_infra_layering() -> None:
    import ast

    from cli_anything.manga_translator.contracts.errors import MangaCliError
    from cli_anything.manga_translator.contracts.presets import EXPORT_PRESETS as contracts_presets
    from cli_anything.manga_translator.core.agent_daemon import EXPORT_PRESETS as daemon_presets
    from cli_anything.manga_translator.core.api_translator import ApiTranslateError
    from cli_anything.manga_translator.core.config_ui import EXPORT_PRESETS as ui_presets
    from cli_anything.manga_translator.core.export import EXPORT_PRESETS as export_presets
    from cli_anything.manga_translator.core.gemlatch_translator import GemlatchError
    from cli_anything.manga_translator.core.glossary import SessionGlossary as core_glossary_cls
    from cli_anything.manga_translator.core.session import _locked_save_json as session_locked_save
    from cli_anything.manga_translator.core.web_cdp_translator import WebCdpError
    from cli_anything.manga_translator.infra.file_lock import _locked_save_json as infra_locked_save
    from cli_anything.manga_translator.infra.glossary import SessionGlossary as infra_glossary_cls
    from cli_anything.manga_translator.infra.paths import (
        deep_merge_dict as infra_deep_merge,
        find_repo_root as infra_find_repo_root,
    )
    from cli_anything.manga_translator.utils.manga_backend import (
        deep_merge_dict as backend_deep_merge,
        find_repo_root as backend_find_repo_root,
    )

    pkg_root = Path(__file__).resolve().parent.parent
    forbidden_top_level = {
        "torch",
        "cv2",
        "numpy",
        "tqdm",
        "einops",
        "PIL",
        "manga_translator.config",
    }
    forbidden_reverse_leaves = {
        "export",
        "manga_backend",
        "manga_translator_cli",
    }

    def _collect_top_level_import_nodes(stmts: list[ast.stmt]) -> list[ast.AST]:
        nodes: list[ast.AST] = []
        for stmt in stmts:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                nodes.append(stmt)
            elif isinstance(stmt, ast.If):
                nodes.extend(_collect_top_level_import_nodes(stmt.body))
                nodes.extend(_collect_top_level_import_nodes(stmt.orelse))
            elif isinstance(stmt, ast.Try):
                nodes.extend(_collect_top_level_import_nodes(stmt.body))
                nodes.extend(_collect_top_level_import_nodes(stmt.orelse))
                nodes.extend(_collect_top_level_import_nodes(stmt.finalbody))
                for handler in stmt.handlers:
                    nodes.extend(_collect_top_level_import_nodes(handler.body))
        return nodes

    def _extract_imported_modules(node: ast.AST) -> list[str]:
        mods: list[str] = []
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if base:
                mods.append(base)
            for alias in node.names:
                if alias.name != "*":
                    mods.append(f"{base}.{alias.name}" if base else alias.name)
        return mods

    for layer in ("contracts", "infra"):
        layer_dir = pkg_root / layer
        assert layer_dir.is_dir(), f"Missing {layer}/ directory"
        py_files = sorted(layer_dir.glob("*.py"))
        assert py_files, f"No python files found in {layer}/"

        for py_file in py_files:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

            # 1. No heavy ML/CV or manga_translator.config imports at module top level
            for imp_node in _collect_top_level_import_nodes(tree.body):
                for mod_name in _extract_imported_modules(imp_node):
                    for bad in forbidden_top_level:
                        assert mod_name != bad and not mod_name.startswith(f"{bad}."), (
                            f"Forbidden top-level import {mod_name!r} in {layer}/{py_file.name}"
                        )

            # 2. No reverse imports of export / *_translator / manga_backend / manga_translator_cli anywhere
            for node in ast.walk(tree):
                if not isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                for mod_name in _extract_imported_modules(node):
                    segments = [seg for seg in mod_name.split(".") if seg]
                    for seg in segments:
                        assert seg not in forbidden_reverse_leaves, (
                            f"Forbidden reverse import {mod_name!r} in {layer}/{py_file.name}"
                        )
                        if seg != "manga_translator":
                            assert not seg.endswith("_translator"), (
                                f"Forbidden reverse translator import {mod_name!r} in {layer}/{py_file.name}"
                            )

    # 3. Unified error hierarchy
    assert issubclass(GemlatchError, MangaCliError)
    assert issubclass(WebCdpError, MangaCliError)
    assert issubclass(ApiTranslateError, MangaCliError)

    # 4. Old & new import paths resolve to identical objects
    assert export_presets is contracts_presets
    assert ui_presets is contracts_presets
    assert daemon_presets is contracts_presets
    assert backend_find_repo_root is infra_find_repo_root
    assert backend_deep_merge is infra_deep_merge
    assert core_glossary_cls is infra_glossary_cls
    assert session_locked_save is infra_locked_save


def test_phase2_translators_registry_and_contracts() -> None:
    import ast
    import sys

    from cli_anything.manga_translator.contracts.models import TranslateReply
    from cli_anything.manga_translator.contracts.protocols import TranslatorBackend
    from cli_anything.manga_translator.core import api_translator as core_api_mod
    from cli_anything.manga_translator.core import gemlatch_translator as core_gl_mod
    from cli_anything.manga_translator.core import web_cdp_translator as core_cdp_mod
    from cli_anything.manga_translator.translators import (
        ApiTranslateError,
        CmdTranslator,
        GemlatchError,
        WebCdpError,
        get_translator,
        get_translator_capabilities,
        list_translators,
    )

    # 1. Registry defaults & capabilities
    names = list_translators()
    for expected in ("cdp", "gemlatch", "api", "cmd"):
        assert expected in names
        inst = get_translator(expected)
        assert isinstance(inst, TranslatorBackend)

    assert get_translator("cdp").capabilities().preferred_idle_flush_sec == 8.0
    assert get_translator_capabilities("cdp").preferred_idle_flush_sec == 8.0
    assert get_translator_capabilities("agent").name == "agent"

    # Compatibility facades point to identical error classes
    assert core_api_mod.ApiTranslateError is ApiTranslateError
    assert core_gl_mod.GemlatchError is GemlatchError
    assert core_cdp_mod.WebCdpError is WebCdpError

    # 2. CmdTranslator round-trip via sys.executable -c
    cmd_translator = CmdTranslator(
        command=[
            sys.executable,
            "-c",
            "import sys; data = sys.stdin.read(); sys.stdout.write('OUT:' + data.strip())",
        ]
    )
    assert cmd_translator.health_check().ok is True
    reply = cmd_translator.send_batch("0\tおはよう\n")
    assert isinstance(reply, TranslateReply)
    assert reply.text == "OUT:0\tおはよう"
    assert reply.provider == "cmd"

    # 3. translators/ layering: no heavy top-level deps, no export/cli imports, api.py independent of gemlatch_translator
    pkg_root = Path(__file__).resolve().parent.parent
    translators_dir = pkg_root / "translators"
    assert translators_dir.is_dir()
    py_files = sorted(translators_dir.rglob("*.py"))
    assert py_files

    forbidden_top_level = {
        "torch",
        "cv2",
        "numpy",
        "tqdm",
        "einops",
        "PIL",
        "manga_translator.config",
    }

    def _collect_top_level_imports(stmts: list[ast.stmt]) -> list[ast.AST]:
        nodes: list[ast.AST] = []
        for stmt in stmts:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                nodes.append(stmt)
            elif isinstance(stmt, ast.If):
                nodes.extend(_collect_top_level_imports(stmt.body))
                nodes.extend(_collect_top_level_imports(stmt.orelse))
            elif isinstance(stmt, ast.Try):
                nodes.extend(_collect_top_level_imports(stmt.body))
                nodes.extend(_collect_top_level_imports(stmt.orelse))
                nodes.extend(_collect_top_level_imports(stmt.finalbody))
                for handler in stmt.handlers:
                    nodes.extend(_collect_top_level_imports(handler.body))
        return nodes

    def _extract_mods(node: ast.AST) -> list[str]:
        mods: list[str] = []
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if base:
                mods.append(base)
            for alias in node.names:
                if alias.name != "*":
                    mods.append(f"{base}.{alias.name}" if base else alias.name)
        return mods

    for py_file in py_files:
        rel = py_file.relative_to(pkg_root).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

        top_level_import_nodes = _collect_top_level_imports(tree.body)
        for imp_node in top_level_import_nodes:
            for mod_name in _extract_mods(imp_node):
                for bad in forbidden_top_level:
                    assert mod_name != bad and not mod_name.startswith(f"{bad}."), (
                        f"Forbidden top-level import {mod_name!r} in {rel}"
                    )
                assert not (
                    mod_name.endswith(".export")
                    or ".core.export" in mod_name
                    or mod_name == "core.export"
                ), f"Forbidden top-level core.export import {mod_name!r} in {rel}"

        # Phase 3 will switch translators/agent/translator.py lazy core.export calls to EngineSession.
        allow_lazy_export = rel == "translators/agent/translator.py"
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for mod_name in _extract_mods(node):
                segments = [seg for seg in mod_name.split(".") if seg]
                assert "manga_translator_cli" not in segments, (
                    f"Forbidden CLI import {mod_name!r} in {rel}"
                )
                if not allow_lazy_export:
                    assert not (
                        mod_name.endswith(".export")
                        or ".core.export" in mod_name
                        or mod_name == "core.export"
                    ), f"Forbidden core.export import {mod_name!r} in {rel}"
                if py_file.name == "api.py":
                    assert "gemlatch_translator" not in segments, (
                        f"Forbidden gemlatch_translator import {mod_name!r} in {rel}"
                    )


def test_phase2_agent_translator_and_daemon_compat() -> None:
    from cli_anything.manga_translator.core import agent_daemon as core_daemon_mod
    from cli_anything.manga_translator.core import agent_translator as core_agent_mod
    from cli_anything.manga_translator.translators import agent as agent_pkg
    from cli_anything.manga_translator.translators.agent import daemon as agent_daemon_mod
    from cli_anything.manga_translator.translators.agent import translator as agent_translator_mod

    # Module-level compatibility facades alias the migrated implementation modules
    assert core_daemon_mod is agent_daemon_mod
    assert core_agent_mod is agent_translator_mod

    # Public symbols match across translators.agent, submodules, and core facades
    for sym in (
        "AGENT_SESSION_FILENAME",
        "AGENT_BATCHES_DIRNAME",
        "MIN_CACHE_TEXT_LEN",
        "get_agent_session_path",
        "start_agent_session",
        "get_current_agent_batch",
        "get_agent_status",
        "submit_agent_batch",
        "abort_agent_session",
    ):
        assert getattr(agent_pkg, sym) is getattr(agent_translator_mod, sym)
        assert getattr(core_agent_mod, sym) is getattr(agent_translator_mod, sym)

    for sym in (
        "AGENT_DAEMON_FILENAME",
        "AgentGpuDaemonServer",
        "AgentDaemonClient",
        "get_agent_daemon_path",
        "in_done",
        "connect_daemon",
        "stop_daemon",
        "start_daemon",
        "main",
    ):
        assert getattr(agent_pkg, sym) is getattr(agent_daemon_mod, sym)
        assert getattr(core_daemon_mod, sym) is getattr(agent_daemon_mod, sym)


def test_phase3a_engines_mtu_and_registry(tmp_path: Path) -> None:
    import ast

    from cli_anything.manga_translator.contracts.protocols import EngineBackend, EngineSession
    from cli_anything.manga_translator.core import manifest as core_manifest_mod
    from cli_anything.manga_translator.engines import (
        MtuEngine,
        MtuSession,
        get_engine,
        get_engine_capabilities,
        list_engines,
    )
    from cli_anything.manga_translator.engines.mtu import reading_order as mtu_reading_order
    from cli_anything.manga_translator.engines.mtu import worker_client as mtu_worker_client
    from cli_anything.manga_translator.utils import manga_backend as backend_facade

    # 1. Registry defaults & MTU contract
    assert "mtu" in list_engines()
    engine = get_engine("mtu")
    assert isinstance(engine, MtuEngine)
    assert isinstance(engine, EngineBackend)
    assert engine.name == "mtu"

    caps = engine.capabilities()
    assert caps.supports_concurrent_pages is True
    assert caps.supports_inpaint_stage is True
    assert caps.supports_builtin_translate is True
    assert caps.supports_external_edit is True
    assert caps.supports_openai_bridge is False
    assert caps.output_formats == ("png", "jpg", "webp", "psd")
    assert get_engine_capabilities("mtu") == caps

    session = engine.open_session()
    assert isinstance(session, MtuSession)
    assert isinstance(session, EngineSession)

    # Compatibility facades point to migrated implementations
    assert backend_facade.PersistentBackendWorker is mtu_worker_client.PersistentBackendWorker
    assert backend_facade.run_backend_stage is mtu_worker_client.run_backend_stage
    assert core_manifest_mod.detect_manga_panels is mtu_reading_order.detect_manga_panels
    assert core_manifest_mod.order_regions_for_reading is mtu_reading_order.order_regions_for_reading

    # read_page_blocks returns neutral TextBlock list
    ch_dir = tmp_path / "mtu_blocks"
    p0 = _write_dummy_image(ch_dir / "1.png")
    _write_page_json(
        p0,
        [{"text": "おはよう", "translation": "早安", "lines": [[[10, 20], [50, 20], [50, 40], [10, 40]]]}],
    )
    blocks = session.read_page_blocks(str(p0))
    assert len(blocks) == 1
    assert blocks[0].text == "おはよう"
    assert blocks[0].translation == "早安"
    assert blocks[0].xyxy == (10.0, 20.0, 50.0, 40.0)

    # 2. worker_runtime.py exists, parses cleanly, and has no heavy top-level deps
    pkg_root = Path(__file__).resolve().parent.parent
    runtime_file = pkg_root / "engines" / "mtu" / "worker_runtime.py"
    assert runtime_file.is_file()
    ast.parse(runtime_file.read_text(encoding="utf-8"), filename=str(runtime_file))

    # 3. engines/ layering & lightweight CLI import checks
    engines_dir = pkg_root / "engines"
    py_files = sorted(engines_dir.rglob("*.py"))
    assert py_files

    forbidden_top_level = {
        "torch",
        "cv2",
        "numpy",
        "tqdm",
        "einops",
        "PIL",
        "manga_translator.config",
    }

    def _collect_top_level_imports(stmts: list[ast.stmt]) -> list[ast.AST]:
        nodes: list[ast.AST] = []
        for stmt in stmts:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                nodes.append(stmt)
            elif isinstance(stmt, ast.If):
                nodes.extend(_collect_top_level_imports(stmt.body))
                nodes.extend(_collect_top_level_imports(stmt.orelse))
            elif isinstance(stmt, ast.Try):
                nodes.extend(_collect_top_level_imports(stmt.body))
                nodes.extend(_collect_top_level_imports(stmt.orelse))
                nodes.extend(_collect_top_level_imports(stmt.finalbody))
                for handler in stmt.handlers:
                    nodes.extend(_collect_top_level_imports(handler.body))
        return nodes

    def _extract_mods(node: ast.AST) -> list[str]:
        mods: list[str] = []
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if base:
                mods.append(base)
            for alias in node.names:
                if alias.name != "*":
                    mods.append(f"{base}.{alias.name}" if base else alias.name)
        return mods

    for py_file in py_files:
        rel = py_file.relative_to(pkg_root).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

        for imp_node in _collect_top_level_imports(tree.body):
            for mod_name in _extract_mods(imp_node):
                for bad in forbidden_top_level:
                    assert mod_name != bad and not mod_name.startswith(f"{bad}."), (
                        f"Forbidden top-level import {mod_name!r} in {rel}"
                    )

        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for mod_name in _extract_mods(node):
                segments = [seg for seg in mod_name.split(".") if seg]
                assert "translators" not in segments, (
                    f"Forbidden translators import {mod_name!r} in {rel}"
                )
                assert "manga_translator_cli" not in segments, (
                    f"Forbidden CLI import {mod_name!r} in {rel}"
                )
                assert not (
                    mod_name == "cli_anything.manga_translator.core.export"
                    or mod_name.startswith("cli_anything.manga_translator.core.export.")
                    or mod_name == "core.export"
                    or mod_name.startswith("core.export.")
                ), f"Forbidden core.export import {mod_name!r} in {rel}"
                for seg in segments:
                    if seg != "manga_translator":
                        assert not seg.endswith("_translator"), (
                            f"Forbidden *_translator import {mod_name!r} in {rel}"
                        )


def test_phase3b_pipeline_pluggable_mock_engine_and_cdp_flush(tmp_path: Path) -> None:
    import ast
    import sys

    import pytest

    from cli_anything.manga_translator.contracts.models import (
        EngineCapabilities,
        HealthStatus,
        TextBlock,
    )
    from cli_anything.manga_translator.contracts.protocols import EngineBackend, EngineSession
    from cli_anything.manga_translator.engines import registry as engine_registry
    from cli_anything.manga_translator.pipeline import (
        resolve_idle_flush_sec,
        run_pipeline,
    )

    # 1. Idle flush timeout resolution from translator capabilities
    assert resolve_idle_flush_sec("cdp") == 8.0
    assert resolve_idle_flush_sec("gemlatch") == 1.5
    assert resolve_idle_flush_sec("api") == 1.5
    assert resolve_idle_flush_sec("cdp", override=3.25) == 3.25

    # 2. Pluggable custom EngineBackend + EngineSession E2E (zero MTU JSON/worker usage)
    ch_dir = tmp_path / "custom_engine_book"
    p0 = _write_dummy_image(ch_dir / "1.png")
    proj = {
        "name": "custom_engine_book",
        "pages": [{"image_path": str(p0)}],
    }

    state: dict[str, Any] = {
        "extracted": [],
        "inpainted": [],
        "rendered": [],
        "blocks": {},
        "applied_patch": None,
    }

    class _MockCustomSession:
        def __enter__(self) -> "_MockCustomSession":
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            self.close()
            return False

        def close(self) -> None:
            pass

        def extract_page(
            self,
            image_path: str,
            *,
            overwrite: bool = True,
            config_overrides: Optional[dict[str, Any]] = None,
        ) -> dict[str, Any]:
            _ = (overwrite, config_overrides)
            state["extracted"].append(image_path)
            state["blocks"][image_path] = [
                TextBlock(text="こんにちは"),
                TextBlock(text="さようなら"),
            ]
            return {"ok": True, "image_path": image_path, "regions_count": 2}

        def read_page_blocks(self, image_path: str) -> list[TextBlock]:
            return state["blocks"].get(image_path, [])

        def apply_translations(self, project: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
            _ = project
            state["applied_patch"] = patch
            page_map = (patch.get("pages") or {}).get(0) or {}
            blocks = state["blocks"].get(str(p0), [])
            updated = 0
            for rid, item in page_map.items():
                if 0 <= int(rid) < len(blocks):
                    tr = item.get("translation", "") if isinstance(item, dict) else str(item)
                    blocks[int(rid)].translation = tr
                    updated += 1
            return {"ok": True, "updated_regions": updated}

        def inpaint_page(
            self,
            image_path: str,
            *,
            overwrite: bool = True,
            config_overrides: Optional[dict[str, Any]] = None,
        ) -> dict[str, Any]:
            _ = (overwrite, config_overrides)
            state["inpainted"].append(image_path)
            return {"ok": True, "image_path": image_path}

        def render_page(
            self,
            image_path: str,
            *,
            output_dir: Optional[str] = None,
            save_to_chinese_dir: bool = True,
            output_format: Optional[str] = None,
            overwrite: bool = True,
            config_overrides: Optional[dict[str, Any]] = None,
        ) -> dict[str, Any]:
            _ = (output_dir, save_to_chinese_dir, output_format, overwrite, config_overrides)
            state["rendered"].append(image_path)
            return {"ok": True, "image_path": image_path, "output_path": str(ch_dir / "Chinese" / "1.png")}

    class _MockCustomEngine:
        name: str = "mock_custom_e2e"
        CAPABILITIES = EngineCapabilities(
            name="mock_custom_e2e",
            supports_extract=True,
            supports_inpaint=True,
            supports_render=True,
            supports_persistent_session=True,
        )

        def capabilities(self) -> EngineCapabilities:
            return self.CAPABILITIES

        def health_check(self) -> HealthStatus:
            return HealthStatus(ok=True, backend=self.name, detail="mock ready")

        def run_stage(self, stage: str, image_paths: list[str], **kwargs: Any) -> dict[str, Any]:
            _ = kwargs
            return {"ok": True, "stage": stage, "processed": len(image_paths), "items": []}

        def open_session(
            self,
            *,
            config_overrides: Optional[dict[str, Any]] = None,
            timeout_sec: int = 3600,
        ) -> _MockCustomSession:
            _ = (config_overrides, timeout_sec)
            return _MockCustomSession()

    translator_py = tmp_path / "mock_cmd_translate.py"
    translator_py.write_text(
        "import sys\n"
        "lines = sys.stdin.read().splitlines()\n"
        "out = []\n"
        "mapping = {'こんにちは': '你好世界', 'さようなら': '再见'}\n"
        "for line in lines:\n"
        "    if line.startswith('#'):\n"
        "        out.append(line)\n"
        "    elif '\\t' in line:\n"
        "        rid, text = line.split('\\t', 1)\n"
        "        out.append(f'{rid}\\t{mapping.get(text, text)}')\n"
        "sys.stdout.write('\\n'.join(out) + '\\n')\n",
        encoding="utf-8",
    )
    cmd = f'"{sys.executable}" "{translator_py}"'

    engine_registry.register_engine(
        "mock_custom_e2e",
        _MockCustomEngine,
        capabilities=_MockCustomEngine.CAPABILITIES,
    )
    try:
        inst = engine_registry.get_engine("mock_custom_e2e")
        assert isinstance(inst, EngineBackend)
        assert isinstance(inst.open_session(), EngineSession)

        res = run_pipeline(
            proj,
            engine="mock_custom_e2e",
            via="cmd",
            translate_cmd=cmd,
            inpaint=True,
            no_render=False,
        )
        assert res["ok"] is True
        assert res["engine"] == "mock_custom_e2e"
        assert state["extracted"] == [str(p0)]
        assert state["inpainted"] == [str(p0)]
        assert state["rendered"] == [str(p0)]
        blocks = state["blocks"][str(p0)]
        assert [b.translation for b in blocks] == ["你好世界", "再见"]
        # Confirm zero MTU work files were created
        assert not (ch_dir / "manga_translator_work").exists()

        # Unknown engine name raises clear ValueError
        with pytest.raises(ValueError, match="Unknown engine backend"):
            run_pipeline(proj, engine="nonexistent_engine_xyz", via="cmd", no_render=True)
    finally:
        engine_registry._ENGINE_REGISTRY.pop("mock_custom_e2e", None)
        engine_registry._ENGINE_CAPABILITIES.pop("mock_custom_e2e", None)

    # 3. pipeline/ layering & lightweight CLI import checks
    pkg_root = Path(__file__).resolve().parent.parent
    pipeline_dir = pkg_root / "pipeline"
    assert pipeline_dir.is_dir()
    py_files = sorted(pipeline_dir.rglob("*.py"))
    assert py_files

    forbidden_top_level = {
        "torch",
        "cv2",
        "numpy",
        "tqdm",
        "einops",
        "PIL",
        "manga_translator.config",
    }

    def _collect_top_level_imports(stmts: list[ast.stmt]) -> list[ast.AST]:
        nodes: list[ast.AST] = []
        for stmt in stmts:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                nodes.append(stmt)
            elif isinstance(stmt, ast.If):
                nodes.extend(_collect_top_level_imports(stmt.body))
                nodes.extend(_collect_top_level_imports(stmt.orelse))
            elif isinstance(stmt, ast.Try):
                nodes.extend(_collect_top_level_imports(stmt.body))
                nodes.extend(_collect_top_level_imports(stmt.orelse))
                nodes.extend(_collect_top_level_imports(stmt.finalbody))
                for handler in stmt.handlers:
                    nodes.extend(_collect_top_level_imports(handler.body))
        return nodes

    def _extract_mods(node: ast.AST) -> list[str]:
        mods: list[str] = []
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if base:
                mods.append(base)
            for alias in node.names:
                if alias.name != "*":
                    mods.append(f"{base}.{alias.name}" if base else alias.name)
        return mods

    for py_file in py_files:
        rel = py_file.relative_to(pkg_root).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

        for imp_node in _collect_top_level_imports(tree.body):
            for mod_name in _extract_mods(imp_node):
                for bad in forbidden_top_level:
                    assert mod_name != bad and not mod_name.startswith(f"{bad}."), (
                        f"Forbidden top-level import {mod_name!r} in {rel}"
                    )

        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for mod_name in _extract_mods(node):
                segments = [seg for seg in mod_name.split(".") if seg]
                assert "manga_translator_cli" not in segments, (
                    f"Forbidden CLI import {mod_name!r} in {rel}"
                )
                assert "engines.mtu" not in mod_name and not (
                    len(segments) >= 2 and any(
                        segments[i] == "engines" and segments[i + 1] == "mtu"
                        for i in range(len(segments) - 1)
                    )
                ), f"Forbidden engines.mtu import {mod_name!r} in {rel}"


def test_phase4_architecture_boundaries_ast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Phase 4 verification: global AST layering boundaries, PEP 420 namespace, --engine CLI, doctor & config UI."""
    import ast
    from click.testing import CliRunner
    from cli_anything.manga_translator.manga_translator_cli import cli
    from cli_anything.manga_translator.diagnostics import doctor as diag_doctor
    from cli_anything.manga_translator.ui import config_ui as ui_config
    from cli_anything.manga_translator.engines import registry as engine_registry

    pkg_root = Path(__file__).resolve().parent.parent

    # 1. PEP 420 namespace package check: agent-harness/cli_anything/__init__.py MUST NOT exist
    assert not (pkg_root.parent / "__init__.py").exists(), (
        "PEP 420 namespace violation: cli_anything/__init__.py must not exist"
    )

    layered_pkgs = [
        "contracts",
        "infra",
        "engines",
        "translators",
        "pipeline",
        "diagnostics",
        "ui",
        "cli",
    ]
    forbidden_top_level = {
        "torch",
        "cv2",
        "numpy",
        "tqdm",
        "einops",
        "PIL",
        "manga_translator.config",
    }

    def _collect_top_level_imports(stmts: list[ast.stmt]) -> list[ast.AST]:
        nodes: list[ast.AST] = []
        for stmt in stmts:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                nodes.append(stmt)
            elif isinstance(stmt, ast.If):
                nodes.extend(_collect_top_level_imports(stmt.body))
                nodes.extend(_collect_top_level_imports(stmt.orelse))
            elif isinstance(stmt, ast.Try):
                nodes.extend(_collect_top_level_imports(stmt.body))
                nodes.extend(_collect_top_level_imports(stmt.orelse))
                nodes.extend(_collect_top_level_imports(stmt.finalbody))
                for handler in stmt.handlers:
                    nodes.extend(_collect_top_level_imports(handler.body))
        return nodes

    def _extract_mods(node: ast.AST) -> list[str]:
        mods: list[str] = []
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if base:
                mods.append(base)
            for alias in node.names:
                if alias.name != "*":
                    mods.append(f"{base}.{alias.name}" if base else alias.name)
        return mods

    def _has_pkg_segment(mod_name: str, pkg_name: str) -> bool:
        parts = [p for p in mod_name.split(".") if p]
        return pkg_name in parts

    for layer in layered_pkgs:
        layer_dir = pkg_root / layer
        assert layer_dir.is_dir(), f"Missing expected package directory: {layer}"
        py_files = sorted(layer_dir.rglob("*.py"))
        assert py_files, f"No Python files found in {layer}/"

        for py_file in py_files:
            rel = py_file.relative_to(pkg_root).as_posix()
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

            # Top-level heavy/ML import ban across all 8 layered packages
            for imp_node in _collect_top_level_imports(tree.body):
                for mod_name in _extract_mods(imp_node):
                    for bad in forbidden_top_level:
                        assert mod_name != bad and not mod_name.startswith(f"{bad}."), (
                            f"Forbidden top-level import {mod_name!r} in {rel}"
                        )

            # Layer dependency checks across all imports in the file
            for node in ast.walk(tree):
                if not isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                for mod_name in _extract_mods(node):
                    segments = [seg for seg in mod_name.split(".") if seg]

                    if layer in {"contracts", "infra"}:
                        for upper in ("engines", "translators", "pipeline", "ui", "diagnostics", "cli"):
                            assert not _has_pkg_segment(mod_name, upper), (
                                f"Layer violation: {rel} must not import {upper!r} ({mod_name!r})"
                            )

                    if layer == "engines":
                        assert not _has_pkg_segment(mod_name, "translators"), (
                            f"Layer violation: {rel} must not import 'translators' ({mod_name!r})"
                        )

                    if layer == "translators":
                        assert not _has_pkg_segment(mod_name, "engines"), (
                            f"Layer violation: {rel} must not import 'engines' ({mod_name!r})"
                        )

                    if layer == "pipeline":
                        assert "manga_translator_cli" not in segments, (
                            f"Layer violation: {rel} must not import manga_translator_cli ({mod_name!r})"
                        )
                        assert not _has_pkg_segment(mod_name, "cli"), (
                            f"Layer violation: {rel} must not import 'cli' ({mod_name!r})"
                        )
                        assert "engines.mtu" not in mod_name and not (
                            len(segments) >= 2 and any(
                                segments[i] == "engines" and segments[i + 1] == "mtu"
                                for i in range(len(segments) - 1)
                            )
                        ), f"Layer violation: {rel} must not directly import engines.mtu ({mod_name!r})"

    # 2. CLI pipeline run --help exposes --engine
    runner = CliRunner()
    res = runner.invoke(cli, ["pipeline", "run", "--help"])
    assert res.exit_code == 0, res.output
    assert "--engine" in res.output

    # 3. Diagnostics doctor includes engine health check
    engine_check = diag_doctor._check_engine(tmp_path, {"engine": "mtu"})
    assert engine_check["name"] == "engine"
    assert engine_check["status"] == "ok"
    assert engine_check["details"]["engine"] == "mtu"
    assert "mtu" in engine_check["details"]["available_engines"]

    # 4. Config UI schema dynamically includes agent_cli.engine choices from engines.registry
    schema = ui_config.build_config_ui_schema()
    engine_field = next(p for p in schema["params"] if p["name"] == "agent_cli.engine")
    assert engine_field["choices"] == engine_registry.list_engines()
    assert "mtu" in engine_field["choices"]


def test_phase_c_koharu_launcher_single_arg_and_backup_recovery(tmp_path: Path, monkeypatch: Any) -> None:
    """Fix #9 & #10: no hardcoded D:\\KoharuApp path, 1 CLI arg to koharu.exe, crash backup recovery."""
    import subprocess
    from cli_anything.koharu.core.mcp_client import KoharuMcpClient
    from cli_anything.manga_translator.engines.koharu import launcher as launcher_mod
    from cli_anything.manga_translator.engines.koharu.launcher import (
        KoharuConfigOverlay,
        ensure_koharu_ready,
        recover_koharu_config_backup,
    )

    launcher_src = Path(launcher_mod.__file__).read_text(encoding="utf-8")
    assert "D:\\KoharuApp" not in launcher_src

    # Backup write + normal restore + crash recovery
    cfg_path = tmp_path / "config.toml"
    original_content = b'[pipeline.translator]\nprovider = "deepseek"\n'
    cfg_path.write_bytes(original_content)
    backup_path = tmp_path / ".config.toml.bridge_backup"

    with KoharuConfigOverlay(config_path=cfg_path, bridge_port=18799, target_lang="CHS") as overlay:
        assert backup_path.is_file()
        assert backup_path.read_bytes() == original_content
        assert b"18799" in cfg_path.read_bytes()
    assert overlay.restored is True
    assert not backup_path.exists()
    assert cfg_path.read_bytes() == original_content

    # Simulate abrupt crash leaving patched config + orphaned backup
    cfg_path.write_bytes(b'[providers.openai-compatible]\nbase_url = "http://127.0.0.1:18799/v1"\n')
    backup_path.write_bytes(original_content)
    assert recover_koharu_config_backup(cfg_path) is True
    assert cfg_path.read_bytes() == original_content
    assert not backup_path.exists()
    assert recover_koharu_config_backup(cfg_path) is False

    # ensure_koharu_ready passes only abs_image_paths[0] even when 3 images are given
    img1 = tmp_path / "001.png"
    img2 = tmp_path / "002.png"
    img3 = tmp_path / "003.png"
    for p in (img1, img2, img3):
        p.write_bytes(b"png")
    fake_bin = tmp_path / "koharu.exe"
    fake_bin.write_bytes(b"stub")

    state: dict[str, Any] = {"project_open": False, "pages": []}
    server, srv_thread, mcp_port = _start_fake_koharu_mcp_server(state)
    launched_cmds: list[list[str]] = []

    def _fake_popen(cmd: list[str], **kwargs: Any) -> Any:
        launched_cmds.append(list(cmd))
        state["project_open"] = True
        state["pages"] = [{"id": "page_1", "path": str(img1.resolve())}]

        class _DummyProc:
            pid = 43211

        return _DummyProc()

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    try:
        client = KoharuMcpClient(f"http://127.0.0.1:{mcp_port}/mcp", timeout_sec=5.0)
        res = ensure_koharu_ready(
            client,
            [str(img1), str(img2), str(img3)],
            koharu_bin=fake_bin,
            restart_for_config=False,
            startup_timeout_sec=5.0,
            poll_interval_sec=0.05,
        )
        assert res["launched"] is True
        assert res["page_count"] == 1
        assert len(launched_cmds) == 1
        assert launched_cmds[0] == [str(fake_bin.resolve()), str(img1.resolve())]
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=5.0)


def test_phase_c_koharu_page_id_chunked_import_and_resolution(tmp_path: Path) -> None:
    """Fix #4: chunked <=50 imports, get_page fallback matching, and no blind after_ids[-1]."""
    from cli_anything.manga_translator.engines.koharu.engine import _import_and_resolve_pages

    imgs = []
    for idx in range(55):
        p = tmp_path / f"page_{idx:03d}.png"
        p.write_bytes(b"x")
        imgs.append(str(p.resolve()))

    # Page 0 already exists in Koharu, but get_project only returns ID (no path); get_page has name.
    project_pages: list[dict[str, Any]] = [{"id": "p_existing_0"}]
    page_meta: dict[str, dict[str, Any]] = {"p_existing_0": {"id": "p_existing_0", "name": "page_000.png"}}
    import_chunks: list[list[str]] = []
    counter = {"n": 0}

    def fake_get_project(_client: Any) -> dict[str, Any]:
        return {"pages": list(project_pages)}

    def fake_extract_page_ids(payload: dict[str, Any]) -> list[Any]:
        return [p["id"] for p in payload.get("pages", [])]

    def fake_get_page(_client: Any, pid: Any) -> dict[str, Any]:
        return page_meta.get(str(pid), {})

    def fake_import_paths(_client: Any, paths: list[str]) -> dict[str, Any]:
        import_chunks.append(list(paths))
        created: list[str] = []
        for path_str in paths:
            counter["n"] += 1
            pid = f"p_new_{counter['n']}"
            project_pages.append({"id": pid})
            page_meta[pid] = {"id": pid, "name": Path(path_str).name}
            created.append(pid)
        return {"pages": created}

    core = {
        "get_project": fake_get_project,
        "extract_page_ids": fake_extract_page_ids,
        "get_page": fake_get_page,
        "import_paths": fake_import_paths,
    }

    resolved_ids, imported_count, _ = _import_and_resolve_pages(None, core, imgs, chunk_size=50)
    assert len(resolved_ids) == 55
    assert resolved_ids[0] == "p_existing_0"
    assert imported_count == 54
    assert [len(c) for c in import_chunks] == [50, 4]

    # Verify unresolved page raises RuntimeError rather than silently returning after_ids[-1]
    bad_img = str((tmp_path / "ghost.png").resolve())
    core_noop = {
        "get_project": lambda _c: {"pages": [{"id": "unrelated_1"}]},
        "extract_page_ids": fake_extract_page_ids,
        "get_page": lambda _c, _pid: {"id": "unrelated_1", "name": "other.png"},
        "import_paths": lambda _c, _paths: {},
    }
    with pytest.raises(RuntimeError, match="could not resolve page IDs"):
        _import_and_resolve_pages(None, core_noop, [bad_img], chunk_size=50)


def test_phase_c_koharu_builtin_pipeline_and_agent_rejection(tmp_path: Path, monkeypatch: Any) -> None:
    """Fix #7 & #8: Koharu builtin mode skips bridge/overlay; agent mode raises explicit error."""
    from cli_anything.manga_translator.engines.koharu import engine as koharu_eng_mod
    from cli_anything.manga_translator.engines.koharu.engine import KoharuEngine
    from cli_anything.manga_translator.pipeline import orchestrator as orch_mod

    img1 = tmp_path / "p1.png"
    img1.write_bytes(b"png")
    out_dir = tmp_path / "out"

    # Reject bridge/overlay construction in builtin mode
    def _fail_bridge(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("KoharuOpenAiBridge must not be started in builtin mode")

    def _fail_overlay(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("KoharuConfigOverlay must not be used in builtin mode")

    monkeypatch.setattr(koharu_eng_mod, "KoharuOpenAiBridge", _fail_bridge)
    monkeypatch.setattr(koharu_eng_mod, "KoharuConfigOverlay", _fail_overlay)

    state: dict[str, Any] = {
        "project_open": True,
        "pages": [{"id": "pg_1", "path": str(img1.resolve())}],
    }
    server, srv_thread, mcp_port = _start_fake_koharu_mcp_server(state)
    try:
        eng = KoharuEngine(mcp_url=f"http://127.0.0.1:{mcp_port}/mcp", auto_launch=False)
        res = eng.run_builtin_pipeline(
            [str(img1)],
            inpaint=True,
            no_render=False,
            output_dir=str(out_dir),
            output_format="png",
        )
        assert res["ok"] is True
        assert res["koharu_mode"] == "builtin"
        assert res["page_ids"] == ["pg_1"]
        assert res["stages"]["koharu_run"]["stages"] == ["detect", "recognize", "inpaint", "translate"]

        # Orchestrator rejects --via agent on non-MTU engines that do not support agent bridge
        from cli_anything.manga_translator.contracts.models import EngineCapabilities

        class _NoAgentBridgeEngine:
            name = "dummy_no_agent"

            def capabilities(self) -> EngineCapabilities:
                return EngineCapabilities(name="dummy_no_agent", supports_agent_bridge=False)

        proj = {"pages": [{"image_path": str(img1)}], "config_overrides": {}}
        with pytest.raises(ValueError, match="agent"):
            orch_mod._run_generic_engine_pipeline(
                proj,
                engine_backend=_NoAgentBridgeEngine(),
                mode="agent",
                target_lang="CHS",
                prompt_file=None,
                translate_cmd=None,
                preset="chinese_png",
                output_dir=str(out_dir),
                inpaint=True,
                no_render=False,
                pages_spec=None,
                cdp_port=9222,
                cdp_site="gemini",
                cdp_url=None,
                port=18080,
                mention="@Gemlatch",
                web_model=None,
                ui_mode=None,
                gemlatch_bin=None,
                timeout_sec=60,
                gemlatch_timeout_sec=60,
                overwrite=True,
                api_provider=None,
                api_model=None,
                api_base=None,
                koharu_mode="external",
                config_overrides=None,
            )
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=5.0)


def test_phase_c_cli_engine_flags_and_doctor_koharu_severity(tmp_path: Path, monkeypatch: Any) -> None:
    """Fix #6, #8, #11: --engine on extract/render, ignored-flag notice, and doctor severity."""
    from click.testing import CliRunner
    from cli_anything.manga_translator.cli import cmd_project, cmd_pipeline
    from cli_anything.manga_translator.cli.app import cli
    from cli_anything.manga_translator.contracts.models import HealthStatus
    from cli_anything.manga_translator.diagnostics import doctor as diag_doctor

    # 1. Doctor severity for koharu_harness_missing vs auto_launch on/off
    class _MissingHarnessEngine:
        def check_health(self) -> HealthStatus:
            return HealthStatus(
                ok=False,
                backend="koharu",
                detail="cli-anything-koharu package is not installed.",
                error="koharu_harness_missing",
                exit_code=2,
            )

    monkeypatch.setattr(diag_doctor, "get_engine", lambda name, **kw: _MissingHarnessEngine())
    chk_missing = diag_doctor._check_engine(tmp_path, {"engine": "koharu"})
    assert chk_missing["status"] == "error"
    assert "pip install -e ./koharu-harness" in (chk_missing.get("fix_hint") or "")

    class _UnreachableEngine:
        def check_health(self) -> HealthStatus:
            return HealthStatus(
                ok=False,
                backend="koharu",
                detail="MCP connection refused",
                error="connection_error",
                exit_code=1,
            )

    monkeypatch.setattr(diag_doctor, "get_engine", lambda name, **kw: _UnreachableEngine())
    chk_auto_on = diag_doctor._check_engine(tmp_path, {"engine": "koharu", "koharu_auto_launch": True})
    assert chk_auto_on["status"] == "warn"
    chk_auto_off = diag_doctor._check_engine(tmp_path, {"engine": "koharu", "koharu_auto_launch": False})
    assert chk_auto_off["status"] == "error"

    # 2. extract run / render inpaint / render run pass --engine and tolerate log_file=None
    img1 = tmp_path / "001.png"
    img1.write_bytes(b"png")
    seen_engines: list[tuple[str, str]] = []

    monkeypatch.setattr(cmd_project, "load_cli_config", lambda: {"engine": "mtu"})
    monkeypatch.setattr(
        cmd_project,
        "run_extract",
        lambda proj, **kw: (seen_engines.append(("extract", kw["engine"])), {"ok": True, "processed": 1, "failed": 0, "log_file": None})[1],
    )
    monkeypatch.setattr(
        cmd_project,
        "run_inpaint",
        lambda proj, **kw: (seen_engines.append(("inpaint", kw["engine"])), {"ok": True, "processed": 1, "failed": 0, "log_file": None})[1],
    )
    monkeypatch.setattr(
        cmd_project,
        "render_pages",
        lambda proj, **kw: (seen_engines.append(("render", kw["engine"])), {"ok": True, "processed": 1, "failed": 0, "log_file": None})[1],
    )

    runner = CliRunner()
    r1 = runner.invoke(cli, ["extract", "run", str(img1), "--engine", "koharu"])
    assert r1.exit_code == 0, r1.output
    r2 = runner.invoke(cli, ["render", "inpaint", str(img1), "--engine", "koharu"])
    assert r2.exit_code == 0, r2.output
    r3 = runner.invoke(cli, ["render", "run", str(img1), "--engine", "koharu"])
    assert r3.exit_code == 0, r3.output
    assert seen_engines == [("extract", "koharu"), ("inpaint", "koharu"), ("render", "koharu")]

    # 3. pipeline run --engine koharu emits notice when MTU-only flags are passed
    monkeypatch.setattr(cmd_pipeline, "run_pipeline", lambda *a, **kw: {"ok": True, "via": "cdp", "engine": "koharu", "stages": {}})
    r4 = runner.invoke(
        cli,
        ["pipeline", "run", str(img1), "--engine", "koharu", "--via", "cdp", "--batch-pages", "4", "--concurrent"],
    )
    assert r4.exit_code == 0, r4.output
    assert "--batch-pages" in r4.output and "--concurrent" in r4.output


def test_koharu_phase_c_audit_fixes(tmp_path: Path, monkeypatch: Any) -> None:
    """Comprehensive Phase C2 regression test covering fixes #4, #6, #7, #9, #10, #11."""
    import subprocess
    from click.testing import CliRunner
    from cli_anything.koharu.core.mcp_client import KoharuMcpClient
    from cli_anything.manga_translator.cli import cmd_project
    from cli_anything.manga_translator.cli.app import cli
    from cli_anything.manga_translator.contracts.models import HealthStatus
    from cli_anything.manga_translator.diagnostics import doctor as diag_doctor
    from cli_anything.manga_translator.engines.koharu import engine as koharu_eng_mod
    from cli_anything.manga_translator.engines.koharu.engine import (
        _extract_created_page_ids,
        _import_and_resolve_pages,
        _match_pages_via_get_page,
    )
    from cli_anything.manga_translator.engines.koharu.launcher import (
        ensure_koharu_ready,
        get_backup_path,
        recover_koharu_config_backup,
    )
    from cli_anything.manga_translator.pipeline import orchestrator as orch_mod

    # 1. Realistic Koharu 0.127.2 get_project (no path/name) + get_page stem matching + Change.created IDs
    img_001 = tmp_path / "001.png"
    img_002 = tmp_path / "002.png"
    img_001.write_bytes(b"png1")
    img_002.write_bytes(b"png2")

    assert _extract_created_page_ids({"created": [{"kind": "page", "id": "p2"}]}) == ["p2"]
    assert _extract_created_page_ids({"imported": ["p3"]}) == ["p3"]

    proj_pages: list[dict[str, Any]] = [{"id": "p1", "texts": 0, "translated": 0}]
    page_docs: dict[str, dict[str, Any]] = {"p1": {"id": "p1", "name": "001"}}
    imported_calls: list[list[str]] = []

    def _get_project(_client: Any) -> dict[str, Any]:
        return {"pages": list(proj_pages)}

    def _extract_ids(payload: dict[str, Any]) -> list[Any]:
        return [p["id"] for p in payload.get("pages", [])]

    def _get_page(_client: Any, pid: Any) -> dict[str, Any]:
        return page_docs.get(str(pid), {})

    def _import_paths(_client: Any, paths: list[str]) -> dict[str, Any]:
        imported_calls.append(list(paths))
        proj_pages.append({"id": "p2", "texts": 0, "translated": 0})
        proj_pages.append({"id": "p_other_tail", "texts": 0, "translated": 0})
        return {"created": [{"kind": "page", "id": "p2"}]}

    matched_direct = _match_pages_via_get_page(None, _get_page, ["p1"], [str(img_001.resolve())])
    assert matched_direct[str(img_001.resolve())] == "p1"

    core_fake = {
        "get_project": _get_project,
        "extract_page_ids": _extract_ids,
        "get_page": _get_page,
        "import_paths": _import_paths,
    }
    resolved_ids, imp_count, _ = _import_and_resolve_pages(
        None,
        core_fake,
        [str(img_001.resolve()), str(img_002.resolve())],
    )
    assert resolved_ids == ["p1", "p2"]
    assert imp_count == 1
    assert imported_calls == [[str(img_002.resolve())]]

    # 2. --engine koharu --via builtin end-to-end without starting bridge or touching config.toml
    out_dir = tmp_path / "builtin_out"
    monkeypatch.setattr(
        koharu_eng_mod,
        "KoharuOpenAiBridge",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("bridge must not start in builtin mode")),
    )
    monkeypatch.setattr(
        koharu_eng_mod,
        "KoharuConfigOverlay",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("config overlay must not run in builtin mode")),
    )

    mcp_state: dict[str, Any] = {
        "project_open": True,
        "pages": [{"id": "pg_builtin", "path": str(img_001.resolve())}],
    }
    server, srv_thread, mcp_port = _start_fake_koharu_mcp_server(mcp_state)
    try:
        proj = {"pages": [{"image_path": str(img_001)}], "config_overrides": {}}
        builtin_res = orch_mod.run_pipeline(
            proj,
            engine="koharu",
            via="builtin",
            output_dir=str(out_dir),
            inpaint=True,
            no_render=False,
            koharu_mcp_url=f"http://127.0.0.1:{mcp_port}/mcp",
            koharu_auto_launch=False,
        )
        assert builtin_res["ok"] is True
        assert builtin_res["engine"] == "koharu"
        assert builtin_res["via"] == "builtin"
        assert builtin_res["koharu_mode"] == "builtin"
        assert builtin_res["page_ids"] == ["pg_builtin"]

        # 3. Non-MTU engine without supports_agent_bridge gives clear actionable guidance for --via agent
        from cli_anything.manga_translator.contracts.models import EngineCapabilities

        class _NoAgentEngine:
            name = "dummy_no_agent"

            def capabilities(self) -> EngineCapabilities:
                return EngineCapabilities(name="dummy_no_agent", supports_agent_bridge=False)

        orig_resolve = orch_mod.resolve_engine_backend
        monkeypatch.setattr(
            orch_mod,
            "resolve_engine_backend",
            lambda name, **kw: _NoAgentEngine() if name == "dummy_no_agent" else orig_resolve(name, **kw),
        )
        with pytest.raises(ValueError) as exc_info:
            orch_mod.run_pipeline(
                proj,
                engine="dummy_no_agent",
                via="agent",
                koharu_mcp_url=f"http://127.0.0.1:{mcp_port}/mcp",
                koharu_auto_launch=False,
            )
        msg = str(exc_info.value)
        assert "agent" in msg and "--engine mtu" in msg and "--via cdp" in msg
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=5.0)

    # 4. extract run / render inpaint / render run --engine koharu passthrough + missing log_file
    seen_stage_engines: list[tuple[str, str]] = []
    monkeypatch.setattr(cmd_project, "load_cli_config", lambda: {"engine": "mtu"})
    monkeypatch.setattr(
        cmd_project,
        "run_extract",
        lambda p, **kw: (seen_stage_engines.append(("extract", kw["engine"])), {"ok": True, "processed": 1, "failed": 0})[1],
    )
    monkeypatch.setattr(
        cmd_project,
        "run_inpaint",
        lambda p, **kw: (seen_stage_engines.append(("inpaint", kw["engine"])), {"ok": True, "processed": 1, "failed": 0})[1],
    )
    monkeypatch.setattr(
        cmd_project,
        "render_pages",
        lambda p, **kw: (seen_stage_engines.append(("render", kw["engine"])), {"ok": True, "processed": 1, "failed": 0})[1],
    )
    runner = CliRunner()
    for cmd_args in (
        ["extract", "run", str(img_001), "--engine", "koharu"],
        ["render", "inpaint", str(img_001), "--engine", "koharu"],
        ["render", "run", str(img_001), "--engine", "koharu"],
    ):
        res_cli = runner.invoke(cli, cmd_args)
        assert res_cli.exit_code == 0, res_cli.output
        assert "log=-" in res_cli.output
    assert seen_stage_engines == [("extract", "koharu"), ("inpaint", "koharu"), ("render", "koharu")]

    # 5. KoharuConfigOverlay crash backup recovery (existing + non-existent marker) & single-arg launch
    cfg_existing = tmp_path / "existing_config.toml"
    orig_bytes = b'[pipeline.translator]\nmodel = "deepseek/deepseek-chat"\n'
    cfg_existing.write_bytes(orig_bytes)
    bkp_existing = get_backup_path(cfg_existing)
    bkp_existing.write_bytes(orig_bytes)
    cfg_existing.write_bytes(b'[providers.openai-compatible]\nbase_url = "http://127.0.0.1:18787/v1"\n')
    assert recover_koharu_config_backup(cfg_existing) is True
    assert cfg_existing.read_bytes() == orig_bytes
    assert not bkp_existing.exists()

    cfg_missing = tmp_path / "new_config.toml"
    bkp_missing = get_backup_path(cfg_missing)
    cfg_missing.write_bytes(b'[providers.openai-compatible]\nbase_url = "http://127.0.0.1:18787/v1"\n')
    bkp_missing.write_bytes(b'{"__koharu_bridge_existed__": false}')
    assert recover_koharu_config_backup(cfg_missing) is True
    assert not cfg_missing.exists()
    assert not bkp_missing.exists()

    fake_bin = tmp_path / "koharu.exe"
    fake_bin.write_bytes(b"bin")
    launch_state: dict[str, Any] = {"project_open": False, "pages": []}
    server2, srv_thread2, mcp_port2 = _start_fake_koharu_mcp_server(launch_state)
    popen_cmds: list[list[str]] = []

    def _fake_popen2(cmd: list[str], **kwargs: Any) -> Any:
        popen_cmds.append(list(cmd))
        launch_state["project_open"] = True
        launch_state["pages"] = [{"id": "p1", "path": str(img_001.resolve())}]
        return type("_P", (), {"pid": 9999})()

    monkeypatch.setattr(subprocess, "Popen", _fake_popen2)
    try:
        c2 = KoharuMcpClient(f"http://127.0.0.1:{mcp_port2}/mcp", timeout_sec=5.0)
        ready = ensure_koharu_ready(
            c2,
            [str(img_001), str(img_002)],
            koharu_bin=fake_bin,
            restart_for_config=False,
            startup_timeout_sec=5.0,
            poll_interval_sec=0.05,
        )
        assert ready["launched"] is True
        assert popen_cmds == [[str(fake_bin.resolve()), str(img_001.resolve())]]
    finally:
        server2.shutdown()
        server2.server_close()
        srv_thread2.join(timeout=5.0)

    # 6. doctor._check_engine returns error when koharu_harness_missing
    class _MissingHarness:
        def check_health(self) -> HealthStatus:
            return HealthStatus(
                ok=False,
                backend="koharu",
                detail="cli-anything-koharu missing",
                error="koharu_harness_missing",
                exit_code=2,
            )

    monkeypatch.setattr(diag_doctor, "get_engine", lambda name, **kw: _MissingHarness())
    chk = diag_doctor._check_engine(tmp_path, {"engine": "koharu"})
    assert chk["status"] == "error"
    assert "pip install -e ./koharu-harness" in (chk.get("fix_hint") or "")

