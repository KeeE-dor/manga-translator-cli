from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from cli_anything.manga_translator import manga_translator_cli as cli_mod
from cli_anything.manga_translator.core.project import (
    create_project,
    open_project,
    parse_pages_spec,
    save_project,
)
from cli_anything.manga_translator.core.styles import (
    apply_preset_to_page,
    load_style_presets,
)
from cli_anything.manga_translator.tests.helpers import (
    _make_two_page_workspace,
    _write_dummy_image,
    _write_page_json,
)
from click.testing import CliRunner


def test_load_style_presets_from_repo_config(tmp_path: Path) -> None:
    cfg = tmp_path / "config" / "config.json"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        json.dumps({"app": {"saved_style_presets": {"narrator": {"font_size": 28, "font_color": "#112233"}}}}),
        encoding="utf-8",
    )
    presets = load_style_presets(repo_root=tmp_path)
    assert "narrator" in presets
    assert presets["narrator"]["font_size"] == 28


def test_apply_preset_to_page_selected_and_all(tmp_path: Path) -> None:
    _proj, _p0, _p1, j0, _j1 = _make_two_page_workspace(tmp_path)
    presets = {"shout": {"font_color": "#ff0000", "font_size": 42}}

    res_sel = apply_preset_to_page(j0, [0], "shout", presets, all_regions=False)
    assert res_sel["regions_updated"] == 1
    regs = next(iter(json.loads(j0.read_text(encoding="utf-8")).values()))["regions"]
    assert regs[0]["fg_colors"] == [255, 0, 0]
    assert "fg_colors" not in regs[1]

    res_all = apply_preset_to_page(j0, [], "shout", presets, all_regions=True)
    assert res_all["regions_updated"] == 3
    regs_all = next(iter(json.loads(j0.read_text(encoding="utf-8")).values()))["regions"]
    assert all(r["font_size"] == 42 for r in regs_all)


def test_apply_preset_missing_raises(tmp_path: Path) -> None:
    _proj, _p0, _p1, j0, _j1 = _make_two_page_workspace(tmp_path)
    with pytest.raises(ValueError, match="not found"):
        apply_preset_to_page(j0, [0], "missing_preset", {})


def test_cli_help_lists_all_command_groups() -> None:
    runner = CliRunner()
    res = runner.invoke(cli_mod.cli, ["--help"])
    assert res.exit_code == 0
    for grp in ("project", "config", "extract", "translate", "text", "region", "style", "render", "pipeline", "session", "repl"):
        assert grp in res.output


def test_cli_project_new_info_status_profiles_json(tmp_path: Path) -> None:
    ch_dir = tmp_path / "ch01"
    _write_dummy_image(ch_dir / "1.png")
    proj_file = tmp_path / "proj.json"
    runner = CliRunner()

    r_new = runner.invoke(cli_mod.cli, ["--json", "project", "new", str(ch_dir), "-o", str(proj_file)])
    assert r_new.exit_code == 0
    assert json.loads(r_new.output)["page_count"] == 1

    r_info = runner.invoke(cli_mod.cli, ["--json", "--project", str(proj_file), "project", "info"])
    assert r_info.exit_code == 0
    assert json.loads(r_info.output)["ok"] is True

    r_status = runner.invoke(cli_mod.cli, ["--json", "--project", str(proj_file), "project", "status"])
    assert r_status.exit_code == 0
    assert json.loads(r_status.output)["pages"][0]["status"] == "pending"

    r_prof = runner.invoke(cli_mod.cli, ["--json", "project", "profiles"])
    assert r_prof.exit_code == 0
    assert len(json.loads(r_prof.output)["profiles"]) >= 4


def test_cli_config_set_unset_autosave_and_dry_run(tmp_path: Path) -> None:
    ch_dir = tmp_path / "ch01"
    _write_dummy_image(ch_dir / "1.png")
    proj_file = tmp_path / "proj.json"
    runner = CliRunner()

    runner.invoke(cli_mod.cli, ["--json", "project", "new", str(ch_dir), "-o", str(proj_file)])

    r_set = runner.invoke(cli_mod.cli, ["--json", "--project", str(proj_file), "config", "set", "ocr.ocr", "baberu_ocr"])
    assert r_set.exit_code == 0
    assert json.loads(proj_file.read_text(encoding="utf-8"))["config_overrides"]["ocr"]["ocr"] == "baberu_ocr"

    r_dry = runner.invoke(
        cli_mod.cli,
        ["--json", "--dry-run", "--project", str(proj_file), "config", "set", "ocr.ocr", "should_not_save"],
    )
    assert r_dry.exit_code == 0
    assert json.loads(proj_file.read_text(encoding="utf-8"))["config_overrides"]["ocr"]["ocr"] == "baberu_ocr"

    r_unset = runner.invoke(cli_mod.cli, ["--json", "--project", str(proj_file), "config", "unset", "ocr.ocr"])
    assert r_unset.exit_code == 0
    assert json.loads(r_unset.output)["removed"] is True
    assert "ocr" not in json.loads(proj_file.read_text(encoding="utf-8"))["config_overrides"].get("ocr", {})


def test_cli_text_export_output_json_compact_receipt(tmp_path: Path) -> None:
    proj, *_ = _make_two_page_workspace(tmp_path)
    proj_file = tmp_path / "proj.json"
    save_project(proj, proj_file)
    out_tsv = tmp_path / "manifest.tsv"
    runner = CliRunner()

    r_file = runner.invoke(cli_mod.cli, ["--json", "--project", str(proj_file), "text", "export", "-o", str(out_tsv)])
    assert r_file.exit_code == 0
    receipt = json.loads(r_file.output)
    assert set(receipt.keys()) == {
        "ok",
        "output_file",
        "pages",
        "total_candidates",
        "dedup_count",
        "dedup_saved_regions",
        "punct_skipped",
    }
    assert "tsv" not in receipt and "entries" not in receipt
    assert out_tsv.is_file()

    r_full = runner.invoke(cli_mod.cli, ["--json", "--project", str(proj_file), "text", "export"])
    assert r_full.exit_code == 0
    full_payload = json.loads(r_full.output)
    assert "tsv" in full_payload and "entries" in full_payload


def test_cli_text_export_and_apply_stdin(tmp_path: Path) -> None:
    proj, _p0, _p1, j0, j1 = _make_two_page_workspace(tmp_path)
    proj_file = tmp_path / "proj.json"
    save_project(proj, proj_file)
    runner = CliRunner()

    r_exp = runner.invoke(cli_mod.cli, ["--json", "--project", str(proj_file), "text", "export"])
    assert r_exp.exit_code == 0

    patch_tsv = "#D\nD0\t早安\n#P0\n2\t一行\\n二行\n#P1\n1\t走咯\n"
    r_app = runner.invoke(cli_mod.cli, ["--json", "--project", str(proj_file), "text", "apply", "-"], input=patch_tsv)
    assert r_app.exit_code == 0
    assert json.loads(r_app.output)["regions_updated"] == 4

    e0 = next(iter(json.loads(j0.read_text(encoding="utf-8")).values()))
    e1 = next(iter(json.loads(j1.read_text(encoding="utf-8")).values()))
    assert e0["regions"][0]["translation"] == "早安"
    assert e1["regions"][1]["translation"] == "走咯"


def test_cli_text_apply_missing_file_errors(tmp_path: Path) -> None:
    proj, *_ = _make_two_page_workspace(tmp_path)
    proj_file = tmp_path / "proj.json"
    save_project(proj, proj_file)
    runner = CliRunner()

    res = runner.invoke(
        cli_mod.cli,
        ["--json", "--project", str(proj_file), "text", "apply", str(tmp_path / "does_not_exist.tsv")],
    )
    assert res.exit_code == 1
    payload = json.loads(res.output)
    assert payload["ok"] is False
    assert payload["error"] == "FileNotFoundError"


def test_cli_region_set_delete_and_session_undo(tmp_path: Path) -> None:
    proj, _p0, _p1, j0, _j1 = _make_two_page_workspace(tmp_path)
    proj_file = tmp_path / "proj.json"
    save_project(proj, proj_file)
    runner = CliRunner()

    state = cli_mod._CliState()
    state.json_mode = True
    state.project_path = proj_file
    state.session.set_project(open_project(proj_file), proj_file, modified=False)

    r_set = runner.invoke(cli_mod.cli, ["region", "set", "0", "0", "--translation", "你好"], obj=state)
    assert r_set.exit_code == 0
    assert next(iter(json.loads(j0.read_text(encoding="utf-8")).values()))["regions"][0]["translation"] == "你好"

    r_del = runner.invoke(cli_mod.cli, ["region", "delete", "0", "1"], obj=state)
    assert r_del.exit_code == 0
    assert len(next(iter(json.loads(j0.read_text(encoding="utf-8")).values()))["regions"]) == 2

    r_undo = runner.invoke(cli_mod.cli, ["session", "undo"], obj=state)
    assert r_undo.exit_code == 0
    restored = next(iter(json.loads(j0.read_text(encoding="utf-8")).values()))
    assert len(restored["regions"]) == 3
    assert restored["regions"][0]["translation"] == "你好"
    assert restored["regions"][1]["text"] == "…！？"


def test_cli_auto_project_creation_on_inputs(tmp_path: Path) -> None:
    ch_dir = tmp_path / "ch_auto"
    img = _write_dummy_image(ch_dir / "1.png")
    auto_proj = ch_dir / "manga_translator_work" / "cli_project.json"
    runner = CliRunner()
    fake_stage = {"ok": True, "processed": 1, "failed": 0, "log_file": "dummy.log", "items": []}
    fake_pipe = {"ok": True, "via": "gemlatch", "stages": {"extract": fake_stage}}

    with (
        patch.object(cli_mod, "run_extract", return_value=fake_stage),
        patch.object(cli_mod, "run_inpaint", return_value=fake_stage),
        patch.object(cli_mod, "render_pages", return_value=fake_stage),
        patch.object(cli_mod, "run_pipeline", return_value=fake_pipe),
    ):
        r_ext = runner.invoke(cli_mod.cli, ["--json", "extract", "run", str(img)])
        assert r_ext.exit_code == 0
        assert auto_proj.is_file()

        r_inp = runner.invoke(cli_mod.cli, ["--json", "render", "inpaint", str(ch_dir)])
        assert r_inp.exit_code == 0

        r_rnd = runner.invoke(cli_mod.cli, ["--json", "render", "run", str(ch_dir)])
        assert r_rnd.exit_code == 0

        r_pip = runner.invoke(cli_mod.cli, ["--json", "pipeline", "run", str(ch_dir), "--via", "gemlatch", "--no-render"])
        assert r_pip.exit_code == 0


def test_cli_batch_pages_and_max_retries_defaults_in_help() -> None:
    runner = CliRunner()
    for cmd in (["pipeline", "run", "--help"], ["translate", "gemlatch", "--help"]):
        res = runner.invoke(cli_mod.cli, cmd)
        assert res.exit_code == 0
        assert "--batch-pages" in res.output
        assert "5" in res.output
        assert "--max-retries" in res.output
        assert "3" in res.output


def test_cli_config_dual_defaults_and_exclusivity(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.cli_config import (
        load_cli_config,
        save_cli_config,
        validate_cli_mode_exclusivity,
    )

    repo_root = tmp_path / "repo"
    cfg_dir = repo_root / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config-example.json").write_text(
        json.dumps({"agent_cli": {"via": "agent", "self_translate": True, "batch_pages": 5}}),
        encoding="utf-8",
    )

    # Without user config.json -> example defaults to via=agent (legacy self_translate stripped)
    cfg_github = load_cli_config(repo_root)
    assert cfg_github["via"] == "agent"
    assert "self_translate" not in cfg_github

    # With local config.json -> agent_cli overrides example
    save_cli_config({"via": "gemlatch", "self_translate": False, "batch_pages": 7}, repo_root)
    cfg_local = load_cli_config(repo_root)
    assert cfg_local["via"] == "gemlatch"
    assert "self_translate" not in cfg_local
    assert cfg_local["batch_pages"] == 7

    # Legacy cli_config.json fallback read
    legacy_root = tmp_path / "legacy_repo"
    (legacy_root / "config").mkdir(parents=True)
    (legacy_root / "config" / "cli_config.json").write_text(
        json.dumps({"via": "api", "self_translate": False, "batch_pages": 9}),
        encoding="utf-8",
    )
    cfg_legacy = load_cli_config(legacy_root)
    assert cfg_legacy["via"] == "api"
    assert cfg_legacy["batch_pages"] == 9

    # save_engine_config preserves agent_cli and save_cli_config preserves engine sections
    from cli_anything.manga_translator.core.engine_params import load_engine_config, save_engine_config

    save_engine_config({"force_simple_sort": True}, repo_root)
    assert load_cli_config(repo_root)["via"] == "gemlatch"
    assert load_engine_config(repo_root)["force_simple_sort"] is True
    assert "agent_cli" not in load_engine_config(repo_root)

    # Mutual exclusion checks
    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_cli_mode_exclusivity(
            via="gemlatch", self_translate=True, via_from_cli=True, self_translate_from_cli=True
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_cli_mode_exclusivity(
            via="agent",
            self_translate=True,
            via_from_cli=True,
            self_translate_from_cli=False,
            explicit_gemlatch_opts=["mention"],
        )
    with pytest.raises(ValueError, match="cannot be combined"):
        validate_cli_mode_exclusivity(
            via="agent", self_translate=False, via_from_cli=True, self_translate_from_cli=True
        )
    # Single CLI flag cleanly overrides config file
    assert validate_cli_mode_exclusivity(
        via="gemlatch", self_translate=True, via_from_cli=False, self_translate_from_cli=True
    ) == ("agent", True)


def test_cli_config_commands(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    (repo_root / "config").mkdir(parents=True)
    (repo_root / "config" / "config-example.json").write_text(
        json.dumps({"agent_cli": {"via": "agent", "self_translate": True, "batch_pages": 5}}),
        encoding="utf-8",
    )
    runner = CliRunner()
    with patch("cli_anything.manga_translator.core.cli_config.find_repo_root", return_value=repo_root):
        r_show = runner.invoke(cli_mod.cli, ["--json", "config", "cli-show"])
        assert r_show.exit_code == 0
        assert json.loads(r_show.output)["config"]["via"] == "agent"

        r_set = runner.invoke(cli_mod.cli, ["--json", "config", "cli-set", "via", "gemlatch"])
        assert r_set.exit_code == 0
        r_show2 = runner.invoke(cli_mod.cli, ["--json", "config", "cli-show"])
        assert r_show2.exit_code == 0
        cfg2 = json.loads(r_show2.output)["config"]
        assert cfg2["via"] == "gemlatch"
        assert "self_translate" not in cfg2

        r_set_idle = runner.invoke(cli_mod.cli, ["--json", "config", "cli-set", "daemon_idle_timeout", "120"])
        assert r_set_idle.exit_code == 0
        cfg3 = json.loads(runner.invoke(cli_mod.cli, ["--json", "config", "cli-show"]).output)["config"]
        assert cfg3["daemon_idle_timeout"] == 120


def test_cli_check_api_and_mode_exclusivity(tmp_path: Path, monkeypatch) -> None:
    from cli_anything.manga_translator.manga_translator_cli import cli

    runner = CliRunner()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-cli-check-secret")
    monkeypatch.setenv("OPENAI_API_BASE", "https://api.example.com/v1")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    monkeypatch.setattr(
        "cli_anything.manga_translator.core.api_translator._load_dotenv_best_effort",
        lambda _root=None: None,
    )

    r_check = runner.invoke(cli, ["--json", "translate", "check-api", "--api-provider", "openai"])
    assert r_check.exit_code == 0, r_check.output
    data = json.loads(r_check.output.strip())
    assert data["ok"] is True
    assert data["provider"] == "openai"
    assert data["has_api_key"] is True
    assert "sk-cli-check-secret" not in r_check.output

    # Mutual exclusion: --via api + --self-translate must fail
    manga_dir = tmp_path / "excl_book"
    manga_dir.mkdir()
    (manga_dir / "01.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    r_excl1 = runner.invoke(cli, ["--json", "pipeline", "run", str(manga_dir), "--via", "api", "--self-translate"])
    assert r_excl1.exit_code != 0

    # Mutual exclusion: --via api + GemLatch-only --port must fail
    r_excl2 = runner.invoke(cli, ["--json", "pipeline", "run", str(manga_dir), "--via", "api", "--port", "3006"])
    assert r_excl2.exit_code != 0


def test_cli_config_set_via_api_and_config_file_exclusivity(tmp_path: Path, monkeypatch) -> None:
    from cli_anything.manga_translator.core.cli_config import validate_cli_mode_exclusivity
    from cli_anything.manga_translator.manga_translator_cli import cli

    repo = tmp_path / "repo"
    (repo / "config").mkdir(parents=True)
    monkeypatch.setattr(
        "cli_anything.manga_translator.manga_translator_cli.load_cli_config",
        lambda: {"via": "agent", "self_translate": True},
    )
    saved_cfgs: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "cli_anything.manga_translator.manga_translator_cli.save_cli_config",
        lambda cfg: (saved_cfgs.append(dict(cfg)) or (repo / "config" / "cli_config.json")),
    )

    runner = CliRunner()
    res = runner.invoke(cli, ["--json", "config", "cli-set", "via", "api"])
    assert res.exit_code == 0, res.output
    assert saved_cfgs and saved_cfgs[0]["via"] == "api" and "self_translate" not in saved_cfgs[0]

    # Config-file exclusivity must reject via='api' + self_translate=True
    with pytest.raises(ValueError):
        validate_cli_mode_exclusivity(
            via="api",
            self_translate=True,
            via_from_cli=False,
            self_translate_from_cli=False,
        )


def test_engine_params_parsing_validation_and_persistence(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.engine_params import (
        build_engine_overrides,
        list_engine_params,
        load_engine_config,
        parse_set_override,
        reset_engine_config,
        set_engine_param,
        validate_engine_overrides,
    )

    k, v = parse_set_override("detector.detector=koharu_layout_highres")
    assert (k, v) == ("detector.detector", "koharu_layout_highres")

    k2, v2 = parse_set_override("mask_dilation_offset=32")
    assert (k2, v2) == ("mask_dilation_offset", 32)

    raw = build_engine_overrides(
        {"ocr.ocr": "hayai_ocr", "render.font_size_offset": 3, "render.rtl": False},
        ["inpainter.inpainter=lama_mpe", "kernel_size=5"],
    )
    validated = validate_engine_overrides(raw)
    assert validated["ocr"]["ocr"] == "hayai_ocr"
    assert validated["render"]["font_size_offset"] == 3
    assert validated["render"]["rtl"] is False
    assert validated["inpainter"]["inpainter"] == "lama_mpe"
    assert validated["kernel_size"] == 5

    with pytest.raises(ValueError):
        validate_engine_overrides({"detector": {"detector": "nonexistent_detector"}})

    with pytest.raises(ValueError):
        validate_engine_overrides({"unknown_section": {"foo": 1}})

    fake_repo = tmp_path / "repo"
    (fake_repo / "config").mkdir(parents=True)
    updated = set_engine_param("detector.detection_size", "1536", repo_root=fake_repo)
    assert updated["detector"]["detection_size"] == 1536
    reloaded = load_engine_config(repo_root=fake_repo)
    assert reloaded["detector"]["detection_size"] == 1536

    params = list_engine_params(section="detector", repo_root=fake_repo)
    names = {p["name"] for p in params}
    assert "detector.detector" in names
    assert "detector.detection_size" in names
    det_row = next(p for p in params if p["name"] == "detector.detection_size")
    assert det_row["current_value"] == 1536

    reset_engine_config(repo_root=fake_repo)
    assert load_engine_config(repo_root=fake_repo)["detector"]["detection_size"] == 2048


def test_cli_text_qa_and_doctor_commands(tmp_path: Path) -> None:
    from click.testing import CliRunner
    from cli_anything.manga_translator.core.doctor import format_doctor_report, run_doctor
    from cli_anything.manga_translator.manga_translator_cli import cli

    ch_dir = tmp_path / "ch_cli_qa"
    p0 = _write_dummy_image(ch_dir / "1.png")
    j0 = _write_page_json(
        p0,
        [
            {"text": "おはよう", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]},
            {"text": "行くぞ", "translation": "去吧ぞ", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]},
        ],
    )
    proj = create_project([str(ch_dir)], profile="default")
    proj["pages"][0]["json_path"] = str(j0)
    proj_file = tmp_path / "qa_proj.json"
    save_project(proj, proj_file)

    runner = CliRunner()
    res_qa = runner.invoke(cli, ["--json", "--project", str(proj_file), "text", "qa"])
    assert res_qa.exit_code == 0, res_qa.output
    qa_data = json.loads(res_qa.output)
    assert qa_data["ok"] is False
    assert qa_data["empty_count"] == 1
    assert qa_data["residual_kana_count"] == 1

    res_strict = runner.invoke(cli, ["--json", "--project", str(proj_file), "text", "qa", "--strict"])
    assert res_strict.exit_code == 2

    # Doctor check on isolated fake repo root
    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "manga_translator").mkdir(parents=True)
    (fake_repo / "config").mkdir(parents=True)
    (fake_repo / "dict").mkdir(parents=True)
    (fake_repo / "dict" / "system_prompt_hq.yaml").write_text("system_prompt: test\n", encoding="utf-8")
    (fake_repo / "agent-harness").mkdir(parents=True)
    (fake_repo / "config" / "config-example.json").write_text(
        json.dumps({"agent_cli": {"via": "agent", "self_translate": True}}), encoding="utf-8"
    )
    doc = run_doctor(repo_root=fake_repo, check_api=False, check_gemlatch=False)
    assert doc["ok"] is True
    assert doc["summary"]["error"] == 0
    rendered = format_doctor_report(doc)
    assert "manga-translator-cli doctor" in rendered
    assert "HEALTHY" in rendered

    with patch("cli_anything.manga_translator.core.doctor.find_repo_root", return_value=fake_repo):
        res_doc = runner.invoke(cli, ["--json", "doctor", "--no-api", "--no-gemlatch"])
    assert res_doc.exit_code == 0, res_doc.output
    doc_json = json.loads(res_doc.output)
    assert "checks" in doc_json and "summary" in doc_json


def test_cli_reset_unified_config_does_not_nest_engine_sections(tmp_path: Path, monkeypatch) -> None:
    from click.testing import CliRunner

    fake_repo = tmp_path / "repo"
    (fake_repo / "config").mkdir(parents=True)
    (fake_repo / "config" / "config-example.json").write_text(
        json.dumps(
            {
                "detector": {"detector": "default", "detection_size": 2048},
                "ocr": {"ocr": "48px"},
                "agent_cli": {"via": "agent", "self_translate": True, "batch_pages": 5},
            }
        ),
        encoding="utf-8",
    )
    (fake_repo / "config" / "config.json").write_text(
        json.dumps(
            {
                "detector": {"detector": "ctd", "detection_size": 1536},
                "ocr": {"ocr": "hayai_ocr"},
                "agent_cli": {"via": "gemlatch", "self_translate": False, "batch_pages": 9},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("cli_anything.manga_translator.core.cli_config.find_repo_root", lambda: fake_repo)

    runner = CliRunner()
    res = runner.invoke(cli_mod.cli, ["--json", "config", "cli-reset"])
    assert res.exit_code == 0, res.output
    data = json.loads((fake_repo / "config" / "config.json").read_text(encoding="utf-8"))
    # Engine sections must be preserved
    assert data["detector"]["detector"] == "ctd"
    assert data["ocr"]["ocr"] == "hayai_ocr"
    # agent_cli must be reset cleanly with NO nested engine keys or nested agent_cli
    assert data["agent_cli"]["via"] == "agent"
    assert data["agent_cli"]["batch_pages"] == 5
    assert "detector" not in data["agent_cli"]
    assert "ocr" not in data["agent_cli"]
    assert "agent_cli" not in data["agent_cli"]


def test_config_ui_schema_save_and_export(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.config_ui import (
        apply_config_ui_payload,
        build_config_ui_schema,
        export_config_ui_html,
    )

    fake_repo = tmp_path / "repo"
    (fake_repo / "config").mkdir(parents=True)
    schema = build_config_ui_schema(repo_root=fake_repo)
    assert any(s["id"] == "quick" for s in schema["sections"])
    assert any(p["name"] == "agent_cli.via" for p in schema["params"])
    assert any(p["name"] == "ocr.ocr" for p in schema["params"])
    from cli_anything.manga_translator.core.export import EXPORT_PRESETS

    preset_param = next(p for p in schema["params"] if p["name"] == "agent_cli.preset")
    assert preset_param["choices"] == list(EXPORT_PRESETS.keys())

    payload = dict(schema["config"])
    payload["detector"] = dict(payload["detector"], detection_size=1536)
    payload["agent_cli"] = dict(payload["agent_cli"], via="gemlatch", batch_pages=8)
    saved = apply_config_ui_payload(payload, repo_root=fake_repo)
    written = json.loads(saved.read_text(encoding="utf-8"))
    assert written["detector"]["detection_size"] == 1536
    assert written["agent_cli"]["via"] == "gemlatch"
    assert written["agent_cli"]["batch_pages"] == 8

    html_out = tmp_path / "config_ui.html"
    exported = export_config_ui_html(html_out, repo_root=fake_repo)
    html_text = exported.read_text(encoding="utf-8")
    assert "manga-translator-cli 调参面板" in html_text
    assert "__EMBEDDED_SCHEMA__" not in html_text
    assert '"detection_size": 1536' in html_text


def test_doctor_active_config_deps_checks(tmp_path: Path, monkeypatch) -> None:
    from cli_anything.manga_translator.core.doctor import _check_active_config_deps

    fake_repo = tmp_path / "repo"
    (fake_repo / "config").mkdir(parents=True)
    (fake_repo / "dict").mkdir(parents=True)
    (fake_repo / "dict" / "system_prompt_hq.yaml").write_text("system_prompt: test\n", encoding="utf-8")
    cfg_path = fake_repo / "config" / "config.json"

    # Missing prompt file + mutually exclusive trad/simp flags must report error
    cfg_path.write_text(
        json.dumps(
            {
                "detector": {"detector": "default"},
                "translator": {
                    "high_quality_prompt_path": "dict/missing_prompt.yaml",
                    "convert_to_traditional": True,
                    "convert_to_simplified": True,
                },
                "render": {"font_family": "FZHei-B01"},
            }
        ),
        encoding="utf-8",
    )
    res_err = _check_active_config_deps(fake_repo, {"prompt_file": None})
    assert res_err["status"] == "error"
    assert "missing_prompt.yaml" in res_err["summary"]
    assert "convert_to_traditional" in res_err["summary"]

    # koharu_layout_highres with missing rfdetr must report error with install hint
    cfg_path.write_text(
        json.dumps(
            {
                "detector": {"detector": "koharu_layout_highres"},
                "render": {"font_family": "FZHei-B01"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None if name == "rfdetr" else object())
    res_rfdetr = _check_active_config_deps(fake_repo, {"prompt_file": None})
    assert res_rfdetr["status"] == "error"
    assert "rfdetr" in res_rfdetr["summary"]
    assert "rfdetr==1.7.0" in res_rfdetr["fix_hint"]

    # Missing font file reports warn
    cfg_path.write_text(
        json.dumps(
            {
                "detector": {"detector": "default"},
                "render": {"font_family": "FZHei-B01"},
            }
        ),
        encoding="utf-8",
    )
    res_warn = _check_active_config_deps(fake_repo, {"prompt_file": None})
    assert res_warn["status"] == "warn"
    assert res_warn["details"]["font_found"] is False

    # Valid config with matching font file passes cleanly
    (fake_repo / "fonts").mkdir(parents=True, exist_ok=True)
    (fake_repo / "fonts" / "FZHei-B01.ttf").write_bytes(b"")
    res_ok = _check_active_config_deps(fake_repo, {"prompt_file": None})
    assert res_ok["status"] == "ok"
    assert res_ok["details"]["font_found"] is True


def test_doctor_check_gemlatch_calls_health_with_port_only(monkeypatch) -> None:
    from cli_anything.manga_translator.core import doctor as doctor_mod

    seen: dict[str, Any] = {}

    def _fake_health(port: int = 3006, timeout_sec: float = 5.0) -> dict[str, Any]:
        seen["port"] = port
        return {"ok": True, "url": f"http://127.0.0.1:{port}/health"}

    monkeypatch.setattr(doctor_mod, "find_gemlatch_binary", lambda _b=None: "/usr/bin/gemlatch")
    monkeypatch.setattr(doctor_mod, "check_gemlatch_health", _fake_health)
    res = doctor_mod._check_gemlatch({"via": "gemlatch", "port": 3100, "cdp_port": 9444})
    assert res["status"] == "ok"
    assert seen["port"] == 3100


def test_config_cli_set_rejects_deprecated_key() -> None:
    from click.testing import CliRunner
    from cli_anything.manga_translator.manga_translator_cli import cli

    runner = CliRunner()
    result = runner.invoke(cli, ["config", "cli-set", "target_lang", "ENG"])
    assert result.exit_code != 0
    assert "engine-set translator.target_lang" in result.output


def test_config_ui_post_origin_and_content_length_guards(tmp_path: Path) -> None:
    import http.client
    import threading
    from http.server import ThreadingHTTPServer
    from cli_anything.manga_translator.core.config_ui import _make_handler

    fake_repo = tmp_path / "repo"
    (fake_repo / "config").mkdir(parents=True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(fake_repo))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # Cross-origin POST rejected with 403
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/api/reset", body="{}", headers={"Origin": "http://evil.example", "Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 403

        # Negative Content-Length rejected with 400
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/api/config")
        conn.putheader("Content-Length", "-1")
        conn.putheader("Content-Type", "application/json")
        conn.endheaders()
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 400

        # Oversized Content-Length rejected with 413
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/api/config")
        conn.putheader("Content-Length", str(4 * 1024 * 1024 + 1))
        conn.putheader("Content-Type", "application/json")
        conn.endheaders()
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 413
    finally:
        server.shutdown()
        server.server_close()


def test_config_ui_rules_load_save_and_regex_validation(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.config_ui import (
        build_config_ui_schema,
        load_ui_rules,
        save_ui_rules,
    )

    fake_repo = tmp_path / "repo"
    (fake_repo / "config").mkdir(parents=True)

    save_ui_rules(
        "text_replacements",
        {"common": [], "horizontal": [], "vertical": [{"pattern": "—", "replace": "│", "regex": False}]},
        repo_root=fake_repo,
    )
    save_ui_rules(
        "rich_text_rules",
        {
            "common": [],
            "horizontal": [],
            "vertical": [
                {
                    "enabled": True,
                    "pattern": "[…～]",
                    "regex": True,
                    "style": {"transform": {"rotation": -90.0}},
                    "ruby": "",
                    "tcy": False,
                    "comment": "test",
                }
            ],
        },
        repo_root=fake_repo,
    )

    loaded = load_ui_rules(repo_root=fake_repo)
    assert loaded["text_replacements"]["data"]["vertical"][0]["replace"] == "│"
    assert loaded["rich_text_rules"]["data"]["vertical"][0]["pattern"] == "[…～]"

    schema = build_config_ui_schema(repo_root=fake_repo)
    sec_ids = [s["id"] for s in schema["sections"]]
    assert "text_replacements" in sec_ids and "rich_text_rules" in sec_ids
    assert schema["rules"]["rich_text_rules"]["data"]["vertical"][0]["regex"] is True

    with pytest.raises(ValueError, match="正则"):
        save_ui_rules(
            "rich_text_rules",
            {"common": [], "horizontal": [], "vertical": [{"pattern": "[unclosed", "regex": True}]},
            repo_root=fake_repo,
        )


def test_config_ui_aux_files_glossaries_and_fonts(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.config_ui import (
        build_config_ui_schema,
        delete_ui_glossary,
        load_aux_files,
        load_ui_glossaries,
        save_aux_file,
        save_ui_glossary,
    )

    fake_repo = tmp_path / "repo"
    (fake_repo / "config").mkdir(parents=True)

    # Aux JSON validation + save
    save_aux_file("filter_list.json", '{"contains": ["ad"], "exact": []}', repo_root=fake_repo)
    aux = load_aux_files(repo_root=fake_repo)
    assert '"ad"' in aux["filter_list.json"]["content"]
    with pytest.raises(ValueError):
        save_aux_file("filter_list.json", "[1, 2, 3]", repo_root=fake_repo)

    # Glossary save + list + delete
    save_ui_glossary("demo", "Person:\n  - original: A\n    translation: B\n", repo_root=fake_repo)
    gl = load_ui_glossaries(repo_root=fake_repo)
    assert len(gl) == 1 and gl[0]["name"] == "demo.yaml"
    schema = build_config_ui_schema(repo_root=fake_repo)
    assert any(s["id"] == "aux_files" for s in schema["sections"])
    assert any(s["id"] == "glossaries" for s in schema["sections"])
    assert delete_ui_glossary("demo.yaml", repo_root=fake_repo) is True
    assert load_ui_glossaries(repo_root=fake_repo) == []


def test_config_ui_rejects_non_local_host_header(tmp_path: Path) -> None:
    import http.client
    import threading
    from http.server import ThreadingHTTPServer
    from cli_anything.manga_translator.core.config_ui import _make_handler

    fake_repo = tmp_path / "repo"
    (fake_repo / "config").mkdir(parents=True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(fake_repo))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("GET", "/api/config", skip_host=True)
        conn.putheader("Host", "evil.example:8765")
        conn.endheaders()
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 403
    finally:
        server.shutdown()
        server.server_close()


def test_cdp_incomplete_and_cli_error_message(monkeypatch) -> None:
    import asyncio
    import sys
    import types
    import click
    from click.testing import CliRunner
    from cli_anything.manga_translator import manga_translator_cli as cli_mod
    from cli_anything.manga_translator.core import web_cdp_translator as cdp_mod

    class _FakeWsStatic:
        def __init__(self, text: str) -> None:
            self._text = text

        async def __aenter__(self) -> "_FakeWsStatic":
            return self

        async def __aexit__(self, *args: Any) -> bool:
            return False

        async def send(self, raw: str) -> None:
            msg = json.loads(raw)
            self._last_id = msg["id"]
            self._last_method = msg["method"]
            self._last_params = msg.get("params") or {}

        async def recv(self) -> str:
            if self._last_method == "Runtime.evaluate":
                expr = str(self._last_params.get("expression") or "")
                if "stopSels" in expr:
                    val: Any = {"generating": False, "count": 1, "text": self._text, "url": "https://gemini.google.com/app/inc"}
                elif "lastText" in expr:
                    val = {"count": 0, "lastText": ""}
                elif "send_js" in expr or "btn.click" in expr or "focus" in expr:
                    val = True
                elif "v.length" in expr:
                    val = 100
                elif "window.location.href" in expr:
                    val = "https://gemini.google.com/app"
                else:
                    val = "ok"
                return json.dumps({"id": self._last_id, "result": {"result": {"value": val}}})
            return json.dumps({"id": self._last_id, "result": {}})

    fake_ws_mod = types.ModuleType("websockets")
    fake_now = [0.0]

    def _adv_monotonic() -> float:
        return fake_now[0]

    async def _fast_sleep(sec: float) -> None:
        fake_now[0] += float(sec)

    monkeypatch.setitem(sys.modules, "websockets", fake_ws_mod)

    # 1. Missing <<<TRANSLATIONS_END>>> at timeout raises cdp_incomplete (exit_code=5)
    partial_no_end = "<<<TRANSLATIONS_START>>>\n# PAGE 0\n0\t你好"
    fake_ws_mod.connect = lambda *a, **kw: _FakeWsStatic(partial_no_end)
    fake_now[0] = 0.0
    with (
        patch.object(cdp_mod.time, "monotonic", side_effect=_adv_monotonic),
        patch.object(cdp_mod.asyncio, "sleep", side_effect=_fast_sleep),
        pytest.raises(cdp_mod.WebCdpError) as exc_no_end,
    ):
        asyncio.run(
            cdp_mod._run_cdp_interaction(
                "ws://127.0.0.1:9333/devtools/page/1",
                "Output between <<<TRANSLATIONS_START>>> and <<<TRANSLATIONS_END>>>",
                site_key="gemini",
                profile=cdp_mod.load_cdp_site_profile("gemini"),
                timeout_sec=2,
                continue_chat=True,
                delete_old_chat_url=None,
                attach_files=None,
            )
        )
    assert exc_no_end.value.error == "cdp_incomplete"
    assert exc_no_end.value.exit_code == 5
    assert exc_no_end.value.details["partial_len"] == len(partial_no_end)

    # 2. Unclosed code fence at timeout raises cdp_incomplete (exit_code=5)
    partial_unclosed_fence = "```text\n# PAGE 0\n0\t你好"
    fake_ws_mod.connect = lambda *a, **kw: _FakeWsStatic(partial_unclosed_fence)
    fake_now[0] = 0.0
    with (
        patch.object(cdp_mod.time, "monotonic", side_effect=_adv_monotonic),
        patch.object(cdp_mod.asyncio, "sleep", side_effect=_fast_sleep),
        pytest.raises(cdp_mod.WebCdpError) as exc_fence,
    ):
        asyncio.run(
            cdp_mod._run_cdp_interaction(
                "ws://127.0.0.1:9333/devtools/page/1",
                "translate please",
                site_key="gemini",
                profile=cdp_mod.load_cdp_site_profile("gemini"),
                timeout_sec=2,
                continue_chat=True,
                delete_old_chat_url=None,
                attach_files=None,
            )
        )
    assert exc_fence.value.error == "cdp_incomplete"
    assert exc_fence.value.exit_code == 5
    assert exc_fence.value.details["partial_len"] == len(partial_unclosed_fence)

    # 3. _handle_errors formats WebCdpError JSON with "message" (not "detail") and "details"
    @click.group()
    @click.pass_context
    def _dummy_cli(ctx: click.Context) -> None:
        st = cli_mod._CliState()
        st.json_mode = True
        st.repl_mode = False
        ctx.obj = st

    @_dummy_cli.command("boom")
    @cli_mod._handle_errors
    def _boom() -> None:
        raise cdp_mod.WebCdpError(
            "incomplete reply",
            exit_code=5,
            error="cdp_incomplete",
            details={"site": "gemini", "partial_len": 12},
        )

    res = CliRunner().invoke(_dummy_cli, ["boom"])
    assert res.exit_code == 5, res.output
    payload = json.loads(res.output)
    assert payload == {
        "ok": False,
        "error": "cdp_incomplete",
        "message": "incomplete reply",
        "exit_code": 5,
        "details": {"site": "gemini", "partial_len": 12},
    }
    assert "detail" not in payload


def test_clipped_page_range() -> None:
    assert parse_pages_spec("10000000-1", 3) == [1, 2]

