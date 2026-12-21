"""Pure synthetic unit tests for manga-translator-ui-cli (no GPU or network)."""

from __future__ import annotations

import json
import sys
import threading
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from click.testing import CliRunner


@pytest.fixture(autouse=True)
def _isolate_cli_log_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep CLI run logs out of the repository's real result/ directory during tests."""
    monkeypatch.setenv("MANGA_TRANSLATOR_LOG_DIR", str(tmp_path / "_test_logs"))
    # Pytest collection of tests under PEP 420 cli_anything/manga_translator/ can register
    # cli_anything/manga_translator as top-level sys.modules['manga_translator'] and prepend
    # agent-harness/cli_anything to sys.path, shadowing the real engine package.
    repo_str = str(Path(__file__).resolve().parents[4])
    if sys.path[:1] != [repo_str]:
        if repo_str in sys.path:
            sys.path.remove(repo_str)
        sys.path.insert(0, repo_str)
    existing = sys.modules.get("manga_translator")
    if existing is not None:
        mod_file = str(getattr(existing, "__file__", "") or "")
        if "cli_anything" in mod_file:
            sys.modules.pop("manga_translator", None)

from cli_anything.manga_translator import manga_translator_cli as cli_mod
from cli_anything.manga_translator.core import export as export_mod
from cli_anything.manga_translator.core import gemlatch_translator as gl_mod
from cli_anything.manga_translator.core.manifest import (
    apply_translations,
    export_manifest,
    is_punctuation_only,
    parse_patch_text,
)
from cli_anything.manga_translator.core.project import (
    create_project,
    list_profiles,
    open_project,
    parse_pages_spec,
    project_info,
    refresh_project_pages,
    save_project,
)
from cli_anything.manga_translator.core.session import Session, _locked_save_json
from cli_anything.manga_translator.core.styles import (
    apply_preset_to_page,
    apply_style_to_region,
    load_style_presets,
)
from cli_anything.manga_translator.utils.manga_backend import _RUNNER_SCRIPT


def _write_dummy_image(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    return path


def _write_page_json(
    img_path: Path,
    regions: list[dict[str, Any]],
    *,
    mask_raw: str = "BASE64_MASK_DATA",
    paint_overlay: str = "PAINT_LAYER",
    paste_overlays: list[dict[str, Any]] | None = None,
    skip_font_scaling: bool = True,
) -> Path:
    json_path = img_path.parent / "manga_translator_work" / "json" / f"{img_path.stem}_translations.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        str(img_path.resolve()): {
            "regions": regions,
            "mask_raw": mask_raw,
            "mask_is_refined": True,
            "paint_overlay": paint_overlay,
            "stamp_overlay": "STAMP_LAYER",
            "paste_overlays": paste_overlays if paste_overlays is not None else [{"id": "ov1"}],
            "skip_font_scaling": skip_font_scaling,
            "skip_text_replacements": True,
        }
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return json_path


def _make_two_page_workspace(tmp_path: Path) -> tuple[dict[str, Any], Path, Path, Path, Path]:
    ch_dir = tmp_path / "ch01"
    p0 = _write_dummy_image(ch_dir / "1.png")
    p1 = _write_dummy_image(ch_dir / "2.png")
    j0 = _write_page_json(
        p0,
        [
            {"text": "おはよう", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]},
            {"text": "…！？", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]},
            {"text": "一行目\n二行目", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]},
        ],
    )
    j1 = _write_page_json(
        p1,
        [
            {"text": "おはよう", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]},
            {"text": "行くぞ", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]},
        ],
    )
    proj = create_project([str(ch_dir)], profile="default")
    return proj, p0, p1, j0, j1


# ---------------------------------------------------------------------------
# project.py tests (7)
# ---------------------------------------------------------------------------


def test_project_create_save_open_roundtrip(tmp_path: Path) -> None:
    ch_dir = tmp_path / "vol1"
    _write_dummy_image(ch_dir / "01.png")
    proj_file = tmp_path / "proj.json"

    proj = create_project([str(ch_dir)], name="Vol1", profile="default")
    save_project(proj, proj_file)
    reopened = open_project(proj_file)

    assert reopened["schema_version"] == 1
    assert reopened["name"] == "Vol1"
    assert len(reopened["pages"]) == 1
    info = project_info(reopened, proj_file)
    assert info["page_count"] == 1
    assert info["status_counts"] == {"pending": 1}


def test_project_natural_sort_order(tmp_path: Path) -> None:
    ch_dir = tmp_path / "chapter"
    for name in ("10.png", "2.png", "1.png", "20.png", "3.jpg"):
        _write_dummy_image(ch_dir / name)

    proj = create_project([str(ch_dir)])
    names = [Path(p["image_path"]).name for p in proj["pages"]]
    assert names == ["1.png", "2.png", "3.jpg", "10.png", "20.png"]


def test_project_skips_chinese_and_work_subdirs(tmp_path: Path) -> None:
    ch_dir = tmp_path / "chapter"
    _write_dummy_image(ch_dir / "01.png")
    _write_dummy_image(ch_dir / "Chinese" / "01.png")
    _write_dummy_image(ch_dir / "chinese" / "02.png")
    _write_dummy_image(ch_dir / "manga_translator_work" / "inpainted" / "01_inpainted.png")
    _write_dummy_image(ch_dir / ".git" / "hidden.png")

    proj = create_project([str(ch_dir)])
    assert [Path(p["image_path"]).name for p in proj["pages"]] == ["01.png"]


def test_project_allows_chinese_as_direct_root(tmp_path: Path) -> None:
    cn_dir = tmp_path / "chapter" / "Chinese"
    _write_dummy_image(cn_dir / "01.png")
    _write_dummy_image(cn_dir / "02.png")

    proj = create_project([str(cn_dir)])
    assert [Path(p["image_path"]).name for p in proj["pages"]] == ["01.png", "02.png"]


def test_project_list_profiles_and_unknown_profile(tmp_path: Path) -> None:
    profiles = list_profiles()
    names = {p["name"] for p in profiles}
    assert {"default", "hayai_fast", "baberu_jp", "hq_blur"}.issubset(names)

    ch_dir = tmp_path / "ch"
    _write_dummy_image(ch_dir / "1.png")
    with pytest.raises(ValueError, match="Unknown profile"):
        create_project([str(ch_dir)], profile="nonexistent_profile")


def test_project_parse_pages_spec() -> None:
    assert parse_pages_spec(None, 4) == [0, 1, 2, 3]
    assert parse_pages_spec("", 4) == [0, 1, 2, 3]
    assert parse_pages_spec("2,0,1-2", 5) == [0, 1, 2]
    assert parse_pages_spec("3-1", 5) == [1, 2, 3]
    with pytest.raises(ValueError, match="matched no valid pages"):
        parse_pages_spec("9,10", 3)


def test_project_refresh_statuses(tmp_path: Path) -> None:
    ch_dir = tmp_path / "ch"
    p0 = _write_dummy_image(ch_dir / "1.png")
    proj = create_project([str(ch_dir)])
    assert proj["pages"][0]["status"] == "pending"

    _write_page_json(p0, [{"text": "A", "translation": ""}, {"text": "B", "translation": ""}])
    refresh_project_pages(proj)
    assert proj["pages"][0]["status"] == "extracted"

    _write_page_json(p0, [{"text": "A", "translation": "甲"}, {"text": "B", "translation": ""}])
    refresh_project_pages(proj)
    assert proj["pages"][0]["status"] == "partial"

    _write_page_json(p0, [{"text": "A", "translation": "甲"}, {"text": "B", "translation": "乙"}])
    refresh_project_pages(proj)
    assert proj["pages"][0]["status"] == "translated"

    _write_dummy_image(ch_dir / "Chinese" / "1.png")
    refresh_project_pages(proj)
    assert proj["pages"][0]["status"] == "rendered"


# ---------------------------------------------------------------------------
# session.py tests (4)
# ---------------------------------------------------------------------------


def test_session_snapshot_undo_redo_project_state(tmp_path: Path) -> None:
    ch_dir = tmp_path / "ch"
    _write_dummy_image(ch_dir / "1.png")
    proj = create_project([str(ch_dir)])
    sess = Session(proj, tmp_path / "proj.json")

    sess.snapshot("set_profile")
    sess.project["profile"] = "hayai_fast"
    assert sess.history()["undo"][0]["label"] == "set_profile"

    undo_res = sess.undo()
    assert undo_res["ok"] is True
    assert sess.project["profile"] == "default"

    redo_res = sess.redo()
    assert redo_res["ok"] is True
    assert sess.project["profile"] == "hayai_fast"


def test_session_undo_redo_restores_page_json_and_preserves_masks(tmp_path: Path) -> None:
    proj, _p0, _p1, j0, _j1 = _make_two_page_workspace(tmp_path)
    sess = Session(proj, tmp_path / "proj.json")

    sess.snapshot("edit_text", page_files=[j0])
    data = json.loads(j0.read_text(encoding="utf-8"))
    entry = next(iter(data.values()))
    entry["regions"][0]["translation"] = "早上好"
    _locked_save_json(j0, data)

    undo_res = sess.undo()
    assert undo_res["ok"] is True
    restored = next(iter(json.loads(j0.read_text(encoding="utf-8")).values()))
    assert restored["regions"][0]["translation"] == ""
    assert restored["mask_raw"] == "BASE64_MASK_DATA"
    assert restored["paint_overlay"] == "PAINT_LAYER"

    redo_res = sess.redo()
    assert redo_res["ok"] is True
    reapplied = next(iter(json.loads(j0.read_text(encoding="utf-8")).values()))
    assert reapplied["regions"][0]["translation"] == "早上好"


def test_session_undo_restores_deleted_region(tmp_path: Path) -> None:
    proj, _p0, _p1, j0, _j1 = _make_two_page_workspace(tmp_path)
    sess = Session(proj, tmp_path / "proj.json")

    before = next(iter(json.loads(j0.read_text(encoding="utf-8")).values()))["regions"]
    assert len(before) == 3

    sess.snapshot("region_delete:0:1", page_files=[j0])
    data = json.loads(j0.read_text(encoding="utf-8"))
    entry = next(iter(data.values()))
    entry["regions"].pop(1)
    _locked_save_json(j0, data)

    after_del = next(iter(json.loads(j0.read_text(encoding="utf-8")).values()))["regions"]
    assert len(after_del) == 2

    undo_res = sess.undo()
    assert undo_res["ok"] is True
    restored_entry = next(iter(json.loads(j0.read_text(encoding="utf-8")).values()))
    assert restored_entry["regions"] == before
    assert restored_entry["mask_raw"] == "BASE64_MASK_DATA"

    redo_res = sess.redo()
    assert redo_res["ok"] is True
    redeleted = next(iter(json.loads(j0.read_text(encoding="utf-8")).values()))["regions"]
    assert len(redeleted) == 2


def test_locked_save_json_atomic_and_concurrent(tmp_path: Path) -> None:
    target = tmp_path / "concurrent.json"
    errors: list[Exception] = []

    def writer(idx: int) -> None:
        try:
            for step in range(8):
                payload = {"worker": idx, "step": step, "items": list(range(step + 1))}
                _locked_save_json(target, payload, ensure_ascii=False, indent=2)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert "worker" in loaded and "step" in loaded and isinstance(loaded["items"], list)


# ---------------------------------------------------------------------------
# manifest.py tests (9)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("…", True),
        ("！？", True),
        ("♡", True),
        ("01", True),
        ("——", True),
        ("♪★", True),
        ("   ", True),
        ("おはよう", False),
        ("你好", False),
        ("Hello!", False),
        ("01a", False),
    ],
)
def test_is_punctuation_only_cases(text: str, expected: bool) -> None:
    assert is_punctuation_only(text) is expected


def test_export_manifest_strips_masks_and_overlays(tmp_path: Path) -> None:
    proj, *_ = _make_two_page_workspace(tmp_path)
    manifest = export_manifest(proj)
    serialized = json.dumps(manifest, ensure_ascii=False)
    for forbidden in ("mask_raw", "BASE64_MASK_DATA", "paint_overlay", "PAINT_LAYER", "paste_overlays"):
        assert forbidden not in serialized


def test_export_manifest_dedup_pool_and_punct_passthrough(tmp_path: Path) -> None:
    proj, *_ = _make_two_page_workspace(tmp_path)
    manifest = export_manifest(proj)
    assert manifest["dedup_count"] == 1
    assert manifest["dedup_saved_regions"] == 1
    assert manifest["dedup_texts"] == {"D0": "おはよう"}
    assert manifest["dedup_map"] == {"D0": [[0, 0], [1, 0]]}
    assert manifest["punct_skipped"] == 1
    assert manifest["punct_passthrough"] == {"0:1": "…！？"}
    assert "#D\nD0\tおはよう" in manifest["tsv"]
    assert "#P0" in manifest["tsv"]
    assert "#P1" in manifest["tsv"]


def test_export_manifest_untranslated_only_and_multiline_escape(tmp_path: Path) -> None:
    proj, _p0, _p1, j0, _j1 = _make_two_page_workspace(tmp_path)
    data = json.loads(j0.read_text(encoding="utf-8"))
    next(iter(data.values()))["regions"][2]["translation"] = "第一行\n第二行"
    j0.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    untrans = export_manifest(proj, untranslated_only=True)
    assert "一行目\\n二行目" not in untrans["tsv"]

    all_manifest = export_manifest(proj, untranslated_only=False)
    assert "2\t一行目\\n二行目" in all_manifest["tsv"]


def test_parse_patch_text_compact_tsv_with_style_column() -> None:
    raw = "#D\nD0\t早上好\n#P0\n2\t第一行\\n第二行\tbold_shout\n#P1\n1\t走吧\n"
    parsed = parse_patch_text(raw)
    assert parsed["dedup"]["D0"] == {"translation": "早上好"}
    assert parsed["pages"][0][2] == {"translation": "第一行\n第二行", "style_preset": "bold_shout"}
    assert parsed["pages"][1][1] == {"translation": "走吧"}


def test_parse_patch_text_json_formats() -> None:
    structured = json.dumps(
        {
            "dedup": {"D0": "早上好"},
            "pages": {"0": {"2": {"translation": "第一行\\n第二行"}}},
        }
    )
    p1 = parse_patch_text(structured)
    assert p1["dedup"]["D0"]["translation"] == "早上好"
    assert p1["pages"][0][2]["translation"] == "第一行\n第二行"

    list_fmt = json.dumps({"translations": [{"id": "D1", "translation": "嗯"}, {"id": "1:0", "translation": "出发"}]})
    p2 = parse_patch_text(list_fmt)
    assert p2["dedup"]["D1"]["translation"] == "嗯"
    assert p2["pages"][1][0]["translation"] == "出发"

    flat_fmt = json.dumps({"D0": "早", "0:1": "哎"})
    p3 = parse_patch_text(flat_fmt)
    assert p3["dedup"]["D0"]["translation"] == "早"
    assert p3["pages"][0][1]["translation"] == "哎"


def test_apply_translations_expands_dedup_and_punct_preserves_masks(tmp_path: Path) -> None:
    proj, _p0, _p1, j0, j1 = _make_two_page_workspace(tmp_path)
    export_manifest(proj)
    patch_obj = parse_patch_text("#D\nD0\t早上好\n#P0\n2\t第一行\\n第二行\temphasis\n#P1\n1\t走吧\n")
    receipt = apply_translations(
        proj,
        patch_obj,
        styles_presets={"emphasis": {"font_color": "#ff0000", "stroke_color": "#ffffff"}},
    )

    assert receipt["pages_updated"] == 2
    assert receipt["dedup_expanded"] == 2
    assert receipt["punct_filled"] == 1
    assert receipt["missing"] == []

    e0 = next(iter(json.loads(j0.read_text(encoding="utf-8")).values()))
    e1 = next(iter(json.loads(j1.read_text(encoding="utf-8")).values()))
    assert e0["regions"][0]["translation"] == "早上好"
    assert e0["regions"][1]["translation"] == "…！？"
    assert e0["regions"][2]["translation"] == "第一行\n第二行"
    assert e0["regions"][2]["fg_colors"] == [255, 0, 0]
    assert e0["regions"][2]["bg_colors"] == [255, 255, 255]
    assert e0["mask_raw"] == "BASE64_MASK_DATA"
    assert e0["paint_overlay"] == "PAINT_LAYER"
    assert e0["paste_overlays"] == [{"id": "ov1"}]
    assert e0["skip_font_scaling"] is False
    assert e1["regions"][0]["translation"] == "早上好"
    assert e1["regions"][1]["translation"] == "走吧"


def test_apply_translations_removes_original_txt_by_default(tmp_path: Path) -> None:
    proj, p0, _p1, _j0, _j1 = _make_two_page_workspace(tmp_path)
    orig_txt = p0.parent / "manga_translator_work" / "originals" / f"{p0.stem}_original.txt"
    orig_txt.parent.mkdir(parents=True, exist_ok=True)
    orig_txt.write_text("stale original", encoding="utf-8")

    export_manifest(proj)
    receipt = apply_translations(proj, parse_patch_text("#D\nD0\t早\n#P0\n2\t行\n#P1\n1\t走\n"))
    assert receipt["original_txt_removed"] == 1
    assert not orig_txt.exists()


def test_apply_translations_keep_original_txt_true(tmp_path: Path) -> None:
    proj, p0, _p1, _j0, _j1 = _make_two_page_workspace(tmp_path)
    orig_txt = p0.parent / "manga_translator_work" / "originals" / f"{p0.stem}_original.txt"
    orig_txt.parent.mkdir(parents=True, exist_ok=True)
    orig_txt.write_text("keep me", encoding="utf-8")

    export_manifest(proj)
    receipt = apply_translations(
        proj,
        parse_patch_text("#D\nD0\t早\n#P0\n2\t行\n#P1\n1\t走\n"),
        keep_original_txt=True,
    )
    assert receipt["original_txt_removed"] == 0
    assert orig_txt.exists()


# ---------------------------------------------------------------------------
# styles.py tests (4)
# ---------------------------------------------------------------------------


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


def test_apply_style_to_region_syncs_hex_and_rgb_colors() -> None:
    reg: dict[str, Any] = {}
    apply_style_to_region(
        reg,
        {
            "font_color": "#336699",
            "bg_colors": [10, 20, 30],
            "direction": "竖排",
            "alignment": "Center",
            "stroke_width": 2.5,
        },
    )
    assert reg["font_color"] == "#336699"
    assert reg["fg_colors"] == [51, 102, 153]
    assert reg["stroke_color"] == "#0a141e"
    assert reg["bg_colors"] == [10, 20, 30]
    assert reg["direction"] == "vertical"
    assert reg["alignment"] == "center"
    assert reg["stroke_width"] == 2.5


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


# ---------------------------------------------------------------------------
# gemlatch_translator.py tests (8)
# ---------------------------------------------------------------------------


def test_slice_manifest_batches_keeps_whole_pages() -> None:
    manifest = {
        "entries": {
            "dedup": {"D0": "a"},
            "pages": {
                "0": [{"id": 0, "text": "b"}, {"id": 1, "text": "c"}],
                "1": [{"id": 0, "text": "d"}, {"id": 1, "text": "e"}],
            },
        }
    }
    batches = gl_mod.slice_manifest_batches(manifest, max_regions_per_batch=3)
    assert len(batches) == 2
    assert batches[0]["expected_dedup_ids"] == ["D0"]
    assert batches[0]["expected_page_regions"] == [[0, 0], [0, 1]]
    assert batches[1]["expected_page_regions"] == [[1, 0], [1, 1]]


def test_slice_manifest_batches_splits_oversized_page() -> None:
    manifest = {
        "entries": {
            "dedup": {},
            "pages": {"0": [{"id": i, "text": f"t{i}"} for i in range(5)]},
        }
    }
    batches = gl_mod.slice_manifest_batches(manifest, max_regions_per_batch=2)
    assert [b["region_count"] for b in batches] == [2, 2, 1]


def test_extract_translation_block_with_and_without_fences() -> None:
    bare = {"summary": "done\n<<<TRANSLATIONS_START>>>\n#P0\n0\t你好\n<<<TRANSLATIONS_END>>>\n"}
    assert gl_mod.extract_translation_block(bare) == "#P0\n0\t你好"

    fenced = {
        "web_reply": (
            "<<<TRANSLATIONS_START>>>\n"
            "```tsv\n#D\nD0\t早安\n```\n"
            "<<<TRANSLATIONS_END>>>"
        )
    }
    assert gl_mod.extract_translation_block(fenced) == "#D\nD0\t早安"
    assert gl_mod.extract_translation_block({"summary": "no markers here"}) is None


def test_find_missing_entries_detects_dedup_and_regions() -> None:
    batch = {
        "expected_dedup_ids": ["D0", "D1"],
        "expected_page_regions": [[0, 1], [0, 2]],
    }
    parsed = {
        "dedup": {"D0": {"translation": "早"}, "D1": {"translation": "  "}},
        "pages": {0: {1: {"translation": "好"}}},
    }
    missing = gl_mod.find_missing_entries(batch, parsed)
    assert missing == {
        "missing_dedup": ["D1"],
        "missing_regions": [[0, 2]],
        "missing_count": 2,
    }


def test_translate_via_gemlatch_batches_and_missing_retry(tmp_path: Path) -> None:
    fake_bin = tmp_path / "gemlatch"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    manifest = {
        "entries": {
            "dedup": {"D0": "おはよう"},
            "pages": {
                "0": [{"id": 1, "text": "ありがとう"}, {"id": 2, "text": "さようなら"}],
                "1": [{"id": 0, "text": "行くぞ"}],
            },
        }
    }
    recorded_cmds: list[list[str]] = []
    replies = [
        # Batch 1 omits region 2 intentionally -> triggers --continue retry.
        "<<<TRANSLATIONS_START>>>\n#D\nD0\t早上好\n#P0\n1\t谢谢\n<<<TRANSLATIONS_END>>>",
        # Retry fills missing region 2.
        "<<<TRANSLATIONS_START>>>\n#P0\n2\t再见\n<<<TRANSLATIONS_END>>>",
        # Batch 2 continues same chat.
        "<<<TRANSLATIONS_START>>>\n#P1\n0\t走吧\n<<<TRANSLATIONS_END>>>",
    ]

    def fake_run(cmd: list[str], **_kwargs: Any) -> types.SimpleNamespace:
        recorded_cmds.append(list(cmd))
        report_idx = cmd.index("--report-path") + 1
        report_path = Path(cmd[report_idx])
        summary_text = replies.pop(0)
        report_path.write_text(json.dumps({"summary": summary_text}, ensure_ascii=False), encoding="utf-8")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    with (
        patch.object(gl_mod, "check_gemlatch_health", return_value={"ok": True}),
        patch.object(gl_mod.subprocess, "run", side_effect=fake_run),
    ):
        result = gl_mod.translate_via_gemlatch(
            {"glossary": {"おはよう": "早上好"}},
            manifest,
            batch_regions=3,
            max_retries=2,
            gemlatch_bin=str(fake_bin),
        )

    assert len(recorded_cmds) == 3
    assert "--new-chat" in recorded_cmds[0] and "--mention" in recorded_cmds[0]
    assert "--new-chat" in recorded_cmds[1] and "--mention" in recorded_cmds[1] and "--continue" not in recorded_cmds[1]
    assert "--continue" in recorded_cmds[2] and "--new-chat" not in recorded_cmds[2]
    assert result["batches"] == 2
    assert result["missing"]["missing_count"] == 0
    assert result["patch"]["dedup"]["D0"]["translation"] == "早上好"
    assert result["patch"]["pages"][0][2]["translation"] == "再见"
    assert result["patch"]["pages"][1][0]["translation"] == "走吧"


def test_translate_via_gemlatch_gateway_unreachable_exit_10() -> None:
    with patch.object(
        gl_mod,
        "check_gemlatch_health",
        return_value={"ok": False, "error": "gateway_unreachable", "detail": "refused"},
    ):
        with pytest.raises(gl_mod.GemlatchError) as exc_info:
            gl_mod.translate_via_gemlatch({}, {"entries": {"dedup": {}, "pages": {}}})
    assert exc_info.value.exit_code == 10
    assert exc_info.value.error == "gateway_unreachable"


def test_translate_via_gemlatch_needs_human_exit_4(tmp_path: Path) -> None:
    fake_bin = tmp_path / "gemlatch"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    manifest = {"entries": {"dedup": {}, "pages": {"0": [{"id": 0, "text": "テスト"}]}}}

    fake_proc = types.SimpleNamespace(returncode=4, stdout="", stderr="login required")
    with (
        patch.object(gl_mod, "check_gemlatch_health", return_value={"ok": True}),
        patch.object(gl_mod.subprocess, "run", return_value=fake_proc),
    ):
        with pytest.raises(gl_mod.GemlatchError) as exc_info:
            gl_mod.translate_via_gemlatch({}, manifest, gemlatch_bin=str(fake_bin))
    assert exc_info.value.exit_code == 4
    assert exc_info.value.error == "needs_human"


def test_load_prompt_instructions_yaml_json_txt(tmp_path: Path) -> None:
    txt_file = tmp_path / "rules.txt"
    txt_file.write_text("  Keep tone natural.  ", encoding="utf-8")
    assert gl_mod.load_prompt_instructions(str(txt_file)) == "Keep tone natural."

    json_file = tmp_path / "rules.json"
    json_file.write_text(json.dumps({"style": "casual"}), encoding="utf-8")
    assert '"style": "casual"' in gl_mod.load_prompt_instructions(str(json_file))

    yaml_file = tmp_path / "rules.yaml"
    yaml_file.write_text("style: witty\nnotes: Keep honorifics\n", encoding="utf-8")
    loaded_yaml = gl_mod.load_prompt_instructions(str(yaml_file))
    assert "witty" in loaded_yaml and "honorifics" in loaded_yaml


# ---------------------------------------------------------------------------
# manga_backend.py & export.py hardening tests (3)
# ---------------------------------------------------------------------------


def test_backend_runner_checks_translation_error_before_error() -> None:
    compile(_RUNNER_SCRIPT, "<backend_runner>", "exec")
    expr = 'getattr(ctx, "translation_error", None) or getattr(ctx, "error", None)'
    assert expr in _RUNNER_SCRIPT

    assert eval(expr, {"ctx": types.SimpleNamespace(translation_error="tr_err", error=None)}) == "tr_err"
    assert eval(expr, {"ctx": types.SimpleNamespace(translation_error=None, error="gen_err")}) == "gen_err"
    assert eval(expr, {"ctx": types.SimpleNamespace(translation_error=None, error=None)}) is None


def test_run_pipeline_cmd_mode_stdin_stdout(tmp_path: Path) -> None:
    proj, _p0, _p1, j0, j1 = _make_two_page_workspace(tmp_path)
    translator_py = tmp_path / "fake_tr.py"
    translator_py.write_text(
        "import sys\n"
        "text = sys.stdin.buffer.read().decode('utf-8')\n"
        "out = []\n"
        "for line in text.splitlines():\n"
        "    if '\\t' in line:\n"
        "        k, v = line.split('\\t', 1)\n"
        "        out.append(f'{k}\\tZH:{v}')\n"
        "    else:\n"
        "        out.append(line)\n"
        "sys.stdout.buffer.write('\\n'.join(out).encode('utf-8'))\n",
        encoding="utf-8",
    )
    cmd = f'"{sys.executable}" "{translator_py}"'

    with patch.object(export_mod, "run_extract", return_value={"ok": True, "processed": 2, "failed": 0, "log_file": ""}):
        res = export_mod.run_pipeline(proj, via="cmd", translate_cmd=cmd, no_render=True)

    assert res["ok"] is True
    assert res["stages"]["translate_cmd"]["ok"] is True
    assert res["stages"]["apply"]["regions_updated"] == 4
    e0 = next(iter(json.loads(j0.read_text(encoding="utf-8")).values()))
    e1 = next(iter(json.loads(j1.read_text(encoding="utf-8")).values()))
    assert e0["regions"][0]["translation"] == "ZH:おはよう"
    assert e0["regions"][1]["translation"] == "…！？"
    assert e1["regions"][0]["translation"] == "ZH:おはよう"
    assert e1["regions"][1]["translation"] == "ZH:行くぞ"


def test_run_pipeline_cmd_mode_handoff_without_cmd(tmp_path: Path) -> None:
    proj, *_ = _make_two_page_workspace(tmp_path)
    with patch.object(export_mod, "run_extract", return_value={"ok": True, "processed": 2, "failed": 0, "log_file": ""}):
        res = export_mod.run_pipeline(proj, via="cmd", no_render=True)

    assert res["ok"] is True
    tsv_path = Path(res["stages"]["cmd_handoff"]["tsv_path"])
    assert tsv_path.is_file()
    assert "#D" in res["tsv"]


# ---------------------------------------------------------------------------
# manga_translator_cli.py tests (9)
# ---------------------------------------------------------------------------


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


def test_cli_pipeline_run_passes_translate_cmd(tmp_path: Path) -> None:
    ch_dir = tmp_path / "ch_cmd"
    _write_dummy_image(ch_dir / "1.png")
    proj_file = tmp_path / "proj.json"
    runner = CliRunner()
    runner.invoke(cli_mod.cli, ["--json", "project", "new", str(ch_dir), "-o", str(proj_file)])

    with patch.object(
        cli_mod,
        "run_pipeline",
        return_value={"ok": True, "via": "cmd", "stages": {}},
    ) as mock_pipe:
        res = runner.invoke(
            cli_mod.cli,
            [
                "--json",
                "--project",
                str(proj_file),
                "pipeline",
                "run",
                "--via",
                "cmd",
                "--translate-cmd",
                "python my_tr.py",
                "--no-render",
            ],
        )

    assert res.exit_code == 0
    assert mock_pipe.call_args.kwargs["translate_cmd"] == "python my_tr.py"


class _FakeWorker:
    def __init__(self, events: list[tuple[str, int, float]], p0_entered_gl: threading.Event, p1_extracted: threading.Event, pages: list[dict[str, Any]]) -> None:
        self._events = events
        self._p0_entered_gl = p0_entered_gl
        self._p1_extracted = p1_extracted
        self._pages = pages

    def __enter__(self) -> "_FakeWorker":
        return self

    def __exit__(self, *args: Any) -> None:
        pass

    def run_stage(self, stage: str, image_paths: list[str], **kwargs: Any) -> dict[str, Any]:
        img = Path(image_paths[0])
        pidx = 0 if img.stem == "1" else 1
        t = threading.Event()
        import time as _t
        self._events.append((f"{stage}_start", pidx, _t.monotonic()))
        if stage == "extract":
            if pidx == 0:
                # Wait briefly or proceed; p0 goes to GL.
                pass
            else:
                # Ensure p0 is already in GL before p1 finishes extracting.
                self._p0_entered_gl.wait(timeout=2.0)
            jp = _write_page_json(
                img,
                [{"text": f"台詞_{pidx}", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}],
            )
            self._pages[pidx]["json_path"] = str(jp)
            if pidx == 1:
                self._p1_extracted.set()
            self._events.append((f"{stage}_end", pidx, _t.monotonic()))
            return {"ok": True, "items": [{"json_path": str(jp)}]}
        if stage == "inpaint":
            self._events.append((f"{stage}_end", pidx, _t.monotonic()))
            return {"ok": True, "items": [{"inpainted_path": str(img)}]}
        if stage == "render":
            out_dir = img.parent / "Chinese"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{img.stem}.png"
            out_file.write_bytes(b"PNG")
            self._events.append((f"{stage}_end", pidx, _t.monotonic()))
            return {"ok": True, "items": [{"output_path": str(out_file)}]}
        return {"ok": True, "items": []}


def test_concurrent_pipeline_overlap_and_cache(tmp_path: Path) -> None:
    ch_dir = tmp_path / "ch_conc"
    p0 = _write_dummy_image(ch_dir / "1.png")
    p1 = _write_dummy_image(ch_dir / "2.png")
    proj = create_project([str(ch_dir)], profile="default")

    events: list[tuple[str, int, float]] = []
    p0_entered_gl = threading.Event()
    p1_extracted = threading.Event()
    call_count = 0
    lock = threading.Lock()

    def fake_invoke(binary: str, task_text: str, **kwargs: Any) -> dict[str, Any]:
        nonlocal call_count
        import time as _t
        with lock:
            call_count += 1
            n = call_count
        if n == 1:
            p0_entered_gl.set()
            self_wait = p1_extracted.wait(timeout=2.0)
            assert self_wait, "Expected GPU to extract page 1 while page 0 is in GemLatch"
            events.append(("gl_p0", 0, _t.monotonic()))
            tsv = "<<<TRANSLATIONS_START>>>\n#P0\n0\t你好世界\n<<<TRANSLATIONS_END>>>"
        else:
            events.append(("gl_p1", 1, _t.monotonic()))
            tsv = "<<<TRANSLATIONS_START>>>\n#P1\n0\t你好世界\n<<<TRANSLATIONS_END>>>"
        return {"summary": tsv}

    with (
        patch.object(export_mod, "check_gemlatch_health", return_value={"ok": True}),
        patch.object(export_mod, "find_gemlatch_binary", return_value="/bin/gemlatch"),
    ):
        res = export_mod.run_concurrent_pipeline(
            proj,
            preset="chinese_png",
            inpaint=True,
            worker_factory=lambda: _FakeWorker(events, p0_entered_gl, p1_extracted, proj["pages"]),
            invoke_gemlatch_fn=fake_invoke,
        )

    assert res["ok"] is True
    assert res["extracted_pages"] == 2
    assert res["translated_pages"] == 2
    assert res["rendered_pages"] == 2
    assert call_count == 2


def test_concurrent_pipeline_retry_fresh_chat_and_guidelines(tmp_path: Path) -> None:
    ch_dir = tmp_path / "ch_retry"
    p0 = _write_dummy_image(ch_dir / "1.png")
    _write_page_json(p0, [{"text": "テスト", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    proj = create_project([str(ch_dir)], profile="default")
    proj["glossary"] = {"テスト": "测试"}

    invocations: list[tuple[bool, str]] = []

    def fake_invoke(binary: str, task_text: str, **kwargs: Any) -> dict[str, Any]:
        invocations.append((bool(kwargs.get("continue_chat")), task_text))
        if len(invocations) == 1:
            return {"summary": "no block"}
        return {"summary": "<<<TRANSLATIONS_START>>>\n#P0\n0\t测试\n<<<TRANSLATIONS_END>>>"}

    class _NoExtractWorker:
        def __enter__(self) -> "_NoExtractWorker":
            return self
        def __exit__(self, *args: Any) -> None:
            pass
        def run_stage(self, stage: str, image_paths: list[str], **kwargs: Any) -> dict[str, Any]:
            if stage == "render":
                out = Path(image_paths[0]).parent / "Chinese" / "1.png"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"PNG")
                return {"ok": True, "items": [{"output_path": str(out)}]}
            return {"ok": True, "items": [{"inpainted_path": image_paths[0]}]}

    with (
        patch.object(export_mod, "check_gemlatch_health", return_value={"ok": True}),
        patch.object(export_mod, "find_gemlatch_binary", return_value="/bin/gemlatch"),
    ):
        res = export_mod.run_concurrent_pipeline(
            proj,
            preset="chinese_png",
            max_retries=2,
            worker_factory=_NoExtractWorker,
            invoke_gemlatch_fn=fake_invoke,
        )

    assert res["ok"] is True
    assert len(invocations) == 2
    retry_continue_chat, retry_prompt = invocations[1]
    assert retry_continue_chat is False
    assert "GLOSSARY:" in retry_prompt
    assert "テスト => 测试" in retry_prompt


def test_concurrent_pipeline_refusal_skip_does_not_stall(tmp_path: Path) -> None:
    ch_dir = tmp_path / "ch_refusal"
    p0 = _write_dummy_image(ch_dir / "1.png")
    p1 = _write_dummy_image(ch_dir / "2.png")
    _write_page_json(p0, [{"text": "NG", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    _write_page_json(p1, [{"text": "OK", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    proj = create_project([str(ch_dir)], profile="default")

    def fake_invoke(binary: str, task_text: str, **kwargs: Any) -> dict[str, Any]:
        if "#P0" in task_text:
            return {"summary": "I cannot fulfill this request due to safety policy."}
        return {"summary": "<<<TRANSLATIONS_START>>>\n#P1\n0\t好的\n<<<TRANSLATIONS_END>>>"}

    class _NoExtractWorker:
        def __init__(self) -> None:
            self.stages: list[tuple[str, str]] = []
        def __enter__(self) -> "_NoExtractWorker":
            return self
        def __exit__(self, *args: Any) -> None:
            pass
        def run_stage(self, stage: str, image_paths: list[str], **kwargs: Any) -> dict[str, Any]:
            stem = Path(image_paths[0]).stem
            self.stages.append((stage, stem))
            if stage == "render":
                out = Path(image_paths[0]).parent / "Chinese" / f"{stem}.png"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"PNG")
                return {"ok": True, "items": [{"output_path": str(out)}]}
            return {"ok": True, "items": [{"inpainted_path": image_paths[0]}]}

    worker_holder: list[_NoExtractWorker] = []

    def _factory() -> _NoExtractWorker:
        w = _NoExtractWorker()
        worker_holder.append(w)
        return w

    with (
        patch.object(export_mod, "check_gemlatch_health", return_value={"ok": True}),
        patch.object(export_mod, "find_gemlatch_binary", return_value="/bin/gemlatch"),
    ):
        res = export_mod.run_concurrent_pipeline(
            proj,
            preset="chinese_png",
            max_retries=1,
            skip_on_refusal=True,
            worker_factory=_factory,
            invoke_gemlatch_fn=fake_invoke,
        )

    assert res["ok"] is True
    assert len(res["skipped_pages"]) == 1
    assert res["skipped_pages"][0]["page"] == 0
    assert res["rendered_pages"] == 1
    assert ("render", "1") not in worker_holder[0].stages
    assert ("inpaint", "1") not in worker_holder[0].stages
    assert ("render", "2") in worker_holder[0].stages


def test_concurrent_pipeline_inpaint_with_no_render(tmp_path: Path) -> None:
    ch_dir = tmp_path / "ch_inpaint_only"
    p0 = _write_dummy_image(ch_dir / "1.png")
    _write_page_json(p0, [{"text": "台词", "translation": "台词", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    proj = create_project([str(ch_dir)], profile="default")

    calls: list[str] = []

    class _InpaintWorker:
        def __enter__(self) -> "_InpaintWorker":
            return self
        def __exit__(self, *args: Any) -> None:
            pass
        def run_stage(self, stage: str, image_paths: list[str], **kwargs: Any) -> dict[str, Any]:
            calls.append(stage)
            return {"ok": True, "items": [{"inpainted_path": image_paths[0]}]}

    with (
        patch.object(export_mod, "check_gemlatch_health", return_value={"ok": True}),
        patch.object(export_mod, "find_gemlatch_binary", return_value="/bin/gemlatch"),
    ):
        res = export_mod.run_concurrent_pipeline(
            proj,
            preset="chinese_png",
            inpaint=True,
            no_render=True,
            worker_factory=_InpaintWorker,
            invoke_gemlatch_fn=lambda *a, **kw: {"summary": ""},
        )

    assert res["ok"] is True
    assert calls == ["inpaint"]
    assert res["rendered_pages"] == 0


def test_concurrent_pipeline_stage_failures_recorded(tmp_path: Path) -> None:
    ch_dir = tmp_path / "ch_fail"
    p0 = _write_dummy_image(ch_dir / "1.png")
    p1 = _write_dummy_image(ch_dir / "2.png")
    _write_page_json(p1, [{"text": "待翻", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    proj = create_project([str(ch_dir)], profile="default")

    class _FailWorker:
        def __enter__(self) -> "_FailWorker":
            return self
        def __exit__(self, *args: Any) -> None:
            pass
        def run_stage(self, stage: str, image_paths: list[str], **kwargs: Any) -> dict[str, Any]:
            if stage == "extract":
                return {"ok": False, "error": "extract boom", "items": []}
            if stage == "render":
                return {"ok": False, "error": "render boom", "items": []}
            return {"ok": True, "items": []}

    with (
        patch.object(export_mod, "check_gemlatch_health", return_value={"ok": True}),
        patch.object(export_mod, "find_gemlatch_binary", return_value="/bin/gemlatch"),
    ):
        res = export_mod.run_concurrent_pipeline(
            proj,
            preset="chinese_png",
            worker_factory=_FailWorker,
            invoke_gemlatch_fn=lambda *a, **kw: {"summary": "<<<TRANSLATIONS_START>>>\n#P1\n0\t已翻\n<<<TRANSLATIONS_END>>>"},
        )

    assert res["ok"] is False
    assert res["extracted_pages"] == 0
    assert res["rendered_pages"] == 0
    assert any(f["stage"] == "extract" and f["page"] == 0 for f in res["failed_pages"])
    assert any(f["stage"] == "render" and f["page"] == 1 for f in res["failed_pages"])


def test_run_pipeline_serial_gemlatch_forwards_params_and_logs(tmp_path: Path) -> None:
    ch_dir = tmp_path / "ch_serial"
    p0 = _write_dummy_image(ch_dir / "1.png")
    _write_page_json(p0, [{"text": "原文", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    proj = create_project([str(ch_dir)], profile="default")

    captured: dict[str, Any] = {}

    def fake_translate_via_gemlatch(project: Any, manifest: Any, **kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "batches": 1,
            "translated_dedup": 1,
            "translated_regions": 1,
            "missing": [],
            "skipped_batches": [{"batch": 0, "reason": "refusal"}],
            "log_file": str(tmp_path / "gemlatch.jsonl"),
            "patch": {"dedup": {}, "pages": {}},
        }

    with (
        patch.object(export_mod, "run_extract", return_value={"ok": True, "processed": 1, "items": []}),
        patch.object(export_mod, "translate_via_gemlatch", side_effect=fake_translate_via_gemlatch),
        patch.object(export_mod, "apply_translations", return_value={"ok": True}),
    ):
        summary = export_mod.run_pipeline(
            proj,
            via="gemlatch",
            concurrent=False,
            no_render=True,
            skip_on_refusal=False,
            multimodal_max_size=960,
            delete_old_chat=False,
        )

    assert captured["skip_on_refusal"] is False
    assert captured["multimodal_max_size"] == 960
    assert captured["delete_old_chat"] is False
    assert summary["stages"]["translate_gemlatch"]["skipped_batches"] == [{"batch": 0, "reason": "refusal"}]
    assert summary["stages"]["translate_gemlatch"]["log_file"] == str(tmp_path / "gemlatch.jsonl")
    assert summary["log_file"] == str(tmp_path / "gemlatch.jsonl")


def test_concurrent_pipeline_gpu_exception_exits_translator_promptly(tmp_path: Path) -> None:
    import time

    ch_dir = tmp_path / "ch_boom"
    _write_dummy_image(ch_dir / "1.png")
    proj = create_project([str(ch_dir)], profile="default")

    class _BoomWorker:
        def __enter__(self) -> "_BoomWorker":
            return self
        def __exit__(self, *args: Any) -> None:
            pass
        def run_stage(self, stage: str, image_paths: list[str], **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("gpu crashed")

    with (
        patch.object(export_mod, "check_gemlatch_health", return_value={"ok": True}),
        patch.object(export_mod, "find_gemlatch_binary", return_value="/bin/gemlatch"),
    ):
        t0 = time.monotonic()
        try:
            export_mod.run_concurrent_pipeline(
                proj,
                preset="chinese_png",
                worker_factory=_BoomWorker,
                invoke_gemlatch_fn=lambda *a, **kw: {"summary": ""},
            )
            assert False, "expected RuntimeError"
        except RuntimeError as exc:
            assert "gpu crashed" in str(exc)
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0


def test_concurrent_pipeline_resume_skips_extracted_and_translated(tmp_path: Path) -> None:
    ch_dir = tmp_path / "ch_resume"
    p0 = _write_dummy_image(ch_dir / "1.png")
    p1 = _write_dummy_image(ch_dir / "2.png")
    p2 = _write_dummy_image(ch_dir / "3.png")
    _write_page_json(p0, [{"text": "已翻", "translation": "已翻", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    _write_page_json(p1, [{"text": "待翻", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    proj = create_project([str(ch_dir)], profile="default")

    extracted_pages: list[str] = []
    gl_calls: list[str] = []

    class _ResumeWorker:
        def __enter__(self) -> "_ResumeWorker":
            return self
        def __exit__(self, *args: Any) -> None:
            pass
        def run_stage(self, stage: str, image_paths: list[str], **kwargs: Any) -> dict[str, Any]:
            img = Path(image_paths[0])
            if stage == "extract":
                extracted_pages.append(img.stem)
                jp = _write_page_json(img, [{"text": "新页", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
                return {"ok": True, "items": [{"json_path": str(jp)}]}
            if stage == "render":
                out = img.parent / "Chinese" / f"{img.stem}.png"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"PNG")
                return {"ok": True, "items": [{"output_path": str(out)}]}
            return {"ok": True, "items": [{"inpainted_path": str(img)}]}

    def fake_invoke(binary: str, task_text: str, **kwargs: Any) -> dict[str, Any]:
        gl_calls.append(task_text)
        if "#P1" in task_text:
            return {"summary": "<<<TRANSLATIONS_START>>>\n#P1\n0\t已译1\n<<<TRANSLATIONS_END>>>"}
        return {"summary": "<<<TRANSLATIONS_START>>>\n#P2\n0\t已译2\n<<<TRANSLATIONS_END>>>"}

    with (
        patch.object(export_mod, "check_gemlatch_health", return_value={"ok": True}),
        patch.object(export_mod, "find_gemlatch_binary", return_value="/bin/gemlatch"),
    ):
        res = export_mod.run_concurrent_pipeline(
            proj,
            preset="chinese_png",
            worker_factory=_ResumeWorker,
            invoke_gemlatch_fn=fake_invoke,
        )

    assert res["ok"] is True
    assert extracted_pages == ["3"]
    assert len(gl_calls) == 2
    assert all("#P0" not in t for t in gl_calls)


def test_cli_pipeline_run_help_includes_concurrent_options() -> None:
    runner = CliRunner()
    res = runner.invoke(cli_mod.cli, ["pipeline", "run", "--help"])
    assert res.exit_code == 0
    for opt in (
        "--concurrent",
        "--no-concurrent",
        "--skip-on-refusal",
        "--multimodal",
        "--multimodal-max-size",
        "--prompt-refresh-every",
        "--max-retries",
        "--batch-pages",
    ):
        assert opt in res.output


def test_concurrent_pipeline_default_batch_pages_5_splits_6_pages(tmp_path: Path) -> None:
    ch_dir = tmp_path / "ch_batch6"
    for i in range(6):
        p = _write_dummy_image(ch_dir / f"{i + 1}.png")
        _write_page_json(p, [{"text": f"台词{i}", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    proj = create_project([str(ch_dir)], profile="default")
    calls: list[str] = []

    def fake_invoke(binary: str, task_text: str, **kwargs: Any) -> dict[str, Any]:
        calls.append(task_text)
        lines = ["<<<TRANSLATIONS_START>>>"]
        for line in task_text.splitlines():
            if line.startswith("#P"):
                pidx = int(line[2:].strip())
                lines.append(f"#P{pidx}")
                lines.append(f"0\t译文{pidx}")
        lines.append("<<<TRANSLATIONS_END>>>")
        return {"summary": "\n".join(lines)}

    class _NoExtractWorker:
        def __enter__(self) -> "_NoExtractWorker":
            return self
        def __exit__(self, *args: Any) -> None:
            pass
        def run_stage(self, stage: str, image_paths: list[str], **kwargs: Any) -> dict[str, Any]:
            stem = Path(image_paths[0]).stem
            if stage == "render":
                out = Path(image_paths[0]).parent / "Chinese" / f"{stem}.png"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"PNG")
                return {"ok": True, "items": [{"output_path": str(out)}]}
            return {"ok": True, "items": [{"inpainted_path": image_paths[0]}]}

    with (
        patch.object(export_mod, "check_gemlatch_health", return_value={"ok": True}),
        patch.object(export_mod, "find_gemlatch_binary", return_value="/bin/gemlatch"),
    ):
        res = export_mod.run_concurrent_pipeline(
            proj,
            preset="chinese_png",
            worker_factory=_NoExtractWorker,
            invoke_gemlatch_fn=fake_invoke,
        )

    assert res["ok"] is True
    assert res["translated_pages"] == 6
    assert res["rendered_pages"] == 6
    assert len(calls) == 2
    assert sum(1 for p in range(6) if f"#P{p}" in calls[0]) == 5
    assert sum(1 for p in range(6) if f"#P{p}" in calls[1]) == 1


def test_concurrent_pipeline_batch_fallback_to_single_page_retry(tmp_path: Path) -> None:
    ch_dir = tmp_path / "ch_fallback"
    for i in range(3):
        p = _write_dummy_image(ch_dir / f"{i + 1}.png")
        _write_page_json(p, [{"text": f"行{i}", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    proj = create_project([str(ch_dir)], profile="default")
    calls: list[str] = []

    def fake_invoke(binary: str, task_text: str, **kwargs: Any) -> dict[str, Any]:
        calls.append(task_text)
        page_headers = [line.strip() for line in task_text.splitlines() if line.startswith("#P")]
        if len(page_headers) > 1:
            return {"summary": "PERMISSION_DENIED: content policy refusal"}
        if page_headers == ["#P0"]:
            return {"summary": "<<<TRANSLATIONS_START>>>\n#P0\n0\t译0\n<<<TRANSLATIONS_END>>>"}
        if page_headers == ["#P1"]:
            return {"summary": "PERMISSION_DENIED: blocked by safety"}
        if page_headers == ["#P2"]:
            return {"summary": "<<<TRANSLATIONS_START>>>\n#P2\n0\t译2\n<<<TRANSLATIONS_END>>>"}
        return {"summary": ""}

    class _NoExtractWorker:
        def __init__(self) -> None:
            self.stages: list[tuple[str, str]] = []
        def __enter__(self) -> "_NoExtractWorker":
            return self
        def __exit__(self, *args: Any) -> None:
            pass
        def run_stage(self, stage: str, image_paths: list[str], **kwargs: Any) -> dict[str, Any]:
            stem = Path(image_paths[0]).stem
            self.stages.append((stage, stem))
            if stage == "render":
                out = Path(image_paths[0]).parent / "Chinese" / f"{stem}.png"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"PNG")
                return {"ok": True, "items": [{"output_path": str(out)}]}
            return {"ok": True, "items": [{"inpainted_path": image_paths[0]}]}

    holder: list[_NoExtractWorker] = []

    def _factory() -> _NoExtractWorker:
        w = _NoExtractWorker()
        holder.append(w)
        return w

    with (
        patch.object(export_mod, "check_gemlatch_health", return_value={"ok": True}),
        patch.object(export_mod, "find_gemlatch_binary", return_value="/bin/gemlatch"),
    ):
        res = export_mod.run_concurrent_pipeline(
            proj,
            preset="chinese_png",
            batch_pages=5,
            max_retries=2,
            skip_on_refusal=True,
            worker_factory=_factory,
            invoke_gemlatch_fn=fake_invoke,
        )

    assert res["ok"] is True
    assert res["rendered_pages"] == 2
    assert len(res["skipped_pages"]) == 1
    assert res["skipped_pages"][0]["page"] == 1
    assert ("render", "2") not in holder[0].stages
    assert ("render", "1") in holder[0].stages
    assert ("render", "3") in holder[0].stages
    assert sum(1 for t in calls if "#P1" in t and len([l for l in t.splitlines() if l.startswith("#P")]) == 1) == 2


def test_cli_batch_pages_and_max_retries_defaults_in_help() -> None:
    runner = CliRunner()
    for cmd in (["pipeline", "run", "--help"], ["translate", "gemlatch", "--help"]):
        res = runner.invoke(cli_mod.cli, cmd)
        assert res.exit_code == 0
        assert "--batch-pages" in res.output
        assert "5" in res.output
        assert "--max-retries" in res.output
        assert "3" in res.output


def test_session_glossary_lifecycle_and_parsing(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.glossary import (
        SessionGlossary,
        load_glossary_file,
        parse_new_terms_block,
    )

    repo_root = tmp_path / "repo"
    gloss_dir = repo_root / "dict" / "glossaries"
    gloss_dir.mkdir(parents=True, exist_ok=True)
    initial_file = gloss_dir / "init.yaml"
    initial_file.write_text(
        "glossary:\n  Person:\n    - original: 田中\n      translation: 田中\n",
        encoding="utf-8",
    )

    parsed = parse_new_terms_block(
        {
            "summary": (
                "<<<TRANSLATIONS_START>>>\n#P0\n0\t译文\n<<<TRANSLATIONS_END>>>\n"
                "<<<NEW_TERMS_START>>>\n"
                "Category\tOriginal\tTranslation\n"
                "Person\t田中\t覆盖尝试\n"
                "Location\t王都\t王都\n"
                "organization\t騎士団\t骑士团\n"
                "<<<NEW_TERMS_END>>>"
            )
        }
    )
    assert len(parsed) == 3

    sg = SessionGlossary()
    sg.load_initial("init", repo_root=repo_root)
    added = sg.merge_terms(parsed)
    assert added == 2
    assert sg.to_flat_dict()["田中"] == "田中"
    matched = sg.match_for_texts(["王都の騎士団", "无关台词"])
    assert matched == {"王都": "王都", "騎士団": "骑士团"}

    saved_path = sg.save_to("saved_test", repo_root=repo_root)
    assert saved_path.is_file()
    reloaded = load_glossary_file(saved_path)
    assert {r["original"] for r in reloaded["Location"]} == {"王都"}

    sg.clear()
    assert sg.count() == 0


def test_decoupled_glossary_serial_and_concurrent_ephemeral(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    dict_dir = repo_root / "dict"
    dict_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = dict_dir / "日漫翻译提示词.yaml"
    prompt_bytes = b"system_prompt: |\n  Translate naturally.\n"
    prompt_path.write_bytes(prompt_bytes)

    ch_dir = tmp_path / "ch_gloss"
    p0 = _write_dummy_image(ch_dir / "1.png")
    p1 = _write_dummy_image(ch_dir / "2.png")
    _write_page_json(p0, [{"text": "アリアが来た", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    _write_page_json(p1, [{"text": "アリアは強い", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    proj = create_project([str(ch_dir)], profile="default")

    prompts_seen: list[str] = []

    def fake_invoke(binary: str, task_text: str, **kwargs: Any) -> dict[str, Any]:
        prompts_seen.append(task_text)
        if "#P0" in task_text:
            return {
                "summary": (
                    "<<<TRANSLATIONS_START>>>\n#P0\n0\t艾莉娅来了\n<<<TRANSLATIONS_END>>>\n"
                    "<<<NEW_TERMS_START>>>\nPerson\tアリア\t艾莉娅\n<<<NEW_TERMS_END>>>"
                )
            }
        return {
            "summary": (
                "<<<TRANSLATIONS_START>>>\n#P1\n0\t艾莉娅很强\n<<<TRANSLATIONS_END>>>"
            )
        }

    manifest = export_manifest(proj, untranslated_only=True, dedup=False, skip_punct=True)
    with (
        patch.object(gl_mod, "check_gemlatch_health", return_value={"ok": True}),
        patch.object(gl_mod, "find_gemlatch_binary", return_value="/bin/gemlatch"),
        patch.object(gl_mod, "_invoke_gemlatch", side_effect=fake_invoke),
    ):
        res = gl_mod.translate_via_gemlatch(
            proj,
            manifest,
            batch_pages=1,
            prompt_refresh_every=0,
            repo_root=repo_root,
            extract_glossary=True,
            save_glossary=False,
        )

    assert res["extracted_terms_count"] == 1
    assert res["saved_glossary_path"] == ""
    assert len(prompts_seen) == 2
    assert "アリア => 艾莉娅" in prompts_seen[1]
    assert prompt_path.read_bytes() == prompt_bytes
    assert not (repo_root / "dict" / "glossaries").exists()

    class _NoExtractWorker:
        def __enter__(self) -> "_NoExtractWorker":
            return self
        def __exit__(self, *args: Any) -> None:
            pass
        def run_stage(self, stage: str, image_paths: list[str], **kwargs: Any) -> dict[str, Any]:
            return {"ok": True, "items": [{"inpainted_path": image_paths[0]}]}

    prompts_seen.clear()
    with (
        patch.object(export_mod, "check_gemlatch_health", return_value={"ok": True}),
        patch.object(export_mod, "find_gemlatch_binary", return_value="/bin/gemlatch"),
        patch.object(export_mod, "find_repo_root", return_value=repo_root),
    ):
        c_res = export_mod.run_concurrent_pipeline(
            proj,
            batch_pages=1,
            prompt_refresh_every=0,
            no_render=True,
            extract_glossary=True,
            save_glossary=True,
            save_glossary_name="ch_gloss_saved",
            worker_factory=_NoExtractWorker,
            invoke_gemlatch_fn=fake_invoke,
        )

    assert c_res["extracted_terms_count"] == 1
    assert (repo_root / "dict" / "glossaries" / "ch_gloss_saved.yaml").is_file()
    assert len(prompts_seen) == 2
    assert "アリア => 艾莉娅" in prompts_seen[1]


def test_cli_glossary_commands_and_pipeline_help(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    gloss_dir = repo_root / "dict" / "glossaries"
    gloss_dir.mkdir(parents=True, exist_ok=True)
    target = gloss_dir / "demo.yaml"
    target.write_text("glossary:\n  Person:\n    - original: 佐藤\n      translation: 佐藤\n", encoding="utf-8")

    runner = CliRunner()
    with patch("cli_anything.manga_translator.core.glossary.find_repo_root", return_value=repo_root):
        r_list = runner.invoke(cli_mod.cli, ["--json", "glossary", "list"])
        assert r_list.exit_code == 0
        assert "demo" in r_list.output

        r_show = runner.invoke(cli_mod.cli, ["--json", "glossary", "show", "demo"])
        assert r_show.exit_code == 0
        assert "佐藤" in r_show.output

        r_del = runner.invoke(cli_mod.cli, ["--json", "glossary", "delete", "demo"])
        assert r_del.exit_code == 0
        assert not target.exists()

    r_help = runner.invoke(cli_mod.cli, ["pipeline", "run", "--help"])
    assert r_help.exit_code == 0
    for opt in ("--glossary", "--extract-glossary", "--save-glossary", "--save-glossary-name", "--self-translate"):
        assert opt in r_help.output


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


def test_cli_pipeline_run_mutual_exclusion_enforcement(tmp_path: Path) -> None:
    ch_dir = tmp_path / "ch_excl"
    _write_dummy_image(ch_dir / "1.png")
    runner = CliRunner()

    r1 = runner.invoke(cli_mod.cli, ["pipeline", "run", str(ch_dir), "--via", "gemlatch", "--self-translate"])
    assert r1.exit_code != 0
    assert "mutually exclusive" in r1.output

    r2 = runner.invoke(cli_mod.cli, ["pipeline", "run", str(ch_dir), "--self-translate", "--mention", "Gemlatch"])
    assert r2.exit_code != 0
    assert "mutually exclusive" in r2.output

    r3 = runner.invoke(cli_mod.cli, ["pipeline", "run", str(ch_dir), "--via", "agent", "--no-self-translate"])
    assert r3.exit_code != 0


def test_agent_self_translate_batch_missing_glossary_and_render(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.agent_translator import (
        abort_agent_session,
        get_agent_session_path,
        get_current_agent_batch,
        start_agent_session,
        submit_agent_batch,
    )

    repo_root = tmp_path / "repo"
    (repo_root / "dict").mkdir(parents=True)
    ch_dir = tmp_path / "ch_agent"
    p0 = _write_dummy_image(ch_dir / "1.png")
    p1 = _write_dummy_image(ch_dir / "2.png")
    p2 = _write_dummy_image(ch_dir / "3.png")
    _write_page_json(p0, [{"text": "花海咲季です", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    _write_page_json(p1, [{"text": "おはよう", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    _write_page_json(p2, [{"text": "花海咲季さん来て", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    proj = create_project([str(ch_dir)], profile="default")

    rendered_specs: list[str] = []
    inpainted_specs: list[str] = []

    def fake_inpaint(_proj: Any, *, pages_spec: Optional[str] = None, **_kw: Any) -> dict[str, Any]:
        inpainted_specs.append(str(pages_spec))
        return {"ok": True, "processed": 1, "items": []}

    def fake_render(_proj: Any, *, pages_spec: Optional[str] = None, **_kw: Any) -> dict[str, Any]:
        rendered_specs.append(str(pages_spec))
        return {"ok": True, "processed": 1, "items": [{"output_path": str(ch_dir / "Chinese" / f"{pages_spec}.png")}]}

    with (
        patch.object(export_mod, "run_inpaint", side_effect=fake_inpaint),
        patch.object(export_mod, "render", side_effect=fake_render),
        patch.object(gl_mod, "check_gemlatch_health", side_effect=AssertionError("GemLatch must NOT be called")),
    ):
        # 1. Start session with batch_pages=2 (3 pages -> 2 batches)
        r1 = start_agent_session(
            proj,
            batch_pages=2,
            concurrent=False,
            inpaint=True,
            no_render=False,
            extract_glossary=True,
            save_glossary=False,
            semantic_linebreak=False,
            repo_root=repo_root,
        )
        assert r1["status"] == "awaiting_agent_translation"
        assert r1["batch_index"] == 1 and r1["total_batches"] == 2
        assert r1["pages"] == [0, 1]
        assert Path(r1["source_tsv_file"]).is_file()

        # Resume check
        resumed = get_current_agent_batch(proj)
        assert resumed["batch_index"] == 1

        # 2. Submit partial batch 1 (missing page 1) -> returns missing_entries retry TSV
        r_miss = submit_agent_batch(
            proj,
            "#P0\n0\t我是花海咲季\n<<<NEW_TERMS_START>>>\nPerson\t花海咲季\t花海咲季\n<<<NEW_TERMS_END>>>",
            repo_root=repo_root,
        )
        assert r_miss["status"] == "missing_entries"
        assert r_miss["missing"]["missing_count"] == 1
        assert rendered_specs == []

        # 3. Submit missing line -> batch 1 immediately renders, advances to batch 2 with matched term!
        r2 = submit_agent_batch(proj, "#P1\n0\t早上好", repo_root=repo_root)
        assert r2["status"] == "awaiting_agent_translation"
        assert r2["batch_index"] == 2
        assert r2["matched_glossary"] == {"花海咲季": "花海咲季"}
        assert inpainted_specs == ["0,1"]
        assert rendered_specs == ["0,1"]

        # 4. Submit batch 2 -> completed, ephemeral glossary discarded (save_glossary=False)
        r_done = submit_agent_batch(proj, "#P2\n0\t花海咲季请过来", repo_root=repo_root)
        assert r_done["status"] == "completed"
        assert r_done["extracted_terms_count"] == 1
        assert r_done["saved_glossary_path"] == ""
        assert not (repo_root / "dict" / "glossaries").exists()
        assert not get_agent_session_path(proj).exists()
        assert rendered_specs == ["0,1", "2"]

    # Abort cleanup check
    _write_page_json(p0, [{"text": "テスト", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    start_agent_session(proj, batch_pages=1, concurrent=False, extract_glossary=False, repo_root=repo_root)
    assert get_agent_session_path(proj).is_file()
    ab = abort_agent_session(proj, repo_root=repo_root)
    assert ab["status"] == "aborted"
    assert not get_agent_session_path(proj).exists()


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


def test_agent_daemon_priority_and_drain(tmp_path: Path) -> None:
    import time
    from cli_anything.manga_translator.core.agent_daemon import (
        AgentDaemonClient,
        AgentGpuDaemonServer,
        _DaemonState,
    )

    ch_dir = tmp_path / "ch_daemon"
    p0 = _write_dummy_image(ch_dir / "0.png")
    p1 = _write_dummy_image(ch_dir / "1.png")
    p2 = _write_dummy_image(ch_dir / "2.png")
    proj = create_project([str(ch_dir)], profile="default")

    order: list[tuple[str, str]] = []
    gate = threading.Event()

    class MockWorker:
        def __enter__(self) -> "MockWorker":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def run_stage(self, stage: str, paths: list[str], **_kw: Any) -> dict[str, Any]:
            name = Path(paths[0]).name
            order.append((stage, name))
            if stage == "extract" and name == "2.png":
                gate.wait(timeout=1.0)
            if stage == "render":
                out = ch_dir / "Chinese" / name
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"PNG")
                return {"ok": True, "items": [{"output_path": str(out)}]}
            return {"ok": True, "items": []}

    work_dir = ch_dir / "manga_translator_work"
    state_path = work_dir / "agent_daemon.json"
    init_data = {
        "work_dir": str(work_dir),
        "state_path": str(state_path),
        "pages": proj["pages"],
        "prefetch_pages": [],
        "idle_timeout": 0,
    }
    token = "test-token-1234"
    dstate = _DaemonState(init_data, worker_cls=MockWorker)
    # Pre-queue prefetch [1] and render [0] while holding consumer lock so urgent [2] wins priority
    with dstate.cond:
        dstate.prefetch_extract = [1]
        dstate.render_queue = [{"pages": [0], "inpaint": False, "no_render": False, "preset": "chinese_png", "output_dir": None, "overwrite": True}]
        dstate.render_in_flight = 1
        dstate.current_task = {"stage": "render", "pages": [0]}

    server = AgentGpuDaemonServer(("127.0.0.1", 0), dstate, token)
    server.start_background_threads()
    srv_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    srv_thread.start()
    try:
        host, port = server.server_address[0], server.server_address[1]
        client = AgentDaemonClient(host, port, token)
        assert client.health()["ok"] is True

        # Wait for urgent [2]
        w = client.wait_extract([2], timeout_sec=5.0)
        assert w["ok"] is True and w["extracted"] == [2]

        # Now release held render_in_flight so queued render [0] runs after urgent [2]
        with dstate.cond:
            dstate.render_in_flight = 0
            dstate.current_task = None
            dstate.cond.notify_all()

        drained = client.drain_and_shutdown(timeout_sec=5.0)
        assert drained["ok"] is True
        assert ("extract", "2.png") in order
        assert len(drained["rendered_paths"]) == 1
    finally:
        server.shutdown_cleanly()


def test_agent_concurrent_lifecycle_retry_status_and_abort(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.agent_daemon import get_agent_daemon_path
    from cli_anything.manga_translator.core.agent_translator import (
        _project_work_dir,
        abort_agent_session,
        get_agent_session_path,
        get_agent_status,
        start_agent_session,
        submit_agent_batch,
    )

    ch_dir = tmp_path / "ch_conc"
    p0 = _write_dummy_image(ch_dir / "1.png")
    p1 = _write_dummy_image(ch_dir / "2.png")
    _write_page_json(p0, [{"text": "こんにちは", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    _write_page_json(p1, [{"text": "さようなら", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    proj = create_project([str(ch_dir)], profile="default")

    enqueued: list[list[int]] = []
    waited: list[list[int]] = []
    drained_calls = 0

    class FakeClient:
        def status(self) -> dict[str, Any]:
            return {
                "ok": True,
                "pid": 99999,
                "extracted_pages": [0, 1],
                "rendered_paths": [],
                "pending_extract": 0,
                "pending_render": len(enqueued),
                "failed_extract": {},
                "failed_render": {},
                "current_task": None,
                "idle_seconds": 0.1,
                "log_file": "",
                "worker_log_file": "",
            }

        def wait_extract(self, pages: list[int], timeout_sec: float = 300.0) -> dict[str, Any]:
            waited.append(list(pages))
            return {"ok": True, "extracted": list(pages), "failed": {}}

        def enqueue_render(self, pages: list[int], **_kw: Any) -> dict[str, Any]:
            enqueued.append(list(pages))
            return {"ok": True, "queued": list(pages)}

        def drain_and_shutdown(self, timeout_sec: float = 3600.0) -> dict[str, Any]:
            nonlocal drained_calls
            drained_calls += 1
            return {"ok": True, "rendered_paths": [str(ch_dir / "Chinese" / "all.png")], "failed_render": {}, "extracted_pages": [0, 1]}

    fake = FakeClient()
    r1 = start_agent_session(proj, batch_pages=1, concurrent=True, daemon_client=fake)
    assert r1["status"] == "awaiting_agent_translation"
    assert r1["pages"] == [0]
    assert "daemon" in r1

    # Missing-entry retry MUST NOT enqueue render
    r_miss = submit_agent_batch(proj, "", daemon_client=fake)
    assert r_miss["status"] == "missing_entries"
    assert enqueued == []

    # Submit page 0 -> enqueues render [0], advances to page 1
    r2 = submit_agent_batch(proj, "#P0\n0\t你好", daemon_client=fake)
    assert r2["status"] == "awaiting_agent_translation"
    assert r2["pages"] == [1]
    assert enqueued == [[0]]

    st = get_agent_status(proj, daemon_client=fake)
    assert st["active_session"] is True
    assert st["concurrent"] is True
    assert st["daemon_running"] is True

    # Submit page 1 -> enqueues render [1], drain_and_shutdown, finalized
    r_done = submit_agent_batch(proj, "#P1\n0\t再见", daemon_client=fake)
    assert r_done["status"] == "completed"
    assert drained_calls == 1
    assert enqueued == [[0], [1]]
    assert not get_agent_session_path(proj).exists()

    # CLI agent-status when inactive
    runner = CliRunner()
    proj_file = tmp_path / "proj.json"
    save_project(proj, proj_file)
    r_cli = runner.invoke(cli_mod.cli, ["--json", "--project", str(proj_file), "translate", "agent-status"])
    assert r_cli.exit_code == 0
    assert json.loads(r_cli.output)["active_session"] is False

    # Abort cleanup check with daemon state file
    _write_page_json(p0, [{"text": "テスト", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    start_agent_session(proj, batch_pages=1, concurrent=True, daemon_client=fake)
    dfile = get_agent_daemon_path(_project_work_dir(proj))
    dfile.write_text(json.dumps({"pid": 0, "host": "127.0.0.1", "port": 1, "token": "x"}), encoding="utf-8")
    with patch("cli_anything.manga_translator.core.agent_translator.stop_daemon", side_effect=lambda wd, force=False: dfile.unlink(missing_ok=True)):
        ab = abort_agent_session(proj)
        assert ab["status"] == "aborted"
        assert not dfile.exists()


def test_agent_concurrent_false_sync_fallback(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.agent_translator import start_agent_session, submit_agent_batch

    ch_dir = tmp_path / "ch_sync"
    p0 = _write_dummy_image(ch_dir / "1.png")
    _write_page_json(p0, [{"text": "テスト", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    proj = create_project([str(ch_dir)], profile="default")

    with (
        patch.object(export_mod, "run_inpaint", return_value={"ok": True, "items": []}) as m_inp,
        patch.object(export_mod, "render", return_value={"ok": True, "items": [{"output_path": str(ch_dir / "Chinese" / "1.png")}]}) as m_rnd,
    ):
        r1 = start_agent_session(proj, batch_pages=1, concurrent=False)
        assert r1["status"] == "awaiting_agent_translation"
        assert "daemon" not in r1
        done = submit_agent_batch(proj, "#P0\n0\t测试")
        assert done["status"] == "completed"
        assert m_inp.called and m_rnd.called


def test_daemon_idle_timeout_shutdown(tmp_path: Path) -> None:
    import time
    from cli_anything.manga_translator.core.agent_daemon import (
        AgentDaemonClient,
        AgentGpuDaemonServer,
        _DaemonState,
    )

    ch_dir = tmp_path / "ch_idle"
    _write_dummy_image(ch_dir / "0.png")
    proj = create_project([str(ch_dir)], profile="default")
    work_dir = ch_dir / "manga_translator_work"
    state_path = work_dir / "agent_daemon.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text("{}", encoding="utf-8")

    class DummyWorker:
        def __enter__(self) -> "DummyWorker":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    dstate = _DaemonState(
        {"work_dir": str(work_dir), "state_path": str(state_path), "pages": proj["pages"], "idle_timeout": 0.4},
        worker_cls=DummyWorker,
    )
    server = AgentGpuDaemonServer(("127.0.0.1", 0), dstate, "idle-tok")
    server.start_background_threads()
    srv_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    srv_thread.start()
    try:
        client = AgentDaemonClient(server.server_address[0], server.server_address[1], "idle-tok")
        assert client.health()["ok"] is True
        deadline = time.monotonic() + 3.0
        while state_path.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not state_path.exists()
    finally:
        server.shutdown_cleanly()



# ---------------------------------------------------------------------------
# Direct API translation (--via api) tests
# ---------------------------------------------------------------------------


def test_api_resolve_settings_and_sanitized_inspect(tmp_path: Path, monkeypatch) -> None:
    from cli_anything.manga_translator.core.api_translator import (
        inspect_api_config,
        resolve_api_runtime_settings,
    )

    repo = tmp_path / "repo"
    (repo / "config").mkdir(parents=True)
    (repo / "config" / "config.json").write_text(
        json.dumps(
            {
                "use_custom_api_params": True,
                "translator": {
                    "translator": "openai_hq",
                    "max_requests_per_minute": 12,
                },
            }
        ),
        encoding="utf-8",
    )
    (repo / "config" / "custom_api_params.json").write_text(
        json.dumps({"openai": {"temperature": 0.25}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "cli_anything.manga_translator.core.api_translator._load_dotenv_best_effort",
        lambda _root=None: None,
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-slot-one")
    monkeypatch.setenv("OPENAI_API_BASE", "https://proxy.example.com/v1")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY_2", "sk-secret-slot-two")
    monkeypatch.setenv("OPENAI_API_KEY_ROTATION_STRATEGY", "failover")

    settings = resolve_api_runtime_settings(repo_root=repo)
    assert settings.provider == "openai"
    assert settings.translator_name == "openai_hq"
    assert settings.base_url == "https://proxy.example.com/v1"
    assert settings.model == "gpt-4o-mini"
    assert len(settings.candidates) >= 2
    assert settings.max_requests_per_minute == 12
    assert settings.custom_api_params.get("openai", {}).get("temperature") == 0.25

    summary = inspect_api_config(repo_root=repo)
    assert summary["ok"] is True
    assert summary["provider"] == "openai"
    assert summary["slot_count"] >= 2
    serialized = json.dumps(summary)
    assert "sk-secret-slot-one" not in serialized
    assert "sk-secret-slot-two" not in serialized


def test_api_call_failover_and_multimodal_payloads(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.api_translator import (
        ApiRuntimeSettings,
        call_api_translate,
    )

    img = tmp_path / "p0.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG")

    calls: list[dict[str, Any]] = []

    def fake_post(url, headers, payload, timeout, proxy):
        calls.append({"url": url, "headers": headers, "payload": payload})
        if len(calls) == 1:
            return 429, {"error": "rate_limit"}, "rate limit exceeded"
        return (
            200,
            {"choices": [{"message": {"content": "<<<TRANSLATIONS_START>>>\n#P0\n0\t你好\n<<<TRANSLATIONS_END>>>"}}]},
            "",
        )

    settings = ApiRuntimeSettings(
        provider="openai",
        translator_name="openai",
        base_url="https://api.example.com/v1",
        model="gpt-4o",
        api_key="k1",
        candidates=[
            {"slot": 1, "api_key": "k1", "base_url": "https://api.example.com/v1", "model": "gpt-4o"},
            {"slot": 2, "api_key": "k2", "base_url": "https://api.example.com/v1", "model": "gpt-4o"},
        ],
        strategy="failover",
        custom_api_params={"openai": {"temperature": 0.2}},
        use_custom_api_params=True,
    )
    res = call_api_translate(
        "sys prompt",
        "user tsv",
        settings=settings,
        attach_files=[str(img)],
        http_post_fn=fake_post,
    )
    assert len(calls) == 2
    assert res["slot"] == 2
    assert "<<<TRANSLATIONS_START>>>" in res["summary"]
    # Verify multimodal image_url was attached
    user_msg = calls[1]["payload"]["messages"][-1]["content"]
    assert isinstance(user_msg, list)
    assert any(part.get("type") == "image_url" for part in user_msg)
    assert calls[1]["payload"]["temperature"] == 0.2

    # Verify Gemini inline_data multimodal payload
    gem_calls: list[dict[str, Any]] = []

    def fake_gem_post(url, headers, payload, timeout, proxy):
        gem_calls.append({"url": url, "payload": payload})
        return (
            200,
            {"candidates": [{"content": {"parts": [{"text": "<<<TRANSLATIONS_START>>>\n#P0\n0\t你好\n<<<TRANSLATIONS_END>>>"}]}}]},
            "",
        )

    gem_settings = ApiRuntimeSettings(
        provider="gemini",
        translator_name="gemini",
        base_url="https://generativelanguage.googleapis.com",
        model="gemini-2.0-flash",
        api_key="gk1",
        candidates=[
            {"slot": 1, "api_key": "gk1", "base_url": "https://generativelanguage.googleapis.com", "model": "gemini-2.0-flash"}
        ],
    )
    gres = call_api_translate(
        "sys prompt",
        "user tsv",
        settings=gem_settings,
        attach_files=[str(img)],
        http_post_fn=fake_gem_post,
    )
    assert gres["provider"] == "gemini"
    parts = gem_calls[0]["payload"]["contents"][0]["parts"]
    assert any("inline_data" in p for p in parts)


def test_concurrent_pipeline_via_api_batch_fallback_refusal_and_glossary(tmp_path: Path, monkeypatch) -> None:
    from cli_anything.manga_translator.core.api_translator import ApiTranslateError
    from cli_anything.manga_translator.core.export import run_concurrent_pipeline

    manga_dir = tmp_path / "api_book"
    manga_dir.mkdir()
    img0 = manga_dir / "01.png"
    img1 = manga_dir / "02.png"
    img0.write_bytes(b"\x89PNG\r\n\x1a\n")
    img1.write_bytes(b"\x89PNG\r\n\x1a\n")

    proj = create_project([str(manga_dir)], name="api_book")

    class _FakeWorker:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def run_stage(self, stage, image_paths, **kwargs):
            p = Path(image_paths[0])
            work_json = p.parent / "manga_translator_work" / "json" / f"{p.stem}_translations.json"
            work_json.parent.mkdir(parents=True, exist_ok=True)
            if stage == "extract":
                if p.stem == "01":
                    regs = [{"text": "太郎おはよう", "translation": "", "lines": 1}]
                else:
                    regs = [{"text": "禁断の台詞", "translation": "", "lines": 1}]
                work_json.write_text(json.dumps({str(p): {"regions": regs}}, ensure_ascii=False), encoding="utf-8")
                return {"ok": True, "items": [{"image_path": str(p), "json_path": str(work_json), "ok": True}]}
            if stage == "inpaint":
                return {"ok": True, "items": [{"image_path": str(p), "inpainted_path": str(p.with_suffix(".inp.png")), "ok": True}]}
            if stage == "render":
                out_dir = p.parent / "Chinese"
                out_dir.mkdir(exist_ok=True)
                out_p = out_dir / f"{p.stem}.png"
                out_p.write_bytes(b"rendered")
                return {"ok": True, "items": [{"image_path": str(p), "output_path": str(out_p), "ok": True}]}
            return {"ok": True, "items": []}

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-concurrent")

    def fake_api_call(sys_p, usr_p, *, settings, attach_files=None, timeout_sec=180, context_turns=None):
        # Batch with both pages: only return page 0 + extracted term, miss page 1
        if "#P0" in usr_p and "#P1" in usr_p:
            return {
                "summary": (
                    "<<<TRANSLATIONS_START>>>\n#P0\n0\t太郎早上好\n<<<TRANSLATIONS_END>>>\n"
                    "<<<NEW_TERMS_START>>>\nPerson\t太郎\t太郎\n<<<NEW_TERMS_END>>>"
                ),
                "provider": "openai",
                "model": "gpt-4o",
                "slot": 1,
            }
        # Single-page fallback for page 1: simulate safety refusal
        raise ApiTranslateError("PROHIBITED_CONTENT", error="api_refusal", refusal=True)

    res = run_concurrent_pipeline(
        proj,
        via="api",
        api_provider="openai",
        batch_pages=5,
        max_retries=2,
        skip_on_refusal=True,
        inpaint=True,
        no_render=False,
        extract_glossary=True,
        save_glossary=False,
        prompt_file="",
        worker_factory=_FakeWorker,
        api_call_fn=fake_api_call,
    )
    assert res["ok"] is True
    assert res["via"] == "api"
    assert res["translated_pages"] == 1
    assert res["rendered_pages"] == 1
    assert len(res["skipped_pages"]) == 1
    assert res["skipped_pages"][0]["page"] == 1
    assert res["extracted_terms_count"] == 1
    assert res["saved_glossary_path"] == ""
    assert (manga_dir / "Chinese" / "01.png").is_file()
    assert not (manga_dir / "Chinese" / "02.png").is_file()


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



# ---------------------------------------------------------------------------
# Pure-text dialogue coherence improvements tests
# ---------------------------------------------------------------------------


def test_order_regions_for_reading_fixes_rtl_horizontal_band_inversion(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.manifest import order_regions_for_reading

    # Reproduces Chapter 12.1 page 9: region 4 (left, y=1424) vs region 5 (right, y=1446)
    regions = [
        {"text": "ざんねん", "lines": [[[1150, 220], [1200, 220], [1200, 270], [1150, 270]]]},
        {"text": "残念", "lines": [[[1100, 220], [1146, 220], [1146, 268], [1100, 268]]]},
        {"text": "俺なら描ける", "lines": [[[260, 820], [330, 820], [330, 890], [260, 890]]]},
        {"text": "いやん♡", "lines": [[[720, 1300], [780, 1300], [780, 1350], [720, 1350]]]},
        {"text": "描いたことがあるから!", "lines": [[[220, 1400], [280, 1400], [280, 1448], [220, 1448]]]},
        {"text": "だって俺はあれを", "lines": [[[1100, 1420], [1170, 1420], [1170, 1472], [1100, 1472]]]},
    ]
    order = order_regions_for_reading(regions, right_to_left=True)
    # Right-side region 5 MUST precede left-side region 4 in the same horizontal band!
    assert order.index(5) < order.index(4)
    assert order[:3] == [0, 1, 2]

    # Verify export_manifest emits region 5 before region 4 while preserving their original IDs
    ch_dir = tmp_path / "rtl_book"
    img = _write_dummy_image(ch_dir / "009.png")
    _write_page_json(img, regions)
    proj = create_project([str(ch_dir)], name="rtl_book")
    manifest = export_manifest(proj, dedup=False, skip_punct=True)
    p0_rows = manifest["entries"]["pages"]["0"]
    ids = [r["id"] for r in p0_rows]
    assert ids.index(5) < ids.index(4)


def test_prev_context_turns_and_api_multiturn_injection(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.api_translator import (
        ApiRuntimeSettings,
        call_api_translate,
    )
    from cli_anything.manga_translator.core.manifest import (
        build_prev_context_turns,
        format_prev_context_block,
    )

    ch_dir = tmp_path / "ctx_book"
    p0 = _write_dummy_image(ch_dir / "1.png")
    p1 = _write_dummy_image(ch_dir / "2.png")
    p2 = _write_dummy_image(ch_dir / "3.png")
    p3 = _write_dummy_image(ch_dir / "4.png")
    _write_page_json(p0, [{"text": "おはよう", "translation": "早上好", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    _write_page_json(p1, [])  # empty page must be skipped
    _write_page_json(p2, [{"text": "試験開始!", "translation": "考试开始!", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    _write_page_json(p3, [{"text": "頑張ろう", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    proj = create_project([str(ch_dir)], name="ctx_book")

    turns = build_prev_context_turns(proj, 3, context_size=2)
    assert [t["page_index"] for t in turns] == [0, 2]
    block = format_prev_context_block(turns)
    assert "[Page 0]" in block and "[Page 2]" in block
    assert "#P0" not in block  # must not collide with active TSV page headers

    # OpenAI multi-turn injection
    captured_oai: list[dict[str, Any]] = []

    def fake_oai(url, headers, payload, timeout, proxy):
        captured_oai.append(payload)
        return 200, {"choices": [{"message": {"content": "<<<TRANSLATIONS_START>>>\n#P3\n0\t加油吧\n<<<TRANSLATIONS_END>>>"}}]}, ""

    oai_settings = ApiRuntimeSettings(
        provider="openai",
        translator_name="openai",
        base_url="https://api.example.com/v1",
        model="gpt-4o",
        api_key="k1",
        candidates=[{"slot": 1, "api_key": "k1", "base_url": "https://api.example.com/v1", "model": "gpt-4o"}],
    )
    call_api_translate("sys", "curr_user", settings=oai_settings, context_turns=turns, http_post_fn=fake_oai)
    roles = [m["role"] for m in captured_oai[0]["messages"]]
    assert roles == ["system", "user", "assistant", "user", "assistant", "user"]

    # Gemini multi-turn injection
    captured_gem: list[dict[str, Any]] = []

    def fake_gem(url, headers, payload, timeout, proxy):
        captured_gem.append(payload)
        return 200, {"candidates": [{"content": {"parts": [{"text": "<<<TRANSLATIONS_START>>>\n#P3\n0\t加油吧\n<<<TRANSLATIONS_END>>>"}]}}]}, ""

    gem_settings = ApiRuntimeSettings(
        provider="gemini",
        translator_name="gemini",
        base_url="https://generativelanguage.googleapis.com",
        model="gemini-2.0-flash",
        api_key="gk1",
        candidates=[{"slot": 1, "api_key": "gk1", "base_url": "https://generativelanguage.googleapis.com", "model": "gemini-2.0-flash"}],
    )
    call_api_translate("sys", "curr_user", settings=gem_settings, context_turns=turns, http_post_fn=fake_gem)
    gem_roles = [c["role"] for c in captured_gem[0]["contents"]]
    assert gem_roles == ["user", "model", "user", "model", "user"]


def test_no_static_cache_and_default_system_prompt_hq(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.agent_translator import start_agent_session
    from cli_anything.manga_translator.core.gemlatch_translator import (
        _build_task_prompt,
        resolve_default_prompt_file,
    )

    # Default prompt resolves to dict/system_prompt_hq.yaml
    default_p = resolve_default_prompt_file(None)
    assert default_p is not None and default_p.endswith("system_prompt_hq.yaml")
    rendered = _build_task_prompt(
        {"tsv": "#P0\n0\tテスト"},
        target_lang="CHS",
        prompt_instructions="TARGET: {{{target_lang}}}",
        glossary={},
        batch_index=1,
        total_batches=1,
        is_retry=False,
    )
    assert "TARGET: CHS" in rendered
    assert "{{{target_lang}}}" not in rendered
    assert "<<<TRANSLATIONS_START>>>" in rendered
    assert "<<<TRANSLATIONS_END>>>" in rendered
    assert "{_START_MARKER}" not in rendered
    assert "{_END_MARKER}" not in rendered

    # Static cache is completely disabled: both short and long repeated lines stay in source_tsv
    ch_dir = tmp_path / "no_cache_book"
    p0 = _write_dummy_image(ch_dir / "1.png")
    p1 = _write_dummy_image(ch_dir / "2.png")
    long_line = "これは十二文字以上のとても長い固定台詞テストです"
    _write_page_json(
        p0,
        [
            {"text": "残念", "translation": "真遗憾", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]},
            {"text": long_line, "translation": "这是一句超过十二字的固定长台词", "lines": [[[0, 20], [10, 20], [10, 30], [0, 30]]]},
        ],
    )
    _write_page_json(
        p1,
        [
            {"text": "残念", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]},
            {"text": long_line, "translation": "", "lines": [[[0, 20], [10, 20], [10, 30], [0, 30]]]},
        ],
    )
    proj = create_project([str(ch_dir)], name="no_cache_book")
    receipt = start_agent_session(proj, concurrent=False, prompt_file="", context_size=2)
    assert receipt["ok"] is True
    assert "残念" in receipt["source_tsv"]
    assert long_line in receipt["source_tsv"]
    assert receipt["cache_hits_in_batch"] == 0
    assert "[Page 0]" in receipt["previous_context"]



# ---------------------------------------------------------------------------
# Regression tests for 6 audited bugs
# ---------------------------------------------------------------------------


def test_serial_translate_via_api_batch_pages_no_typeerror(tmp_path: Path, monkeypatch) -> None:
    from cli_anything.manga_translator.core.api_translator import translate_via_api

    ch_dir = tmp_path / "serial_api_book"
    for i in range(3):
        p = _write_dummy_image(ch_dir / f"{i + 1}.png")
        _write_page_json(p, [{"text": f"台詞{i}", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    proj = create_project([str(ch_dir)], name="serial_api_book")
    manifest = export_manifest(proj, dedup=False, skip_punct=True)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-serial-test")
    monkeypatch.setattr(
        "cli_anything.manga_translator.core.api_translator._load_dotenv_best_effort",
        lambda _root=None: None,
    )
    batches_seen: list[str] = []

    def fake_call(sys_p, usr_p, *, settings, attach_files=None, timeout_sec=180, context_turns=None):
        batches_seen.append(usr_p)
        out_lines = ["<<<TRANSLATIONS_START>>>"]
        for line in usr_p.splitlines():
            if line.startswith("#P"):
                out_lines.append(line)
            elif "\t" in line:
                rid = line.split("\t")[0]
                out_lines.append(f"{rid}\t已翻{rid}")
        out_lines.append("<<<TRANSLATIONS_END>>>")
        return {"summary": "\n".join(out_lines), "provider": "openai", "model": "gpt-4o", "slot": 1}

    res = translate_via_api(
        proj,
        manifest,
        batch_pages=2,
        prompt_file="",
        api_provider="openai",
        call_fn=fake_call,
    )
    assert res["ok"] is True
    assert res["batches"] == 2
    assert len(batches_seen) == 2
    assert res["translated_regions"] == 3


def test_concurrent_pipeline_via_api_single_page_retry_uses_api_prompts_and_context(tmp_path: Path, monkeypatch) -> None:
    from cli_anything.manga_translator.core.export import run_concurrent_pipeline

    ch_dir = tmp_path / "api_single_retry"
    p0 = _write_dummy_image(ch_dir / "1.png")
    p1 = _write_dummy_image(ch_dir / "2.png")
    _write_page_json(p0, [{"text": "前頁", "translation": "前页", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    _write_page_json(p1, [{"text": "太郎だよ", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    proj = create_project([str(ch_dir)], name="api_single_retry")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-retry-test")

    class _FakeWorker:
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False
        def run_stage(self, stage, image_paths, **kwargs):
            img = Path(image_paths[0])
            if stage == "render":
                out = img.parent / "Chinese" / f"{img.stem}.png"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"PNG")
                return {"ok": True, "items": [{"image_path": str(img), "output_path": str(out), "ok": True}]}
            return {"ok": True, "items": [{"image_path": str(img), "inpainted_path": str(img), "ok": True}]}

    seen_calls: list[dict[str, Any]] = []

    def fake_api_call(sys_p, usr_p, *, settings, attach_files=None, timeout_sec=180, context_turns=None):
        seen_calls.append({"sys_p": sys_p, "usr_p": usr_p, "context_turns": context_turns})
        if len(seen_calls) == 1:
            return {"summary": "incomplete response without block", "provider": "openai", "model": "gpt-4o", "slot": 1}
        return {
            "summary": (
                "<<<TRANSLATIONS_START>>>\n#P1\n0\t我是太郎\n<<<TRANSLATIONS_END>>>\n"
                "<<<NEW_TERMS_START>>>\nPerson\t太郎\t太郎\n<<<NEW_TERMS_END>>>"
            ),
            "provider": "openai",
            "model": "gpt-4o",
            "slot": 1,
        }

    res = run_concurrent_pipeline(
        proj,
        via="api",
        api_provider="openai",
        batch_pages=1,
        max_retries=2,
        prompt_file="",
        extract_glossary=True,
        save_glossary=False,
        worker_factory=_FakeWorker,
        api_call_fn=fake_api_call,
    )
    assert res["ok"] is True
    assert len(seen_calls) == 2
    # Retry call must use clean API system prompt (no GemLatch report_task_done) and carry prev page context
    retry_call = seen_calls[1]
    assert retry_call["sys_p"] != ""
    assert "report_task_done" not in retry_call["sys_p"]
    assert "report_task_done" not in retry_call["usr_p"]
    assert retry_call["context_turns"] and retry_call["context_turns"][0]["page_index"] == 0
    assert res["extracted_terms_count"] == 1


def test_agent_daemon_client_bypasses_system_proxy(monkeypatch) -> None:
    from cli_anything.manga_translator.core.agent_daemon import AgentDaemonClient

    built_handlers: list[Any] = []

    class _DummyResp:
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False
        def read(self):
            return b'{"ok":true}'

    class _DummyOpener:
        def open(self, req, timeout=None):
            return _DummyResp()

    def fake_build_opener(*handlers):
        built_handlers.extend(handlers)
        return _DummyOpener()

    monkeypatch.setattr("urllib.request.build_opener", fake_build_opener)
    client = AgentDaemonClient("127.0.0.1", 12345, "tok")
    assert client.health() == {"ok": True}
    assert any(getattr(h, "proxies", None) == {} for h in built_handlers)


def test_agent_concurrent_resume_enqueues_skipped_translated_batch_for_render(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.agent_translator import start_agent_session

    ch_dir = tmp_path / "agent_resume_render"
    p0 = _write_dummy_image(ch_dir / "1.png")
    p1 = _write_dummy_image(ch_dir / "2.png")
    _write_page_json(p0, [{"text": "済", "translation": "已翻", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    _write_page_json(p1, [{"text": "未翻", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    proj = create_project([str(ch_dir)], name="agent_resume_render")

    enqueued_renders: list[list[int]] = []

    class _FakeDaemonClient:
        def wait_extract(self, pages, timeout_sec=300.0):
            return {"ok": True, "extracted": list(pages), "failed": {}}
        def enqueue_render(self, pages, **kwargs):
            enqueued_renders.append(list(pages))
            return {"ok": True, "queued": list(pages)}
        def status(self):
            return {"ok": True, "pid": 999, "extracted_pages": [0, 1], "pending_extract": 0, "pending_render": len(enqueued_renders)}

    receipt = start_agent_session(
        proj,
        batch_pages=1,
        concurrent=True,
        inpaint=True,
        no_render=False,
        prompt_file="",
        daemon_client=_FakeDaemonClient(),
    )
    assert receipt["ok"] is True
    assert receipt["pages"] == [1]
    assert enqueued_renders == [[0]]



# ---------------------------------------------------------------------------
# Regression tests for GemLatch recon audit (12 bugs)
# ---------------------------------------------------------------------------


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


def test_builtin_no_render_inpaint_runs_extract_before_inpaint(tmp_path: Path, monkeypatch) -> None:
    from cli_anything.manga_translator.core import export as exp_mod

    ch_dir = tmp_path / "builtin_order"
    _write_dummy_image(ch_dir / "1.png")
    proj = create_project([str(ch_dir)], name="builtin_order")

    order: list[str] = []
    monkeypatch.setattr(
        exp_mod,
        "run_extract",
        lambda *a, **kw: (order.append("extract") or {"ok": True, "processed": 1}),
    )
    monkeypatch.setattr(
        exp_mod,
        "run_inpaint",
        lambda *a, **kw: (order.append("inpaint") or {"ok": True, "processed": 1}),
    )

    res = exp_mod.run_pipeline(proj, via="builtin", inpaint=True, no_render=True)
    assert res["ok"] is True
    assert order == ["extract", "inpaint"]


def test_persistent_worker_resets_proc_on_timeout() -> None:
    from cli_anything.manga_translator.utils.manga_backend import PersistentBackendWorker

    worker = PersistentBackendWorker()
    killed: list[bool] = []

    class _HungProc:
        def __init__(self) -> None:
            self.stdin = self
            self.stdout = self

        def poll(self):
            return None

        def write(self, _s: str) -> None:
            pass

        def flush(self) -> None:
            pass

        def readline(self) -> str:
            import time as _t
            _t.sleep(0.5)
            return ""

        def kill(self) -> None:
            killed.append(True)

        def wait(self, timeout=None) -> int:
            return -9

    worker._proc = _HungProc()
    worker._log_file = Path("dummy.log")
    res = worker.run_stage("extract", ["a.png"], timeout_sec=0.05)
    assert res["ok"] is False
    assert "timed out" in res["error"]
    assert killed == [True]
    assert worker._proc is None


def test_translate_via_api_clears_glossary_in_finally_on_exception(tmp_path: Path, monkeypatch) -> None:
    from cli_anything.manga_translator.core.api_translator import ApiTranslateError, translate_via_api

    ch_dir = tmp_path / "api_finally_book"
    p0 = _write_dummy_image(ch_dir / "1.png")
    p1 = _write_dummy_image(ch_dir / "2.png")
    _write_page_json(p0, [{"text": "太郎だよ", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    _write_page_json(p1, [{"text": "次ページ", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}])
    proj = create_project([str(ch_dir)], name="api_finally_book")
    manifest = export_manifest(proj, dedup=False, skip_punct=True)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-finally-test")
    monkeypatch.setattr(
        "cli_anything.manga_translator.core.api_translator._load_dotenv_best_effort",
        lambda _root=None: None,
    )
    calls = 0

    def fake_call(sys_p, usr_p, *, settings, attach_files=None, timeout_sec=180, context_turns=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "summary": (
                    "<<<TRANSLATIONS_START>>>\n#P0\n0\t我是太郎\n<<<TRANSLATIONS_END>>>\n"
                    "<<<NEW_TERMS_START>>>\nPerson\t太郎\t太郎\n<<<NEW_TERMS_END>>>"
                ),
                "provider": "openai",
                "model": "gpt-4o",
                "slot": 1,
            }
        raise ApiTranslateError("auth expired", error="api_auth_error", exit_code=2)

    save_dir = tmp_path / "repo"
    (save_dir / "dict" / "glossaries").mkdir(parents=True)
    with pytest.raises(ApiTranslateError):
        translate_via_api(
            proj,
            manifest,
            batch_pages=1,
            prompt_file="",
            extract_glossary=True,
            save_glossary=True,
            save_glossary_name="saved_on_abort",
            api_provider="openai",
            call_fn=fake_call,
            repo_root=save_dir,
        )
    # Glossary extracted from batch 1 must have been persisted in finally: despite batch 2 auth error
    assert (save_dir / "dict" / "glossaries" / "saved_on_abort.yaml").is_file()



# ---------------------------------------------------------------------------
# Regression tests for Round-2 deep-audit bugs (9 fixes)
# ---------------------------------------------------------------------------


def test_get_original_txt_paths_handles_bracketed_filenames(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.manifest import get_original_txt_paths

    ch_dir = tmp_path / "bracket_book"
    img = _write_dummy_image(ch_dir / "[Group] Page [01].png")
    orig_dir = ch_dir / "manga_translator_work" / "originals"
    orig_dir.mkdir(parents=True)
    orig_txt = orig_dir / "[Group] Page [01]_original.txt"
    orig_txt.write_text("stale original", encoding="utf-8")

    hits = get_original_txt_paths(str(img))
    assert hits == [orig_txt]


def test_persistent_worker_respawns_after_timeout(monkeypatch) -> None:
    from cli_anything.manga_translator.utils.manga_backend import (
        PersistentBackendWorker,
        _WORKER_JSON_PREFIX,
    )

    worker = PersistentBackendWorker.__new__(PersistentBackendWorker)
    worker._lock = threading.Lock()
    worker._log_file = Path("dummy.log")

    class _HungProc:
        def __init__(self) -> None:
            self.stdin = self
            self.stdout = self
            self.closed = False

        def poll(self):
            return None

        def write(self, _s: str) -> None:
            pass

        def flush(self) -> None:
            pass

        def readline(self) -> str:
            import time as _t
            _t.sleep(0.3)
            return ""

        def kill(self) -> None:
            pass

        def wait(self, timeout=None) -> int:
            return -9

        def close(self) -> None:
            self.closed = True

    class _HealthyProc:
        def __init__(self) -> None:
            self.stdin = self
            self.stdout = self
            self._sent = False

        def poll(self):
            return None

        def write(self, _s: str) -> None:
            self._sent = True

        def flush(self) -> None:
            pass

        def readline(self) -> str:
            return _WORKER_JSON_PREFIX + json.dumps({"ok": True, "stage": "extract", "items": []}) + "\n"

    spawned: list[bool] = []

    def fake_spawn() -> None:
        spawned.append(True)
        worker._proc = _HealthyProc()

    hung = _HungProc()
    worker._proc = hung
    monkeypatch.setattr(worker, "_spawn_proc", fake_spawn)

    res1 = worker.run_stage("extract", ["a.png"], timeout_sec=0.05)
    assert res1["ok"] is False
    assert hung.closed is True
    assert worker._proc is None

    res2 = worker.run_stage("extract", ["a.png"], timeout_sec=5)
    assert spawned == [True]
    assert res2["ok"] is True


def test_standalone_decoupling_no_desktop_or_server_dirs() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    assert not (repo_root / "desktop_qt_ui").exists()
    assert not (repo_root / "manga_translator" / "server").exists()
    assert not (repo_root / "manga_translator" / "mode").exists()
    assert not (repo_root / "local_plugins").exists()

    import manga_translator.config as mt_cfg

    cfg = mt_cfg.Config()
    assert cfg.detector.detector.value == "default"
    assert cfg.inpainter.inpainter.value == "lama_large"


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


def test_cli_engine_param_commands_and_pipeline_flag_forwarding(tmp_path: Path, monkeypatch) -> None:
    from click.testing import CliRunner

    fake_repo = tmp_path / "repo"
    (fake_repo / "config").mkdir(parents=True)
    monkeypatch.setattr(
        "cli_anything.manga_translator.core.engine_params.find_repo_root",
        lambda: fake_repo,
    )

    runner = CliRunner()
    res_list = runner.invoke(cli_mod.cli, ["--json", "config", "list-params", "--section", "inpainter"])
    assert res_list.exit_code == 0, res_list.output
    data = json.loads(res_list.output)
    assert data["ok"] is True
    assert any(p["name"] == "inpainter.inpainter" for p in data["params"])

    res_set = runner.invoke(cli_mod.cli, ["--json", "config", "engine-set", "inpainter.inpainting_size", "1024"])
    assert res_set.exit_code == 0, res_set.output
    assert json.loads(res_set.output)["engine_config"]["inpainter"]["inpainting_size"] == 1024

    res_show = runner.invoke(cli_mod.cli, ["--json", "config", "engine-show"])
    assert res_show.exit_code == 0, res_show.output
    assert json.loads(res_show.output)["engine_config"]["inpainter"]["inpainting_size"] == 1024

    captured: dict[str, Any] = {}

    def fake_run_pipeline(proj, **kwargs):
        captured["kwargs"] = kwargs
        return {"ok": True, "via": kwargs.get("via"), "stages": {}}

    img = tmp_path / "001.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    monkeypatch.setattr(cli_mod, "run_pipeline", fake_run_pipeline)

    res_pipe = runner.invoke(
        cli_mod.cli,
        [
            "--json",
            "pipeline",
            "run",
            str(img),
            "--via",
            "agent",
            "--detector",
            "ctd",
            "--ocr",
            "hayai_ocr",
            "--inpainter",
            "lama_mpe",
            "--font-size-offset",
            "2",
            "--set",
            "detector.yolo_obb_conf=0.35",
        ],
    )
    assert res_pipe.exit_code == 0, res_pipe.output
    co = captured["kwargs"]["config_overrides"]
    assert co["detector"]["detector"] == "ctd"
    assert co["detector"]["yolo_obb_conf"] == 0.35
    assert co["ocr"]["ocr"] == "hayai_ocr"
    assert co["inpainter"]["inpainter"] == "lama_mpe"
    assert co["render"]["font_size_offset"] == 2


def test_panel_aware_reading_order_and_detection(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.manifest import (
        _sort_panels_reading_order,
        detect_manga_panels,
        order_regions_for_reading,
    )

    # Top full-width panel (P1) + tall right panel (P2) + 2 stacked left panels (P3, P4)
    p1 = (20, 20, 760, 180)
    p2 = (420, 230, 360, 550)
    p3 = (20, 230, 370, 250)
    p4 = (20, 510, 370, 270)
    sorted_panels = _sort_panels_reading_order([p4, p2, p3, p1], right_to_left=True)
    assert sorted_panels == [p1, p2, p3, p4]

    regions = [
        {"text": "left-bottom", "lines": [[[40, 530], [120, 530], [120, 560], [40, 560]]]},
        {"text": "right-tall", "lines": [[[500, 300], [600, 300], [600, 330], [500, 330]]]},
        {"text": "left-top", "lines": [[[40, 250], [120, 250], [120, 280], [40, 280]]]},
        {"text": "top-full", "lines": [[[600, 50], [700, 50], [700, 80], [600, 80]]]},
    ]
    order = order_regions_for_reading(
        regions,
        right_to_left=True,
        panels=[p4, p2, p3, p1],
    )
    assert order == [3, 1, 2, 0]

    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")

    img = np.full((800, 800), 255, dtype=np.uint8)
    for x, y, w, h in (p1, p2, p3, p4):
        cv2.rectangle(img, (x, y), (x + w, y + h), 60, thickness=-1)
    img_path = tmp_path / "panels.png"
    ok, encoded = cv2.imencode(".png", img)
    assert ok
    img_path.write_bytes(encoded.tobytes())

    detected = detect_manga_panels(img_path)
    assert len(detected) >= 4


def test_audit_project_translations(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.manifest import audit_project_translations

    ch_dir = tmp_path / "ch_qa"
    p0 = _write_dummy_image(ch_dir / "1.png")
    j0 = _write_page_json(
        p0,
        [
            {"text": "おはよう", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]},
            {"text": "アリス", "translation": "爱丽丝・莉泽", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]},
            {"text": "行くぞ！", "translation": "去吧ぞ", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]},
            {"text": "！？", "translation": "", "lines": [[[0, 0], [10, 0], [10, 10], [0, 10]]]},
        ],
    )
    proj = create_project([str(ch_dir)], profile="default")
    proj["pages"][0]["json_path"] = str(j0)

    report = audit_project_translations(proj, target_lang="CHS")
    assert report["ok"] is False
    assert report["empty_count"] == 1
    assert report["residual_kana_count"] == 1
    assert report["total_issues"] == 2
    kinds = {item["kind"] for item in report["issues"]}
    assert kinds == {"empty_translation", "residual_kana"}

    jp_report = audit_project_translations(proj, target_lang="JPN")
    assert jp_report["residual_kana_count"] == 0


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


def test_round1_audit_regressions(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.doctor import _check_gemlatch
    from cli_anything.manga_translator.core.manifest import (
        _sort_panels_reading_order,
        audit_project_translations,
        order_regions_for_reading,
    )

    # 1. Touching/slightly-overlapping horizontal gutter (gap <= 0 within tol) still splits cleanly.
    p_top = (0, 0, 1000, 302)
    p_bot_r = (510, 300, 490, 600)
    p_bot_l = (0, 300, 490, 600)
    assert _sort_panels_reading_order([p_bot_l, p_bot_r, p_top], right_to_left=True) == [
        p_top,
        p_bot_r,
        p_bot_l,
    ]

    # 2. High-res 4K page: exterior bubble near tall right panel edge matches right panel, not unmatched.
    panels_4k = [(2000, 100, 1800, 3600), (100, 100, 1800, 3600)]
    regs_4k = [
        {"lines": [[[200, 200], [500, 200], [500, 400], [200, 400]]]},      # inside left panel
        {"lines": [[[2900, 20], [3100, 20], [3100, 80], [2900, 80]]]},      # 20px above tall right panel edge (center is >1800px away)
    ]
    assert order_regions_for_reading(regs_4k, right_to_left=True, panels=panels_4k) == [1, 0]

    # 3. audit_project_translations tracks pages_skipped_missing_json.
    ch_dir = tmp_path / "ch_missing_json"
    _write_dummy_image(ch_dir / "1.png")
    proj = create_project([str(ch_dir)], profile="default")
    rep = audit_project_translations(proj, target_lang="CHS")
    assert rep["pages_checked"] == 0
    assert rep["pages_skipped_missing_json"] == 1

    # 4. _check_gemlatch handles malformed non-numeric port/cdp_port gracefully.
    chk = _check_gemlatch({"via": "agent", "port": "bad", "cdp_port": "oops", "gemlatch_bin": "__nonexistent__"})
    assert chk["status"] == "warn"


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


def test_parse_pages_spec_rejects_negative_and_malformed_ranges() -> None:
    from cli_anything.manga_translator.core.project import parse_pages_spec

    with pytest.raises(ValueError):
        parse_pages_spec("-1", 5)
    with pytest.raises(ValueError):
        parse_pages_spec("0--2", 5)
    with pytest.raises(ValueError):
        parse_pages_spec("abc", 5)
    assert parse_pages_spec("0,2-3", 5) == [0, 2, 3]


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


def test_run_logger_sanitize_log_data_redacts_secrets() -> None:
    from cli_anything.manga_translator.core.run_logger import sanitize_log_data

    payload = {
        "user_api_key": "sk-secret-12345",
        "empty_api_key": "",
        "none_token": None,
        "auth_token": "tok-abc-999",
        "nested": {
            "client_secret": "shh-secret",
            "db_password": "p@ssword!",
            "Authorization": "Bearer sk-live-xyz",
            "cookie": "sid=123",
            "credential_blob": "cred-1",
            "url": "https://generativelanguage.googleapis.com/v1beta/models/g:generateContent?key=AIzaSecretKey123&alt=json",
            "proxy": "http://alice:supersecret@proxy.local:8080",
            "note": "Header was Bearer sk-inline-token-99 and ok",
        },
        "safe": "hello",
    }
    cleaned = sanitize_log_data(payload)
    assert cleaned["user_api_key"] == "***REDACTED***"
    assert cleaned["empty_api_key"] == ""
    assert cleaned["none_token"] is None
    assert cleaned["auth_token"] == "***REDACTED***"
    assert cleaned["nested"]["client_secret"] == "***REDACTED***"
    assert cleaned["nested"]["db_password"] == "***REDACTED***"
    assert cleaned["nested"]["Authorization"] == "***REDACTED***"
    assert cleaned["nested"]["cookie"] == "***REDACTED***"
    assert cleaned["nested"]["credential_blob"] == "***REDACTED***"
    assert cleaned["nested"]["url"].endswith("?key=***REDACTED***&alt=json")
    assert cleaned["nested"]["proxy"] == "http://***REDACTED***@proxy.local:8080"
    assert cleaned["nested"]["note"] == "Header was Bearer ***REDACTED*** and ok"
    assert cleaned["safe"] == "hello"
    dumped = json.dumps(cleaned)
    for leaked in ("sk-secret-12345", "tok-abc-999", "shh-secret", "AIzaSecretKey123", "supersecret", "sk-inline-token-99"):
        assert leaked not in dumped


def test_run_logger_detail_levels_and_millisecond_ts(tmp_path: Path) -> None:
    import re
    from cli_anything.manga_translator.core.run_logger import append_run_log

    long_prompt = "P" * 5000
    event = {
        "event": "batch_response",
        "batch": 1,
        "elapsed_ms": 123.45,
        "prompt": long_prompt,
        "raw_reply": "R" * 4500,
        "translations": [{"id": "P0:0", "src": "おはよう", "dst": "早上好"}],
        "config_snapshot": {"agent_cli": {"via": "api"}},
    }

    p_full = tmp_path / "full.jsonl"
    append_run_log(p_full, event, detail_level="full", readable=False)
    rec_full = json.loads(p_full.read_text(encoding="utf-8").strip())
    assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}$", rec_full["ts"])
    assert rec_full["prompt"] == long_prompt
    assert rec_full["translations"] == [{"id": "P0:0", "src": "おはよう", "dst": "早上好"}]
    assert "config_snapshot" in rec_full

    p_detailed = tmp_path / "detailed.jsonl"
    append_run_log(p_detailed, event, detail_level="detailed", readable=False)
    rec_det = json.loads(p_detailed.read_text(encoding="utf-8").strip())
    assert rec_det["prompt"].endswith("...[truncated]")
    assert len(rec_det["prompt"]) == 4000 + len("...[truncated]")
    assert rec_det["raw_reply"].endswith("...[truncated]")
    assert rec_det["translations"] == [{"id": "P0:0", "src": "おはよう", "dst": "早上好"}]
    assert "config_snapshot" in rec_det

    p_std = tmp_path / "standard.jsonl"
    append_run_log(p_std, event, detail_level="standard", readable=False)
    rec_std = json.loads(p_std.read_text(encoding="utf-8").strip())
    assert rec_std["elapsed_ms"] == 123.45
    assert "prompt" not in rec_std
    assert "raw_reply" not in rec_std
    assert "translations" not in rec_std
    assert "config_snapshot" not in rec_std


def test_run_logger_readable_companion_log(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.run_logger import append_run_log, get_readable_log_path

    log_path = tmp_path / "sample_run.jsonl"
    append_run_log(
        log_path,
        {
            "event": "batch_response",
            "batch": 1,
            "elapsed_ms": 456.78,
            "translations": [
                {"id": "P0:0", "src": "こんにちは", "dst": "你好"},
                {"id": "P0:1", "src": "ありがとう", "dst": "谢谢"},
            ],
            "extracted_terms": [{"category": "Person", "original": "咲季", "translation": "咲季"}],
        },
        detail_level="full",
        readable=True,
    )
    readable_path = get_readable_log_path(log_path)
    assert readable_path is not None and readable_path.is_file()
    content = readable_path.read_text(encoding="utf-8")
    assert "[BATCH_RESPONSE]" in content
    assert "elapsed_ms=456.78" in content
    assert "[P0:0] こんにちは -> 你好" in content
    assert "[P0:1] ありがとう -> 谢谢" in content
    assert "[Person] 咲季 -> 咲季" in content


def test_run_logger_env_var_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cli_anything.manga_translator.core.run_logger import create_run_log_path, resolve_log_dir

    custom_dir = tmp_path / "isolated_logs"
    monkeypatch.setenv("MANGA_TRANSLATOR_LOG_DIR", str(custom_dir))
    assert resolve_log_dir() == custom_dir
    log_path = create_run_log_path("cli_test")
    assert log_path is not None
    assert log_path.parent == custom_dir
    assert log_path.name.startswith("cli_test_")
    assert log_path.suffix == ".jsonl"


def test_run_logger_usage_tokens_not_redacted_and_secrets_redacted() -> None:
    from cli_anything.manga_translator.core.run_logger import sanitize_log_data

    payload = {
        "usage": {
            "prompt_tokens": 1200,
            "completion_tokens": 350,
            "total_tokens": 1550,
            "cached_tokens": 100,
            "promptTokenCount": 900,
            "candidatesTokenCount": 200,
            "totalTokenCount": 1100,
        },
        "max_tokens": 4096,
        "token": "secret-raw-token",
        "auth_token": "secret-auth-token",
        "X-Agent-Token": "secret-header-token",
        "api_key": "sk-secret-key",
    }
    cleaned = sanitize_log_data(payload)
    assert cleaned["usage"]["prompt_tokens"] == 1200
    assert cleaned["usage"]["completion_tokens"] == 350
    assert cleaned["usage"]["total_tokens"] == 1550
    assert cleaned["usage"]["cached_tokens"] == 100
    assert cleaned["usage"]["promptTokenCount"] == 900
    assert cleaned["usage"]["candidatesTokenCount"] == 200
    assert cleaned["usage"]["totalTokenCount"] == 1100
    assert cleaned["max_tokens"] == 4096
    assert cleaned["token"] == "***REDACTED***"
    assert cleaned["auth_token"] == "***REDACTED***"
    assert cleaned["X-Agent-Token"] == "***REDACTED***"
    assert cleaned["api_key"] == "***REDACTED***"


def test_run_logger_settings_cache_and_clean_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from cli_anything.manga_translator.core.cli_config import save_cli_config
    from cli_anything.manga_translator.core.run_logger import (
        clean_run_logs,
        clear_log_settings_cache,
        get_log_settings,
        list_run_logs,
    )

    fake_repo = tmp_path / "repo"
    (fake_repo / "config").mkdir(parents=True)
    save_cli_config({"log_detail": "detailed", "log_readable": False}, repo_root=fake_repo)
    clear_log_settings_cache()

    read_calls = 0
    import cli_anything.manga_translator.core.run_logger as rl_mod

    orig_load = rl_mod.load_cli_config

    def _counting_load(root=None):
        nonlocal read_calls
        read_calls += 1
        return orig_load(root)

    monkeypatch.setattr(rl_mod, "load_cli_config", _counting_load)
    assert get_log_settings(fake_repo) == ("detailed", False)
    assert get_log_settings(fake_repo) == ("detailed", False)
    assert read_calls == 1

    save_cli_config({"log_detail": "standard", "log_readable": True}, repo_root=fake_repo)
    assert get_log_settings(fake_repo) == ("standard", True)
    assert read_calls == 2

    log_dir = tmp_path / "logs_clean_test"
    log_dir.mkdir(parents=True)
    monkeypatch.setenv("MANGA_TRANSLATOR_LOG_DIR", str(log_dir))
    for i in range(5):
        f = log_dir / f"cli_pipeline_20261220_10000{i}.jsonl"
        f.write_text('{"event":"test"}\n', encoding="utf-8")
        os.utime(f, (1700000000 + i * 10, 1700000000 + i * 10))
    assert len(list_run_logs()) == 5
    res = clean_run_logs(keep_latest=2)
    assert res["ok"] is True
    assert res["deleted_count"] == 3
    assert res["kept_count"] == 2
    assert len(list_run_logs()) == 2


def test_gemlatch_transient_tool_error_retries_whole_batch_in_fresh_chat(tmp_path: Path) -> None:
    proj, _p0, _p1, j0, j1 = _make_two_page_workspace(tmp_path)

    assert gl_mod._is_transient_tool_error(
        "Calling the Gemlatch get_pending_task tool timed out (DEADLINE_EXCEEDED: no response received within 20,000 ms)."
    )
    assert gl_mod._is_transient_tool_error(
        "I couldn't call get_pending_task because the maximum number of tool calls has been reached for this turn."
    )
    assert gl_mod._is_transient_tool_error("no tool calls remaining in this one")
    assert not gl_mod._is_transient_tool_error("normal translation failure")

    calls: list[dict[str, Any]] = []

    def _fake_invoke(binary: str, task_text: str, **kwargs: Any) -> dict[str, Any]:
        calls.append({"task_text": task_text, **kwargs})
        if len(calls) == 1:
            return {
                "summary": (
                    "I couldn't call get_pending_task because the maximum number of tool calls "
                    "has been reached for this turn."
                ),
                "chat_url": "https://gemini.google.com/app/stale-chat",
            }
        return {
            "summary": (
                "<<<TRANSLATIONS_START>>>\n"
                "#P0\n"
                "0\t早上好\n"
                "1\t你好\n"
                "2\t第一行[BR]第二行\n"
                "#P1\n"
                "0\t早上好\n"
                "1\t晚安\n"
                "<<<TRANSLATIONS_END>>>"
            ),
            "chat_url": "https://gemini.google.com/app/fresh-chat",
        }

    manifest = export_manifest(proj, untranslated_only=True, dedup=False, skip_punct=True)

    with (
        patch.object(gl_mod, "find_gemlatch_binary", return_value="gemlatch.exe"),
        patch.object(gl_mod, "check_gemlatch_health", return_value={"ok": True}),
        patch.object(gl_mod, "_invoke_gemlatch", side_effect=_fake_invoke),
    ):
        res = gl_mod.translate_via_gemlatch(
            proj,
            manifest,
            batch_pages=5,
            delete_old_chat=True,
            max_retries=2,
            skip_on_refusal=True,
        )

    assert res["ok"] is True
    assert len(calls) == 2
    # Second call must be a fresh chat retrying the WHOLE batch (both P0 and P1), deleting the old chat
    assert calls[1]["continue_chat"] is False
    assert calls[1]["delete_old_chat_url"] == "https://gemini.google.com/app/stale-chat"
    assert "#P0" in calls[1]["task_text"] and "#P1" in calls[1]["task_text"]
    assert res["patch"]["pages"][0][0] == {"translation": "早上好"}
    assert res["patch"]["pages"][1][1] == {"translation": "晚安"}


def test_via_cdp_exclusivity_health_and_concurrent_pipeline(tmp_path: Path) -> None:
    from cli_anything.manga_translator.core.cli_config import validate_cli_mode_exclusivity
    from cli_anything.manga_translator.core.web_cdp_translator import (
        check_cdp_health,
        detect_site_from_url,
        load_cdp_site_profile,
    )

    assert validate_cli_mode_exclusivity(
        via="cdp", self_translate=False, via_from_cli=True, self_translate_from_cli=False
    ) == ("cdp", False)
    with pytest.raises(ValueError):
        validate_cli_mode_exclusivity(
            via="cdp", self_translate=True, via_from_cli=True, self_translate_from_cli=True
        )

    assert detect_site_from_url("https://gemini.google.com/app/abc") == "gemini"
    assert detect_site_from_url("https://chat.deepseek.com/a/chat") == "deepseek"
    assert detect_site_from_url("https://chatgpt.com/c/123") == "chatgpt"
    assert "input_selectors" in load_cdp_site_profile("gemini")

    # Mock check_cdp_health
    def _fake_fetch(url: str, timeout_sec: float = 5.0, method: str = "GET") -> Any:
        if url.endswith("/json/version"):
            return {"Browser": "Edg/132.0", "webSocketDebuggerUrl": "ws://127.0.0.1:9333/devtools/browser/1"}
        return [
            {"type": "page", "title": "Google Gemini", "url": "https://gemini.google.com/app/test"},
            {"type": "page", "title": "New Tab", "url": "edge://newtab"},
        ]

    with patch("cli_anything.manga_translator.core.web_cdp_translator._fetch_cdp_json", side_effect=_fake_fetch):
        health = check_cdp_health(cdp_port=9333, site="gemini")
    assert health["ok"] is True
    assert health["total_tabs"] == 2
    assert health["detected_sites"] == ["gemini"]
    assert len(health["matched_tabs"]) == 1

    # CLI check-cdp smoke test
    runner = CliRunner()
    with patch("cli_anything.manga_translator.core.web_cdp_translator.check_cdp_health", return_value=health):
        cli_res = runner.invoke(cli_mod.cli, ["--json", "translate", "check-cdp", "--cdp-port", "9333"])
    assert cli_res.exit_code == 0, cli_res.output
    assert json.loads(cli_res.output)["ok"] is True

    # End-to-end concurrent pipeline via="cdp" must NOT call check_gemlatch_health or find_gemlatch_binary
    proj, _p0, _p1, j0, j1 = _make_two_page_workspace(tmp_path)
    cdp_calls: list[dict[str, Any]] = []

    def _fake_cdp_invoke(task_text: str, **kwargs: Any) -> dict[str, Any]:
        cdp_calls.append({"task_text": task_text, **kwargs})
        if len(cdp_calls) == 1:
            return {
                "summary": "I cannot fulfill this request due to safety policy.",
                "chat_url": "https://gemini.google.com/app/cdp-old",
                "ui_mode": "cdp_direct",
            }
        return {
            "summary": (
                "<<<TRANSLATIONS_START>>>\n"
                "#P0\n"
                "0\t早上好\n"
                "1\t你好\n"
                "2\t第一行[BR]第二行\n"
                "#P1\n"
                "0\t早上好\n"
                "1\t晚安\n"
                "<<<TRANSLATIONS_END>>>"
            ),
            "chat_url": "https://gemini.google.com/app/cdp-new",
            "ui_mode": "cdp_direct",
        }

    class _DummyWorker:
        def __init__(self, *a: Any, **kw: Any) -> None:
            self.log_file = ""

        def __enter__(self) -> "_DummyWorker":
            return self

        def __exit__(self, *exc: Any) -> None:
            self.close()

        def run_stage(self, stage: str, image_paths: list[str], **kw: Any) -> dict[str, Any]:
            return {"ok": True, "items": [{"image_path": p, "ok": True, "output_path": p} for p in image_paths]}

        def close(self) -> None:
            pass

    with (
        patch.object(export_mod, "check_gemlatch_health", side_effect=AssertionError("must not call gemlatch health")),
        patch.object(export_mod, "find_gemlatch_binary", side_effect=AssertionError("must not look up gemlatch binary")),
    ):
        res = export_mod.run_concurrent_pipeline(
            proj,
            via="cdp",
            cdp_port=9333,
            cdp_site="gemini",
            batch_pages=5,
            inpaint=False,
            no_render=True,
            delete_old_chat=True,
            worker_factory=_DummyWorker,
            invoke_gemlatch_fn=_fake_cdp_invoke,
        )

    assert res["ok"] is True
    assert len(cdp_calls) == 2
    assert cdp_calls[1]["continue_chat"] is False
    assert cdp_calls[1]["delete_old_chat_url"] == "https://gemini.google.com/app/cdp-old"
    e0 = next(iter(json.loads(j0.read_text(encoding="utf-8")).values()))
    e1 = next(iter(json.loads(j1.read_text(encoding="utf-8")).values()))
    assert e0["regions"][0]["translation"] == "早上好"
    assert e1["regions"][1]["translation"] == "晚安"


def test_cdp_review_fixes_unit(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    import sys
    import types

    from cli_anything.manga_translator.core import web_cdp_translator as cdp_mod

    # 1. invalid_cdp_site -> exit_code 13
    with pytest.raises(cdp_mod.WebCdpError) as exc_info:
        cdp_mod.load_cdp_site_profile("unsupported_site")
    assert exc_info.value.exit_code == 13
    assert exc_info.value.error == "invalid_cdp_site"

    with pytest.raises(cdp_mod.WebCdpError) as exc_info2:
        cdp_mod._select_or_open_tab("http://127.0.0.1:9333", cdp_site="unsupported_site")
    assert exc_info2.value.exit_code == 13
    assert exc_info2.value.error == "invalid_cdp_site"

    # 2. resolve_cdp_endpoint remote guard + env override
    monkeypatch.delenv("MANGA_TRANSLATOR_ALLOW_REMOTE_CDP", raising=False)
    assert cdp_mod.resolve_cdp_endpoint(cdp_url="http://127.0.0.1:9333/") == "http://127.0.0.1:9333"
    assert cdp_mod.resolve_cdp_endpoint(cdp_url="http://localhost:9333") == "http://localhost:9333"
    assert cdp_mod.resolve_cdp_endpoint(cdp_url="http://[::1]:9333") == "http://[::1]:9333"
    with pytest.raises(cdp_mod.WebCdpError) as rem_exc:
        cdp_mod.resolve_cdp_endpoint(cdp_url="http://192.168.1.50:9333")
    assert rem_exc.value.exit_code == 12
    assert rem_exc.value.error == "cdp_remote_forbidden"
    assert cdp_mod.resolve_cdp_endpoint(cdp_url="http://192.168.1.50:9333", allow_remote=True) == "http://192.168.1.50:9333"
    monkeypatch.setenv("MANGA_TRANSLATOR_ALLOW_REMOTE_CDP", "yes")
    assert cdp_mod.resolve_cdp_endpoint(cdp_url="http://192.168.1.50:9333") == "http://192.168.1.50:9333"
    monkeypatch.delenv("MANGA_TRANSLATOR_ALLOW_REMOTE_CDP", raising=False)

    # 3. auto tab selection deterministic priority
    tabs_rev = [
        {"type": "page", "id": "t-qwen", "url": "https://chat.qwen.ai/", "webSocketDebuggerUrl": "ws://127.0.0.1:9333/qwen"},
        {"type": "page", "id": "t-ds", "url": "https://chat.deepseek.com/", "webSocketDebuggerUrl": "ws://127.0.0.1:9333/ds"},
        {"type": "page", "id": "t-gpt", "url": "https://chatgpt.com/", "webSocketDebuggerUrl": "ws://127.0.0.1:9333/gpt"},
        {"type": "page", "id": "t-gem", "url": "https://gemini.google.com/app", "webSocketDebuggerUrl": "ws://127.0.0.1:9333/gem"},
    ]
    with patch.object(cdp_mod, "list_cdp_tabs", return_value=tabs_rev):
        site_key, tab, created_new = cdp_mod._select_or_open_tab("http://127.0.0.1:9333", cdp_site="auto")
    assert (site_key, tab["id"], created_new) == ("gemini", "t-gem", False)
    with patch.object(cdp_mod, "list_cdp_tabs", return_value=tabs_rev[:-1]):
        site_key2, tab2, created_new2 = cdp_mod._select_or_open_tab("http://127.0.0.1:9333", cdp_site="auto")
    assert (site_key2, tab2["id"], created_new2) == ("chatgpt", "t-gpt", False)

    # 4. Newly created tab is closed on failure
    closed_tabs: list[tuple[str, str]] = []

    def _fake_close(endpoint: str, tab_id: str, timeout_sec: float = 5.0) -> bool:
        closed_tabs.append((endpoint, tab_id))
        return True

    async def _fail_interaction(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise cdp_mod.WebCdpError("boom", exit_code=12, error="cdp_connection_error")

    with (
        patch.object(
            cdp_mod,
            "_select_or_open_tab",
            return_value=("gemini", {"id": "NEW_TAB_42", "webSocketDebuggerUrl": "ws://127.0.0.1:9333/p/42"}, True),
        ),
        patch.object(cdp_mod, "_close_cdp_tab", side_effect=_fake_close),
        patch.object(cdp_mod, "_run_cdp_interaction", side_effect=_fail_interaction),
    ):
        with pytest.raises(cdp_mod.WebCdpError):
            cdp_mod.invoke_web_cdp("hello", cdp_port=9333, cdp_site="gemini")
    assert closed_tabs == [("http://127.0.0.1:9333", "NEW_TAB_42")]

    # 5. websockets exception wrapped as exit_code 12 (cdp_connection_error)
    class _FakeWsError(Exception):
        pass

    fake_ws_exc = types.SimpleNamespace(WebSocketException=_FakeWsError)

    def _fake_connect(*args: Any, **kwargs: Any):
        raise _FakeWsError("socket dropped")

    fake_ws_mod = types.SimpleNamespace(exceptions=fake_ws_exc, connect=_fake_connect)
    monkeypatch.setitem(sys.modules, "websockets", fake_ws_mod)
    monkeypatch.setitem(sys.modules, "websockets.exceptions", fake_ws_exc)

    with pytest.raises(cdp_mod.WebCdpError) as ws_err:
        asyncio.run(
            cdp_mod._run_cdp_interaction(
                "ws://127.0.0.1:9333/devtools/page/1",
                "hi",
                site_key="gemini",
                profile=cdp_mod.load_cdp_site_profile("gemini"),
                timeout_sec=2,
                continue_chat=True,
                delete_old_chat_url=None,
                attach_files=None,
            )
        )
    assert ws_err.value.exit_code == 12
    assert ws_err.value.error == "cdp_connection_error"

    # 6. Helper fake WS for polling behavior tests (no new response + real timeout + unclosed code fence)
    class _FakeWs:
        def __init__(self, poll_states: list[dict[str, Any]]) -> None:
            self._queue: list[str] = []
            self._poll_states = list(poll_states)
            self._poll_idx = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: Any):
            return False

        async def send(self, raw: str) -> None:
            req = json.loads(raw)
            msg_id = req["id"]
            method = req["method"]
            params = req.get("params") or {}
            value: Any = {}
            if method == "Runtime.evaluate":
                expr = str(params.get("expression") or "")
                if expr == "window.location.href":
                    value = "https://gemini.google.com/app/test"
                elif "offsetParent !== null) return s;" in expr:
                    value = "div.ql-editor"
                elif "lastText" in expr:
                    value = {"count": 1, "lastText": "OLD ANSWER", "sel": "model-response .markdown"}
                elif "range.selectNodeContents" in expr:
                    value = True
                elif "btn.click()" in expr:
                    value = True
                elif "stopSels" in expr:
                    if self._poll_idx < len(self._poll_states):
                        value = self._poll_states[self._poll_idx]
                        self._poll_idx += 1
                    else:
                        value = self._poll_states[-1]
                else:
                    value = None
                self._queue.append(json.dumps({"id": msg_id, "result": {"result": {"value": value}}}))
            else:
                self._queue.append(json.dumps({"id": msg_id, "result": {}}))

        async def recv(self) -> str:
            return self._queue.pop(0)

    # 6a. No new response raises cdp_no_response (exit 5) with real effective_timeout (2.0s), NOT old answer
    old_only_states = [{"generating": False, "count": 1, "text": "OLD ANSWER", "url": "https://gemini.google.com/app/test"}]
    fake_ws_mod.connect = lambda *a, **kw: _FakeWs(old_only_states)

    fake_now = [0.0]

    def _adv_monotonic() -> float:
        return fake_now[0]

    async def _fast_sleep(sec: float) -> None:
        fake_now[0] += float(sec)

    with (
        patch.object(cdp_mod.time, "monotonic", side_effect=_adv_monotonic),
        patch.object(cdp_mod.asyncio, "sleep", side_effect=_fast_sleep),
    ):
        with pytest.raises(cdp_mod.WebCdpError) as no_resp_err:
            asyncio.run(
                cdp_mod._run_cdp_interaction(
                    "ws://127.0.0.1:9333/devtools/page/1",
                    "translate",
                    site_key="gemini",
                    profile=cdp_mod.load_cdp_site_profile("gemini"),
                    timeout_sec=2,
                    continue_chat=True,
                    delete_old_chat_url=None,
                    attach_files=None,
                )
            )
    assert no_resp_err.value.exit_code == 5
    assert no_resp_err.value.error == "cdp_no_response"
    assert "2.0s" in str(no_resp_err.value)

    # 6b. Unclosed code fence resets stability; closed text requires 5 stable ticks when saw_generating=False
    unclosed = "```tsv\n0\t你好"
    closed = "```tsv\n0\t你好\n```"
    fence_ws = _FakeWs(
        [
            {"generating": False, "count": 2, "text": unclosed, "url": "https://gemini.google.com/app/new"},
            {"generating": False, "count": 2, "text": unclosed, "url": "https://gemini.google.com/app/new"},
            {"generating": False, "count": 2, "text": unclosed, "url": "https://gemini.google.com/app/new"},
            {"generating": False, "count": 2, "text": unclosed, "url": "https://gemini.google.com/app/new"},
            {"generating": False, "count": 2, "text": unclosed, "url": "https://gemini.google.com/app/new"},
            {"generating": False, "count": 2, "text": unclosed, "url": "https://gemini.google.com/app/new"},
            {"generating": False, "count": 2, "text": closed, "url": "https://gemini.google.com/app/new"},
            {"generating": False, "count": 2, "text": closed, "url": "https://gemini.google.com/app/new"},
            {"generating": False, "count": 2, "text": closed, "url": "https://gemini.google.com/app/new"},
            {"generating": False, "count": 2, "text": closed, "url": "https://gemini.google.com/app/new"},
            {"generating": False, "count": 2, "text": closed, "url": "https://gemini.google.com/app/new"},
            {"generating": False, "count": 2, "text": closed, "url": "https://gemini.google.com/app/new"},
        ]
    )
    fake_ws_mod.connect = lambda *a, **kw: fence_ws
    fake_now[0] = 0.0
    with (
        patch.object(cdp_mod.time, "monotonic", side_effect=_adv_monotonic),
        patch.object(cdp_mod.asyncio, "sleep", side_effect=_fast_sleep),
    ):
        res_fence = asyncio.run(
            cdp_mod._run_cdp_interaction(
                "ws://127.0.0.1:9333/devtools/page/1",
                "translate",
                site_key="gemini",
                profile=cdp_mod.load_cdp_site_profile("gemini"),
                timeout_sec=30,
                continue_chat=True,
                delete_old_chat_url=None,
                attach_files=None,
            )
        )
    assert res_fence["summary"] == closed
    assert fence_ws._poll_idx == 12

    # 7. run_pipeline with via="cdp" and concurrent=False must use serial path
    proj, _p0, _p1, _j0, _j1 = _make_two_page_workspace(tmp_path)
    with (
        patch.object(export_mod, "run_extract", return_value={"ok": True, "processed": 2, "failed": 0}),
        patch.object(export_mod, "run_concurrent_pipeline", side_effect=AssertionError("must not call concurrent")),
        patch("cli_anything.manga_translator.core.web_cdp_translator.check_cdp_health", return_value={"ok": True, "url": "http://127.0.0.1:9333"}),
        patch(
            "cli_anything.manga_translator.core.web_cdp_translator.invoke_web_cdp",
            return_value={
                "summary": "<<<TRANSLATIONS_START>>>\n# PAGE 0\n0\t早上好\n# PAGE 1\n1\t晚安\n<<<TRANSLATIONS_END>>>",
                "chat_url": "https://gemini.google.com/app/serial",
                "ui_mode": "cdp_direct",
            },
        ),
    ):
        serial_res = export_mod.run_pipeline(
            proj,
            via="cdp",
            concurrent=False,
            inpaint=False,
            no_render=True,
        )
    assert serial_res["ok"] is True
    assert serial_res["stages"]["translate_cdp"]["concurrent"] is False


def test_cdp_review_fixes(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify remote CDP error handling, sentinel completion, serial reuse, and reply meta."""
    import asyncio
    import sys
    import types
    from click.testing import CliRunner
    from cli_anything.manga_translator import manga_translator_cli as cli_mod
    from cli_anything.manga_translator.core import doctor as doctor_mod
    from cli_anything.manga_translator.core import export as export_mod
    from cli_anything.manga_translator.core import gemlatch_translator as gl_mod
    from cli_anything.manga_translator.core import web_cdp_translator as cdp_mod

    monkeypatch.delenv("MANGA_TRANSLATOR_ALLOW_REMOTE_CDP", raising=False)

    # 1. check_cdp_health catches WebCdpError for remote URL
    health = cdp_mod.check_cdp_health(cdp_url="http://192.168.1.50:9333")
    assert health["ok"] is False
    assert health["error"] == "cdp_remote_forbidden"
    assert health["exit_code"] == 12

    # 2. CLI translate check-cdp exits 12 with cdp_remote_forbidden
    runner = CliRunner()
    cli_res = runner.invoke(
        cli_mod.cli,
        ["--json", "translate", "check-cdp", "--cdp-url", "http://192.168.1.50:9333"],
    )
    assert cli_res.exit_code == 12, cli_res.output
    payload = json.loads(cli_res.output)
    assert payload["ok"] is False
    assert payload["error"] == "cdp_remote_forbidden"

    # 3. doctor _check_cdp returns warn instead of crashing on remote cdp_url
    doc_check = doctor_mod._check_cdp({"cdp_url": "http://192.168.1.50:9333", "cdp_port": 9333})
    assert doc_check["status"] == "warn"
    assert doc_check["details"]["error"] == "cdp_remote_forbidden"

    # 4. _run_cdp_interaction waits for <<<TRANSLATIONS_END>>> and finishes promptly (2 ticks) once closed
    partial = "<<<TRANSLATIONS_START>>>\n# PAGE 0\n0\t你好"
    complete = "<<<TRANSLATIONS_START>>>\n# PAGE 0\n0\t你好\n<<<TRANSLATIONS_END>>>"

    class _FakeWsSentinel:
        def __init__(self, states: list[dict[str, Any]]) -> None:
            self._states = states
            self._poll_idx = 0

        async def __aenter__(self) -> "_FakeWsSentinel":
            return self

        async def __aexit__(self, *args: Any) -> bool:
            return False

        async def send(self, raw: str) -> None:
            msg = json.loads(raw)
            self._last_id = msg["id"]
            self._last_method = msg["method"]
            self._last_params = msg.get("params") or {}

        async def recv(self) -> str:
            method = self._last_method
            params = self._last_params
            if method == "Runtime.evaluate":
                expr = str(params.get("expression") or "")
                if "stopSels" in expr:
                    idx = min(self._poll_idx, len(self._states) - 1)
                    self._poll_idx += 1
                    return json.dumps({"id": self._last_id, "result": {"result": {"value": self._states[idx]}}})
                if "lastText" in expr:
                    return json.dumps({"id": self._last_id, "result": {"result": {"value": {"count": 0, "lastText": ""}}}})
                if "send_js" in expr or "btn.click" in expr:
                    return json.dumps({"id": self._last_id, "result": {"result": {"value": True}}})
                if "focus" in expr:
                    return json.dumps({"id": self._last_id, "result": {"result": {"value": True}}})
                if "v.length" in expr:
                    return json.dumps({"id": self._last_id, "result": {"result": {"value": 100}}})
                if "window.location.href" in expr:
                    return json.dumps({"id": self._last_id, "result": {"result": {"value": "https://gemini.google.com/app"}}})
                return json.dumps({"id": self._last_id, "result": {"result": {"value": "ok"}}})
            return json.dumps({"id": self._last_id, "result": {}})

    fake_ws_mod = types.ModuleType("websockets")
    sentinel_ws = _FakeWsSentinel(
        [
            {"generating": False, "count": 1, "text": partial, "url": "https://gemini.google.com/app/s1"},
            {"generating": False, "count": 1, "text": partial, "url": "https://gemini.google.com/app/s1"},
            {"generating": False, "count": 1, "text": partial, "url": "https://gemini.google.com/app/s1"},
            {"generating": False, "count": 1, "text": partial, "url": "https://gemini.google.com/app/s1"},
            {"generating": False, "count": 1, "text": partial, "url": "https://gemini.google.com/app/s1"},
            {"generating": False, "count": 1, "text": complete, "url": "https://gemini.google.com/app/s1"},
            {"generating": False, "count": 1, "text": complete, "url": "https://gemini.google.com/app/s1"},
            {"generating": False, "count": 1, "text": complete, "url": "https://gemini.google.com/app/s1"},
            {"generating": False, "count": 1, "text": complete, "url": "https://gemini.google.com/app/s1"},
        ]
    )
    fake_ws_mod.connect = lambda *a, **kw: sentinel_ws
    fake_now = [0.0]

    def _adv_monotonic() -> float:
        fake_now[0] += 0.1
        return fake_now[0]

    async def _fast_sleep(_delay: float) -> None:
        fake_now[0] += 0.1

    monkeypatch.setitem(sys.modules, "websockets", fake_ws_mod)
    with (
        patch.object(cdp_mod.time, "monotonic", side_effect=_adv_monotonic),
        patch.object(cdp_mod.asyncio, "sleep", side_effect=_fast_sleep),
    ):
        res_sentinel = asyncio.run(
            cdp_mod._run_cdp_interaction(
                "ws://127.0.0.1:9333/devtools/page/1",
                "Output between <<<TRANSLATIONS_START>>> and <<<TRANSLATIONS_END>>>",
                site_key="gemini",
                profile=cdp_mod.load_cdp_site_profile("gemini"),
                timeout_sec=30,
                continue_chat=True,
                delete_old_chat_url=None,
                attach_files=None,
            )
        )
    assert res_sentinel["summary"] == complete
    # 5 partial ticks must NOT accept early; 3 complete ticks (seen + 2 stable) finish at index 8
    assert sentinel_ws._poll_idx == 8

    # 5. Serial --via cdp --no-concurrent routes through translate_via_gemlatch with skip_gateway_check=True
    proj, _p0, _p1, _j0, _j1 = _make_two_page_workspace(tmp_path)
    captured_kwargs: dict[str, Any] = {}

    def _fake_translate_via_gemlatch(*args: Any, **kwargs: Any) -> dict[str, Any]:
        captured_kwargs.update(kwargs)
        return {
            "ok": True,
            "batches": 1,
            "translated_dedup": 0,
            "translated_regions": 2,
            "missing": {"missing_dedup": [], "missing_regions": [], "missing_count": 0},
            "skipped_batches": [],
            "extracted_terms_count": 0,
            "saved_glossary_path": "",
            "log_file": "",
            "patch": {"dedup": {}, "pages": {0: {0: {"translation": "早上好"}}, 1: {1: {"translation": "晚安"}}}},
        }

    with (
        patch.object(export_mod, "run_extract", return_value={"ok": True, "processed": 2, "failed": 0}),
        patch.object(export_mod, "run_concurrent_pipeline", side_effect=AssertionError("must not call concurrent")),
        patch("cli_anything.manga_translator.core.web_cdp_translator.check_cdp_health", return_value={"ok": True, "url": "http://127.0.0.1:9333"}),
        patch.object(export_mod, "translate_via_gemlatch", side_effect=_fake_translate_via_gemlatch),
    ):
        serial_res = export_mod.run_pipeline(
            proj,
            via="cdp",
            concurrent=False,
            inpaint=False,
            no_render=True,
        )
    assert serial_res["ok"] is True
    assert captured_kwargs.get("skip_gateway_check") is True
    assert callable(captured_kwargs.get("invoke_fn"))

    # 6. _extract_reply_meta preserves attachment_verified and prompt_truncated fields
    meta = gl_mod._extract_reply_meta(
        {
            "attachment_verified": False,
            "prompt_truncated": True,
            "prompt_expected_len": 1000,
            "prompt_inserted_len": 400,
            "provider": "cdp",
        }
    )
    assert meta["attachment_verified"] is False
    assert meta["prompt_truncated"] is True
    assert meta["prompt_expected_len"] == 1000
    assert meta["prompt_inserted_len"] == 400
    assert meta["provider"] == "cdp"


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


def test_cdp_anti_detection_hardening(monkeypatch) -> None:
    import asyncio
    import sys
    import types

    from cli_anything.manga_translator.core import web_cdp_translator as cdp_mod

    class _FakeWsRecording:
        def __init__(self, reply_text: str, send_rect: Any, url: str = "https://gemini.google.com/app/test") -> None:
            self._reply_text = reply_text
            self._send_rect = send_rect
            self._url = url
            self.calls: list[tuple[str, dict[str, Any]]] = []

        async def __aenter__(self) -> "_FakeWsRecording":
            return self

        async def __aexit__(self, *args: Any) -> bool:
            return False

        async def send(self, raw: str) -> None:
            msg = json.loads(raw)
            self._last_id = msg["id"]
            self._last_method = msg["method"]
            self._last_params = msg.get("params") or {}
            self.calls.append((self._last_method, self._last_params))

        async def recv(self) -> str:
            if self._last_method == "Runtime.evaluate":
                expr = str(self._last_params.get("expression") or "")
                if "stopSels" in expr:
                    val: Any = {"generating": False, "count": 1, "text": self._reply_text, "url": self._url}
                elif "lastText" in expr:
                    val = {"count": 0, "lastText": ""}
                elif "getBoundingClientRect" in expr:
                    val = self._send_rect
                elif "focus" in expr:
                    val = True
                elif "v.length" in expr:
                    val = 100
                elif "window.location.href" in expr:
                    val = self._url
                else:
                    val = "ok"
                return json.dumps({"id": self._last_id, "result": {"result": {"value": val}}})
            return json.dumps({"id": self._last_id, "result": {}})

    fake_ws_mod = types.ModuleType("websockets")
    monkeypatch.setitem(sys.modules, "websockets", fake_ws_mod)

    async def _no_sleep(_sec: float) -> None:
        return None

    # 1. Plain-text mode skips Runtime.enable and DOM.enable, uses native mouse events when send button rect exists
    ws_mouse = _FakeWsRecording(
        "<<<TRANSLATIONS_START>>>\n0\t你好\n<<<TRANSLATIONS_END>>>",
        {"x": 420.0, "y": 760.0, "width": 36.0, "height": 36.0},
    )
    fake_ws_mod.connect = lambda *a, **kw: ws_mouse
    with patch.object(cdp_mod.asyncio, "sleep", side_effect=_no_sleep):
        res_ok = asyncio.run(
            cdp_mod._run_cdp_interaction(
                "ws://127.0.0.1:9333/devtools/page/1",
                "Output <<<TRANSLATIONS_START>>> and <<<TRANSLATIONS_END>>>",
                site_key="gemini",
                profile=cdp_mod.load_cdp_site_profile("gemini"),
                timeout_sec=10,
                continue_chat=True,
                delete_old_chat_url=None,
                attach_files=None,
            )
        )
    assert "<<<TRANSLATIONS_END>>>" in res_ok["summary"]
    methods_mouse = [m for m, _ in ws_mouse.calls]
    assert "Runtime.enable" not in methods_mouse
    assert "DOM.enable" not in methods_mouse
    mouse_types = [p.get("type") for m, p in ws_mouse.calls if m == "Input.dispatchMouseEvent"]
    assert mouse_types == ["mouseMoved", "mousePressed", "mouseReleased"]
    for m, p in ws_mouse.calls:
        if m == "Input.dispatchMouseEvent":
            assert abs(p["x"] - 420.0) <= 2.0
            assert abs(p["y"] - 760.0) <= 2.0
            if p["type"] in ("mousePressed", "mouseReleased"):
                assert p["button"] == "left"
                assert p["clickCount"] == 1

    # 2. Missing send button rect falls back to Enter keyDown/keyUp
    ws_key = _FakeWsRecording("ok reply", None)
    fake_ws_mod.connect = lambda *a, **kw: ws_key
    with patch.object(cdp_mod.asyncio, "sleep", side_effect=_no_sleep):
        asyncio.run(
            cdp_mod._run_cdp_interaction(
                "ws://127.0.0.1:9333/devtools/page/1",
                "hello",
                site_key="gemini",
                profile=cdp_mod.load_cdp_site_profile("gemini"),
                timeout_sec=10,
                continue_chat=True,
                delete_old_chat_url=None,
                attach_files=None,
            )
        )
    key_events = [(p.get("type"), p.get("key")) for m, p in ws_key.calls if m == "Input.dispatchKeyEvent"]
    assert key_events == [("keyDown", "Enter"), ("keyUp", "Enter")]
    assert not any(m == "Input.dispatchMouseEvent" for m, _ in ws_key.calls)

    # 3. _detect_rate_limit_or_captcha handles rate limit, captcha, challenge URL, and ignores manga translations
    assert cdp_mod._detect_rate_limit_or_captcha("Too many requests, try again later.", "https://gemini.google.com/app") == (
        "cdp_rate_limited",
        15,
    )
    assert cdp_mod._detect_rate_limit_or_captcha("请求过于频繁，请稍后再试", "https://gemini.google.com/app") == (
        "cdp_rate_limited",
        15,
    )
    assert cdp_mod._detect_rate_limit_or_captcha("Please verify you are human", "https://gemini.google.com/app") == (
        "cdp_captcha_required",
        4,
    )
    assert cdp_mod._detect_rate_limit_or_captcha("", "https://www.google.com/sorry/index") == (
        "cdp_captcha_required",
        4,
    )
    assert cdp_mod._detect_rate_limit_or_captcha("", "https://example.com/cdn-cgi/challenge-platform/h/b") == (
        "cdp_captcha_required",
        4,
    )
    assert (
        cdp_mod._detect_rate_limit_or_captcha(
            "<<<TRANSLATIONS_START>>>\n0\tToo many requests! Are you a robot?\n<<<TRANSLATIONS_END>>>",
            "https://gemini.google.com/app",
        )
        is None
    )

    # 4. Polling loop raises WebCdpError(exit_code=15, error="cdp_rate_limited") immediately
    ws_rl = _FakeWsRecording("You've reached your limit. Please try again later.", {"x": 100.0, "y": 100.0, "width": 30.0, "height": 30.0})
    fake_ws_mod.connect = lambda *a, **kw: ws_rl
    with (
        patch.object(cdp_mod.asyncio, "sleep", side_effect=_no_sleep),
        pytest.raises(cdp_mod.WebCdpError) as rl_err,
    ):
        asyncio.run(
            cdp_mod._run_cdp_interaction(
                "ws://127.0.0.1:9333/devtools/page/1",
                "translate",
                site_key="gemini",
                profile=cdp_mod.load_cdp_site_profile("gemini"),
                timeout_sec=30,
                continue_chat=True,
                delete_old_chat_url=None,
                attach_files=None,
            )
        )
    assert rl_err.value.exit_code == 15
    assert rl_err.value.error == "cdp_rate_limited"

    # 5. Cooldown respects MANGA_TRANSLATOR_CDP_COOLDOWN=0 and explicit short range
    sleep_calls: list[float] = []

    async def _fake_interaction(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"summary": "done", "chat_url": "https://gemini.google.com/app/c1"}

    monkeypatch.setenv("MANGA_TRANSLATOR_CDP_COOLDOWN", "0")
    monkeypatch.setattr(cdp_mod, "_LAST_CDP_FINISH_TS", cdp_mod.time.monotonic())
    with (
        patch.object(cdp_mod, "_select_or_open_tab", return_value=("gemini", {"id": "t1", "webSocketDebuggerUrl": "ws://127.0.0.1:9333/p"}, False)),
        patch.object(cdp_mod, "_run_cdp_interaction", side_effect=_fake_interaction),
        patch.object(cdp_mod.time, "sleep", side_effect=lambda s: sleep_calls.append(float(s))),
    ):
        cdp_mod.invoke_web_cdp("batch 2", cdp_port=9333, cdp_site="gemini", continue_chat=True)
    assert sleep_calls == []

    monkeypatch.delenv("MANGA_TRANSLATOR_CDP_COOLDOWN", raising=False)
    fake_clock = [100.0]
    monkeypatch.setattr(cdp_mod, "_LAST_CDP_FINISH_TS", 99.98)
    with (
        patch.object(cdp_mod.time, "monotonic", side_effect=lambda: fake_clock[0]),
        patch.object(cdp_mod, "_select_or_open_tab", return_value=("gemini", {"id": "t1", "webSocketDebuggerUrl": "ws://127.0.0.1:9333/p"}, False)),
        patch.object(cdp_mod, "_run_cdp_interaction", side_effect=_fake_interaction),
        patch.object(cdp_mod.time, "sleep", side_effect=lambda s: sleep_calls.append(float(s))),
    ):
        cdp_mod.invoke_web_cdp("batch 3", cdp_port=9333, cdp_site="gemini", continue_chat=True, cooldown_range=(0.05, 0.06))
    assert len(sleep_calls) == 1
    assert 0.025 <= sleep_calls[0] <= 0.045


def test_cdp_anti_detection_recheck_fixes(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    import sys
    import types

    from cli_anything.manga_translator.core import export as export_mod
    from cli_anything.manga_translator.core import web_cdp_translator as cdp_mod

    # 1. Valid send rect + no submit effect after click: mousePressed has buttons=1, mouseReleased buttons=0, Enter fallback sent
    class _FakeWsNoSubmitEffect:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []
            self.submit_probes = 0

        async def __aenter__(self) -> "_FakeWsNoSubmitEffect":
            return self

        async def __aexit__(self, *args: Any) -> bool:
            return False

        async def send(self, raw: str) -> None:
            msg = json.loads(raw)
            self._last_id = msg["id"]
            self._last_method = msg["method"]
            self._last_params = msg.get("params") or {}
            self.calls.append((self._last_method, self._last_params))

        async def recv(self) -> str:
            if self._last_method == "Runtime.evaluate":
                expr = str(self._last_params.get("expression") or "")
                if "submitInputSels" in expr:
                    self.submit_probes += 1
                    val: Any = False
                elif "stopSels" in expr:
                    val = {"generating": False, "count": 1, "text": "ok reply", "url": "https://gemini.google.com/app/test"}
                elif "lastText" in expr:
                    val = {"count": 0, "lastText": ""}
                elif "getBoundingClientRect" in expr:
                    val = {"x": 300.0, "y": 700.0, "width": 32.0, "height": 32.0}
                elif "focus" in expr:
                    val = True
                elif "v.length" in expr:
                    val = 100
                elif "window.location.href" in expr:
                    val = "https://gemini.google.com/app/test"
                else:
                    val = "ok"
                return json.dumps({"id": self._last_id, "result": {"result": {"value": val}}})
            return json.dumps({"id": self._last_id, "result": {}})

    fake_ws_mod = types.ModuleType("websockets")
    ws_nosub = _FakeWsNoSubmitEffect()
    fake_ws_mod.connect = lambda *a, **kw: ws_nosub
    monkeypatch.setitem(sys.modules, "websockets", fake_ws_mod)

    sleep_durations: list[float] = []

    async def _track_sleep(sec: float) -> None:
        sleep_durations.append(float(sec))

    with patch.object(cdp_mod.asyncio, "sleep", side_effect=_track_sleep):
        res_fallback = asyncio.run(
            cdp_mod._run_cdp_interaction(
                "ws://127.0.0.1:9333/devtools/page/1",
                "hello manga",
                site_key="gemini",
                profile=cdp_mod.load_cdp_site_profile("gemini"),
                timeout_sec=10,
                continue_chat=True,
                delete_old_chat_url=None,
                attach_files=None,
            )
        )
    assert res_fallback["summary"] == "ok reply"
    assert ws_nosub.submit_probes == 2
    mouse_events = [p for m, p in ws_nosub.calls if m == "Input.dispatchMouseEvent"]
    assert [p["type"] for p in mouse_events] == ["mouseMoved", "mousePressed", "mouseReleased"]
    assert mouse_events[1]["buttons"] == 1
    assert mouse_events[2]["buttons"] == 0
    key_events = [(p.get("type"), p.get("key")) for m, p in ws_nosub.calls if m == "Input.dispatchKeyEvent"]
    assert key_events == [("keyDown", "Enter"), ("keyUp", "Enter")]

    # 2. Cooldown applies when continue_chat=False and _LAST_CDP_FINISH_TS > 0; tab open failure still updates timestamp
    monkeypatch.delenv("MANGA_TRANSLATOR_CDP_COOLDOWN", raising=False)
    sleep_calls: list[float] = []
    fake_clock = [200.0]
    monkeypatch.setattr(cdp_mod, "_LAST_CDP_FINISH_TS", 199.98)

    async def _fake_interaction(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"summary": "done", "chat_url": "https://gemini.google.com/app/c2"}

    with (
        patch.object(cdp_mod.time, "monotonic", side_effect=lambda: fake_clock[0]),
        patch.object(cdp_mod, "_select_or_open_tab", return_value=("gemini", {"id": "t1", "webSocketDebuggerUrl": "ws://127.0.0.1:9333/p"}, False)),
        patch.object(cdp_mod, "_run_cdp_interaction", side_effect=_fake_interaction),
        patch.object(cdp_mod.time, "sleep", side_effect=lambda s: sleep_calls.append(float(s))),
    ):
        cdp_mod.invoke_web_cdp("retry batch", cdp_port=9333, cdp_site="gemini", continue_chat=False, cooldown_range=(0.05, 0.06))
    assert len(sleep_calls) == 1
    assert 0.025 <= sleep_calls[0] <= 0.045

    fake_clock[0] = 250.0
    monkeypatch.setattr(cdp_mod, "_LAST_CDP_FINISH_TS", 100.0)
    with (
        patch.object(cdp_mod.time, "monotonic", side_effect=lambda: fake_clock[0]),
        patch.object(
            cdp_mod,
            "_select_or_open_tab",
            side_effect=cdp_mod.WebCdpError("open failed", exit_code=12, error="cdp_tab_open_failed"),
        ),
        patch.object(cdp_mod.time, "sleep", side_effect=lambda s: sleep_calls.append(float(s))),
        pytest.raises(cdp_mod.WebCdpError),
    ):
        cdp_mod.invoke_web_cdp("tab fail", cdp_port=9333, cdp_site="gemini", continue_chat=False, cooldown_range=(0.0, 0.0))
    assert cdp_mod._LAST_CDP_FINISH_TS == 250.0

    # 3. _detect_rate_limit_or_captcha ignores TSV / #P0 / # PAGE lines
    assert cdp_mod._detect_rate_limit_or_captcha("0\tToo many requests!", "https://gemini.google.com/app") is None
    assert cdp_mod._detect_rate_limit_or_captcha("#P0\nToo many requests!", "https://gemini.google.com/app") is None
    assert cdp_mod._detect_rate_limit_or_captcha("# PAGE 0\nVerify you are human", "https://gemini.google.com/app") is None
    assert cdp_mod._detect_rate_limit_or_captcha("# page 1\nRequest limit reached", "https://gemini.google.com/app") is None

    # 4. run_concurrent_pipeline via="cdp" with 2 batches sends continue_chat=False then True
    proj, _p0, _p1, j0, j1 = _make_two_page_workspace(tmp_path)
    cdp_calls: list[dict[str, Any]] = []

    def _fake_cdp_batch(task_text: str, **kwargs: Any) -> dict[str, Any]:
        cdp_calls.append({"task_text": task_text, **kwargs})
        if len(cdp_calls) == 1:
            return {
                "summary": "<<<TRANSLATIONS_START>>>\n#P0\n0\t早上好\n1\t走吧\n2\t第一行第二行\n<<<TRANSLATIONS_END>>>",
                "chat_url": "https://gemini.google.com/app/cdp-b1",
                "ui_mode": "cdp_direct",
            }
        return {
            "summary": "<<<TRANSLATIONS_START>>>\n#P1\n0\t早上好\n1\t晚安\n<<<TRANSLATIONS_END>>>",
            "chat_url": "https://gemini.google.com/app/cdp-b1",
            "ui_mode": "cdp_direct",
        }

    class _DummyWorker:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_DummyWorker":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def extract_page(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"ok": True}

        def render_page(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"ok": True}

    with (
        patch("cli_anything.manga_translator.core.web_cdp_translator.check_cdp_health", return_value={"ok": True, "url": "http://127.0.0.1:9333"}),
        patch.object(export_mod, "find_gemlatch_binary", side_effect=AssertionError("must not look up gemlatch binary")),
    ):
        res = export_mod.run_concurrent_pipeline(
            proj,
            via="cdp",
            cdp_port=9333,
            cdp_site="gemini",
            batch_pages=1,
            inpaint=False,
            no_render=True,
            worker_factory=_DummyWorker,
            invoke_gemlatch_fn=_fake_cdp_batch,
        )

    assert res["ok"] is True
    assert len(cdp_calls) == 2
    assert cdp_calls[0]["continue_chat"] is False
    assert cdp_calls[1]["continue_chat"] is True
    e0 = next(iter(json.loads(j0.read_text(encoding="utf-8")).values()))
    e1 = next(iter(json.loads(j1.read_text(encoding="utf-8")).values()))
    assert e0["regions"][0]["translation"] == "早上好"
    assert e1["regions"][1]["translation"] == "晚安"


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


def test_koharu_openai_bridge_sync_and_stream(tmp_path: Path) -> None:
    """Verify KoharuOpenAiBridge /health, /v1/models, sync JSON cleaning, multimodal base64, SSE stream, and continue_chat reset."""
    import base64
    import urllib.request

    from cli_anything.manga_translator.contracts.models import TranslateReply
    from cli_anything.manga_translator.engines.koharu.openai_bridge import (
        DEFAULT_BRIDGE_MODEL_ID,
        KoharuOpenAiBridge,
        extract_json_object_text,
    )

    # Unit check for extract_json_object_text
    assert extract_json_object_text('Here is your result:\n```json\n{"0": "你好"}\n```\nThanks!') == '{"0": "你好"}'
    assert extract_json_object_text("plain non-json text") == "plain non-json text"

    calls: list[dict[str, Any]] = []
    captured_image_bytes: list[bytes] = []

    def _fake_translate(prompt: str, attachments: Optional[list[str]], continue_chat: bool) -> TranslateReply:
        if attachments:
            for att_path in attachments:
                p = Path(att_path)
                assert p.is_file(), f"Attachment not found on disk: {att_path}"
                captured_image_bytes.append(p.read_bytes())
        calls.append(
            {
                "prompt": prompt,
                "attachments": list(attachments) if attachments else [],
                "continue_chat": continue_chat,
            }
        )
        idx = len(calls)
        return TranslateReply(
            text=f'Sure! Here is JSON:\n```json\n{{"turn": {idx}, "translation": "译文{idx}"}}\n```',
            provider="fake",
        )

    log_path = tmp_path / "koharu_bridge.jsonl"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    sample_png = b"\x89PNG\r\n\x1a\nfake-png-bytes"
    sample_b64 = base64.b64encode(sample_png).decode("ascii")

    with KoharuOpenAiBridge(
        translate_fn=_fake_translate,
        port=0,
        supports_continue_chat=True,
        multimodal=True,
        log_path=log_path,
    ) as bridge:
        assert bridge.port > 0
        assert bridge.base_url == f"http://127.0.0.1:{bridge.port}/v1"

        # 1. GET /health
        with opener.open(f"http://127.0.0.1:{bridge.port}/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["ok"] is True
            assert health["bridge"] == "koharu-openai-bridge"
            assert health["port"] == bridge.port

        # 2. GET /v1/models
        with opener.open(f"{bridge.base_url}/models", timeout=5) as resp:
            assert resp.status == 200
            models = json.loads(resp.read().decode("utf-8"))
            assert models["object"] == "list"
            assert models["data"][0]["id"] == DEFAULT_BRIDGE_MODEL_ID
            assert models["data"][0]["context_length"] == 128000

        # 3. POST /v1/chat/completions (stream=False, multimodal base64 + fenced JSON reply)
        req1_body = {
            "model": DEFAULT_BRIDGE_MODEL_ID,
            "stream": False,
            "messages": [
                {"role": "system", "content": "Translate manga to Chinese JSON."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Page 1: おはよう"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{sample_b64}"},
                        },
                    ],
                },
            ],
        }
        req1 = urllib.request.Request(
            f"{bridge.base_url}/chat/completions",
            data=json.dumps(req1_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req1, timeout=5) as resp:
            assert resp.status == 200
            data1 = json.loads(resp.read().decode("utf-8"))
            assert data1["object"] == "chat.completion"
            content1 = data1["choices"][0]["message"]["content"]
            assert json.loads(content1) == {"turn": 1, "translation": "译文1"}

        assert calls[0]["continue_chat"] is False
        assert "[SYSTEM]" in calls[0]["prompt"]
        assert "[USER]" in calls[0]["prompt"]
        assert len(captured_image_bytes) == 1
        assert captured_image_bytes[0] == sample_png

        # 4. POST /v1/chat/completions (stream=True, history grew -> continue_chat=True & only_latest_user)
        req2_body = {
            "model": DEFAULT_BRIDGE_MODEL_ID,
            "stream": True,
            "messages": [
                {"role": "system", "content": "Translate manga to Chinese JSON."},
                {"role": "user", "content": "Page 1: おはよう"},
                {"role": "assistant", "content": '{"turn": 1, "translation": "译文1"}'},
                {"role": "user", "content": "Page 2: ありがとう"},
            ],
        }
        req2 = urllib.request.Request(
            f"{bridge.base_url}/chat/completions",
            data=json.dumps(req2_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req2, timeout=5) as resp:
            assert resp.status == 200
            assert "text/event-stream" in (resp.headers.get("Content-Type") or "").lower()
            sse_raw = resp.read().decode("utf-8")

        assert "data: [DONE]" in sse_raw
        delta_parts: list[str] = []
        for line in sse_raw.splitlines():
            if line.startswith("data:") and line.strip() != "data: [DONE]":
                chunk = json.loads(line[5:].strip())
                delta = chunk["choices"][0].get("delta") or {}
                if delta.get("content"):
                    delta_parts.append(delta["content"])
        assert json.loads("".join(delta_parts)) == {"turn": 2, "translation": "译文2"}
        assert calls[1]["continue_chat"] is True
        assert calls[1]["prompt"] == "Page 2: ありがとう"

        # 5. History rewind / remedies() reset (message count shrinks -> continue_chat=False)
        req3_body = {
            "model": DEFAULT_BRIDGE_MODEL_ID,
            "stream": False,
            "messages": [
                {"role": "system", "content": "Translate manga to Chinese JSON."},
                {"role": "user", "content": "Retry Page 2: ありがとう"},
            ],
        }
        req3 = urllib.request.Request(
            f"{bridge.base_url}/chat/completions",
            data=json.dumps(req3_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req3, timeout=5) as resp:
            assert resp.status == 200
            data3 = json.loads(resp.read().decode("utf-8"))
            assert json.loads(data3["choices"][0]["message"]["content"]) == {
                "turn": 3,
                "translation": "译文3",
            }
        assert calls[2]["continue_chat"] is False
        assert "[SYSTEM]" in calls[2]["prompt"]
        assert "Retry Page 2" in calls[2]["prompt"]

        assert bridge.stats["requests"] == 3
        assert bridge.stats["errors"] == 0

    assert log_path.is_file()
    log_text = log_path.read_text(encoding="utf-8")
    assert "koharu_bridge_request" in log_text
    assert "koharu_bridge_response" in log_text


def test_koharu_engine_bridge_and_external_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end verification of --engine koharu in both bridge (real HTTP callback) and external modes."""
    import socket
    import threading
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from click.testing import CliRunner

    repo_root = Path(__file__).resolve().parents[4]
    koharu_harness_dir = repo_root / "koharu-harness"
    if koharu_harness_dir.is_dir() and str(koharu_harness_dir) not in sys.path:
        sys.path.insert(0, str(koharu_harness_dir))

    from cli_anything.manga_translator.contracts.models import TranslateReply, TranslatorCapabilities
    from cli_anything.manga_translator.diagnostics import doctor as diag_doctor
    from cli_anything.manga_translator.engines.registry import (
        get_engine_capabilities,
        list_engines,
    )
    from cli_anything.manga_translator.manga_translator_cli import cli
    from cli_anything.manga_translator.pipeline import orchestrator as orch_mod
    from cli_anything.manga_translator.ui import config_ui as ui_config

    assert "koharu" in list_engines()
    assert get_engine_capabilities("koharu").supports_openai_bridge is True

    # Doctor returns warn (not crash/error) when Koharu MCP is unreachable
    warn_check = diag_doctor._check_engine(
        tmp_path,
        {"engine": "koharu", "koharu_mcp_url": "http://127.0.0.1:1/mcp"},
    )
    assert warn_check["status"] == "warn"
    assert warn_check["details"]["engine"] == "koharu"

    # Config UI schema exposes koharu_mode choices and koharu engine
    schema = ui_config.build_config_ui_schema()
    koharu_mode_field = next(p for p in schema["params"] if p["name"] == "agent_cli.koharu_mode")
    assert koharu_mode_field["choices"] == ["bridge", "external"]
    engine_field = next(p for p in schema["params"] if p["name"] == "agent_cli.engine")
    assert "koharu" in engine_field["choices"]

    # Pick an ephemeral port for the bridge so fake Koharu MCP server knows where to POST
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        bridge_port = int(sock.getsockname()[1])

    # In-process fake Koharu MCP server that performs real HTTP POST to the bridge on 'translate' stage
    class _FakeKoharuMcp:
        def __init__(self, target_bridge_port: int) -> None:
            self.target_bridge_port = target_bridge_port
            self.pages: list[dict[str, Any]] = []
            self.tool_calls: list[tuple[str, dict[str, Any]]] = []
            self.bridge_responses: list[dict[str, Any]] = []
            self.edit_ops: list[dict[str, Any]] = []
            self.exports: list[dict[str, Any]] = []
            self._next_run = 100
            self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            outer = self

            class _Handler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                    return

                def _send_rpc(self, payload: dict[str, Any]) -> None:
                    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Mcp-Session-Id", "sess-test-koharu")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

                def _tool_ok(self, req_id: Any, data: Any) -> None:
                    self._send_rpc(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [
                                    {
                                        "type": "text",
                                        "text": json.dumps(data, ensure_ascii=False),
                                    }
                                ]
                            },
                        }
                    )

                def do_POST(self) -> None:  # noqa: N802
                    length = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(length).decode("utf-8"))
                    method = req.get("method")
                    req_id = req.get("id")

                    if method == "notifications/initialized":
                        self.send_response(202)
                        self.end_headers()
                        return
                    if method == "initialize":
                        self._send_rpc(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {
                                    "protocolVersion": "2025-03-26",
                                    "serverInfo": {"name": "koharu", "version": "0.127.2"},
                                    "capabilities": {"tools": {}},
                                },
                            }
                        )
                        return
                    if method == "tools/list":
                        names = ["get_project", "import", "run", "wait", "get_page", "edit", "export"]
                        self._send_rpc(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {"tools": [{"name": n} for n in names]},
                            }
                        )
                        return
                    if method == "tools/call":
                        params = req.get("params") or {}
                        name = str(params.get("name") or "")
                        args = params.get("arguments") or {}
                        outer.tool_calls.append((name, args))

                        if name == "get_project":
                            self._tool_ok(req_id, {"pages": list(outer.pages)})
                            return
                        if name == "import":
                            imported_ids: list[str] = []
                            for p in args.get("paths") or []:
                                pid = f"page_{len(outer.pages) + 1}"
                                outer.pages.append({"id": pid, "path": p})
                                imported_ids.append(pid)
                            self._tool_ok(req_id, {"imported": imported_ids})
                            return
                        if name == "run":
                            outer._next_run += 1
                            run_id = outer._next_run
                            stages = list(args.get("stages") or [])
                            if "translate" in stages:
                                bridge_url = (
                                    f"http://127.0.0.1:{outer.target_bridge_port}/v1/chat/completions"
                                )
                                cb_req = urllib.request.Request(
                                    bridge_url,
                                    data=json.dumps(
                                        {
                                            "model": "manga-translator-bridge",
                                            "stream": False,
                                            "messages": [
                                                {"role": "system", "content": "Koharu system prompt"},
                                                {"role": "user", "content": '{"0": "こんにちは"}'},
                                            ],
                                        }
                                    ).encode("utf-8"),
                                    headers={"Content-Type": "application/json"},
                                    method="POST",
                                )
                                with outer._opener.open(cb_req, timeout=10) as cb_resp:
                                    cb_data = json.loads(cb_resp.read().decode("utf-8"))
                                    outer.bridge_responses.append(cb_data)
                            self._tool_ok(req_id, {"run": run_id})
                            return
                        if name == "wait":
                            self._tool_ok(
                                req_id,
                                {
                                    "events": [
                                        {
                                            "kind": "ended",
                                            "run": args.get("run"),
                                            "outcome": {"kind": "done"},
                                        }
                                    ]
                                },
                            )
                            return
                        if name == "get_page":
                            pid = args.get("page")
                            self._tool_ok(
                                req_id,
                                {
                                    "id": pid,
                                    "layers": [
                                        {
                                            "id": f"layer_{pid}_0",
                                            "kind": "block",
                                            "text": "こんにちは",
                                            "translation": "",
                                            "bounds": [10, 20, 110, 60],
                                        }
                                    ],
                                },
                            )
                            return
                        if name == "edit":
                            outer.edit_ops.extend(args.get("ops") or [])
                            self._tool_ok(req_id, {"ok": True, "applied": len(args.get("ops") or [])})
                            return
                        if name == "export":
                            outer.exports.append(dict(args))
                            self._tool_ok(req_id, {"ok": True, "destination": args.get("destination")})
                            return

            self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            self.port = int(self._server.server_address[1])
            self.url = f"http://127.0.0.1:{self.port}/mcp"
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

        def __enter__(self) -> "_FakeKoharuMcp":
            self._thread.start()
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            self._server.shutdown()
            self._server.server_close()
            self._thread.join(timeout=5.0)
            return False

    img_dir = tmp_path / "ch01"
    img_dir.mkdir(parents=True, exist_ok=True)
    img1 = img_dir / "001.png"
    img1.write_bytes(b"\x89PNG\r\n\x1a\n")
    project = {
        "name": "ch01",
        "pages": [{"index": 0, "image_path": str(img1)}],
        "config_overrides": {},
    }

    class _FakeCdpTranslator:
        name = "cdp"

        def capabilities(self) -> TranslatorCapabilities:
            return TranslatorCapabilities(name="cdp", supports_continue_chat=True)

        def translate_batch(
            self,
            prompt: str,
            *,
            attachments: Optional[list[str]] = None,
            continue_chat: bool = False,
            timeout_sec: int = 240,
            **kwargs: Any,
        ) -> TranslateReply:
            return TranslateReply(
                text='```json\n{"0": "你好"}\n```',
                provider="fake-cdp",
            )

    orig_get_translator = orch_mod.get_translator

    def _patched_get_translator(name: str, **kwargs: Any) -> Any:
        if name == "cdp":
            return _FakeCdpTranslator()
        return orig_get_translator(name, **kwargs)

    monkeypatch.setattr(orch_mod, "get_translator", _patched_get_translator)

    # 1. Bridge mode end-to-end (real HTTP POST from fake Koharu MCP -> KoharuOpenAiBridge -> FakeCdpTranslator)
    bridge_out = tmp_path / "out_bridge"
    with _FakeKoharuMcp(bridge_port) as fake_mcp:
        res_bridge = orch_mod.run_pipeline(
            project,
            engine="koharu",
            via="cdp",
            koharu_mode="bridge",
            koharu_mcp_url=fake_mcp.url,
            koharu_bridge_port=bridge_port,
            inpaint=True,
            output_dir=str(bridge_out),
        )
        assert res_bridge["ok"] is True
        assert res_bridge["engine"] == "koharu"
        assert res_bridge["koharu_mode"] == "bridge"
        assert res_bridge["bridge_url"] == f"http://127.0.0.1:{bridge_port}/v1"
        assert res_bridge["bridge_stats"]["requests"] == 1
        assert res_bridge["bridge_stats"]["errors"] == 0
        assert len(fake_mcp.bridge_responses) == 1
        cb_content = fake_mcp.bridge_responses[0]["choices"][0]["message"]["content"]
        assert json.loads(cb_content) == {"0": "你好"}

        called_names = [name for name, _ in fake_mcp.tool_calls]
        assert "import" in called_names
        assert "run" in called_names
        assert "export" in called_names
        run_args = next(args for name, args in fake_mcp.tool_calls if name == "run")
        assert run_args["stages"] == ["detect", "recognize", "inpaint", "translate"]

    # 2. External mode end-to-end (--via cmd -> extract -> cmd translate -> edit -> inpaint -> export)
    ext_out = tmp_path / "out_external"
    cmd_script = (
        f'"{sys.executable}" -c '
        '"import sys; _ = sys.stdin.read(); print(\'#P0\\n0\\t你好世界\')"'
    )
    with _FakeKoharuMcp(bridge_port) as fake_mcp_ext:
        res_ext = orch_mod.run_pipeline(
            project,
            engine="koharu",
            via="cmd",
            translate_cmd=cmd_script,
            koharu_mode="external",
            koharu_mcp_url=fake_mcp_ext.url,
            inpaint=True,
            output_dir=str(ext_out),
        )
        assert res_ext["ok"] is True
        assert res_ext["engine"] == "koharu"
        assert res_ext["stages"]["extract"]["ok"] is True
        assert res_ext["stages"]["apply"]["applied_regions"] == 1
        assert res_ext["stages"]["inpaint"]["ok"] is True
        assert res_ext["stages"]["render"]["ok"] is True
        assert fake_mcp_ext.edit_ops == [
            {"op": "set_text", "layer": "layer_page_1_0", "text": "你好世界"}
        ]
        assert len(fake_mcp_ext.exports) == 1

    # 3. CLI pipeline run --help exposes Koharu flags
    runner = CliRunner()
    help_res = runner.invoke(cli, ["pipeline", "run", "--help"])
    assert help_res.exit_code == 0, help_res.output
    assert "--koharu-mcp-url" in help_res.output
    assert "--koharu-mode" in help_res.output
    assert "--koharu-bridge-port" in help_res.output
    assert "--koharu-bin" in help_res.output
    assert "--koharu-auto-launch" in help_res.output


def test_koharu_launcher_config_overlay_and_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Koharu launcher helpers, TOML config overlay/restore, and MCP project auto-launch."""
    import subprocess
    import threading
    import tomllib
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    repo_root = Path(__file__).resolve().parents[4]
    koharu_harness_dir = repo_root / "koharu-harness"
    if koharu_harness_dir.is_dir() and str(koharu_harness_dir) not in sys.path:
        sys.path.insert(0, str(koharu_harness_dir))

    from cli_anything.koharu.core.mcp_client import KoharuMcpClient
    from cli_anything.manga_translator.engines.koharu.launcher import (
        KoharuConfigOverlay,
        ensure_koharu_ready,
        find_koharu_binary,
        map_target_lang_to_bcp47,
        patch_koharu_config_toml,
    )

    # 1. patch_koharu_config_toml preserves comments & unrelated sections and validates with tomllib
    sample_toml = (
        "# User Koharu config comment\n"
        "[pipeline.detection]\n"
        'detector = "comic-text-detector"\n'
        "threshold = 0.5\n\n"
        "[pipeline.translation]\n"
        'instructions = "Keep honorifics"\n\n'
        "[pipeline.translator]\n"
        "# Keep translator extras\n"
        'model = "openai/gpt-4o-mini"\n'
        'target = "en"\n'
        'instructions = "Natural manga style"\n'
        "vision = true\n"
        "reasoning = false\n\n"
        "[typesetting]\n"
        'font = "Noto Sans CJK SC"\n'
        "font_size = 24\n"
    )
    patched = patch_koharu_config_toml(
        sample_toml,
        bridge_port=19876,
        model_id="manga-translator-bridge",
        target_lang="CHS",
    )
    assert "# User Koharu config comment" in patched
    assert "# Keep translator extras" in patched
    parsed = tomllib.loads(patched)
    assert parsed["pipeline"]["detection"]["detector"] == "comic-text-detector"
    assert parsed["pipeline"]["translation"]["instructions"] == "Keep honorifics"
    assert parsed["typesetting"]["font"] == "Noto Sans CJK SC"
    assert parsed["pipeline"]["translator"]["model"] == "openai-compatible/manga-translator-bridge"
    assert parsed["pipeline"]["translator"]["target"] == "zh-CN"
    assert parsed["pipeline"]["translator"]["instructions"] == "Natural manga style"
    assert parsed["pipeline"]["translator"]["vision"] is True
    assert parsed["pipeline"]["translator"]["reasoning"] is False
    assert parsed["providers"]["openai-compatible"]["base_url"] == "http://127.0.0.1:19876/v1"

    # 2. KoharuConfigOverlay restores exact bytes on normal exit and on exception, and deletes if absent
    cfg_file = tmp_path / ".koharu" / "config.toml"
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    original_bytes = sample_toml.replace("\n", "\r\n").encode("utf-8")
    cfg_file.write_bytes(original_bytes)

    with KoharuConfigOverlay(
        config_path=cfg_file,
        bridge_port=19876,
        target_lang="CHT",
        enabled=True,
    ) as overlay:
        assert overlay.existed is True
        assert overlay.changed is True
        active_parsed = tomllib.loads(cfg_file.read_text(encoding="utf-8"))
        assert active_parsed["pipeline"]["translator"]["target"] == "zh-TW"
        assert active_parsed["providers"]["openai-compatible"]["base_url"] == "http://127.0.0.1:19876/v1"

    assert overlay.restored is True
    assert cfg_file.read_bytes() == original_bytes

    with pytest.raises(RuntimeError, match="boom"):
        with KoharuConfigOverlay(
            config_path=cfg_file,
            bridge_port=19877,
            target_lang="ENG",
            enabled=True,
        ) as exc_overlay:
            assert tomllib.loads(cfg_file.read_text(encoding="utf-8"))["pipeline"]["translator"]["target"] == "en"
            raise RuntimeError("boom")

    assert exc_overlay.restored is True
    assert cfg_file.read_bytes() == original_bytes

    new_cfg_file = tmp_path / "fresh_home" / ".koharu" / "config.toml"
    assert not new_cfg_file.exists()
    with KoharuConfigOverlay(
        config_path=new_cfg_file,
        bridge_port=19878,
        target_lang="CHS",
        enabled=True,
    ) as fresh_overlay:
        assert fresh_overlay.existed is False
        assert new_cfg_file.is_file()
        fresh_parsed = tomllib.loads(new_cfg_file.read_text(encoding="utf-8"))
        assert fresh_parsed["providers"]["openai-compatible"]["base_url"] == "http://127.0.0.1:19878/v1"
    assert fresh_overlay.restored is True
    assert not new_cfg_file.exists()

    # 3. map_target_lang_to_bcp47 & find_koharu_binary
    assert map_target_lang_to_bcp47("CHS") == "zh-CN"
    assert map_target_lang_to_bcp47("zh_cn") == "zh-CN"
    assert map_target_lang_to_bcp47("CHT") == "zh-TW"
    assert map_target_lang_to_bcp47("zh-tw") == "zh-TW"
    assert map_target_lang_to_bcp47("ENG") == "en"
    assert map_target_lang_to_bcp47("JPN") == "ja"
    assert map_target_lang_to_bcp47("KOR") == "ko"
    assert map_target_lang_to_bcp47("fr-CA") == "fr-CA"
    assert map_target_lang_to_bcp47("") == "zh-CN"

    fake_bin_explicit = tmp_path / "explicit" / "koharu.exe"
    fake_bin_explicit.parent.mkdir(parents=True, exist_ok=True)
    fake_bin_explicit.write_bytes(b"MZ")
    fake_bin_env = tmp_path / "envbin" / "koharu.exe"
    fake_bin_env.parent.mkdir(parents=True, exist_ok=True)
    fake_bin_env.write_bytes(b"MZ")

    monkeypatch.setenv("KOHARU_BIN", str(fake_bin_env))
    assert find_koharu_binary(str(fake_bin_explicit)) == fake_bin_explicit.resolve()
    assert find_koharu_binary() == fake_bin_env.resolve()

    # 4. ensure_koharu_ready transitions from 'no project is open' to ready via mocked Popen
    img1 = tmp_path / "001.png"
    img1.write_bytes(b"\x89PNG\r\n\x1a\n")
    state = {"project_open": False, "pages": []}
    launched_cmds: list[list[str]] = []

    class _TransitionHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_rpc(self, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Mcp-Session-Id", "sess-launcher-test")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            method = req.get("method")
            req_id = req.get("id")
            if method == "notifications/initialized":
                self.send_response(202)
                self.end_headers()
                return
            if method == "initialize":
                self._send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2025-03-26",
                            "serverInfo": {"name": "koharu", "version": "0.127.2"},
                            "capabilities": {"tools": {}},
                        },
                    }
                )
                return
            if method == "tools/list":
                self._send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"tools": [{"name": "get_project"}]},
                    }
                )
                return
            if method == "tools/call":
                params = req.get("params") or {}
                if params.get("name") == "get_project":
                    if not state["project_open"]:
                        self._send_rpc(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {
                                    "isError": True,
                                    "content": [{"type": "text", "text": "no project is open"}],
                                },
                            }
                        )
                        return
                    self._send_rpc(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [
                                    {
                                        "type": "text",
                                        "text": json.dumps({"pages": state["pages"]}, ensure_ascii=False),
                                    }
                                ]
                            },
                        }
                    )
                    return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _TransitionHandler)
    mcp_port = int(server.server_address[1])
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    def _fake_popen(cmd: list[str], **kwargs: Any) -> Any:
        launched_cmds.append(list(cmd))
        state["project_open"] = True
        state["pages"] = [{"id": "page_1", "path": str(img1.resolve())}]

        class _DummyProc:
            pid = 43210

        return _DummyProc()

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    try:
        client = KoharuMcpClient(f"http://127.0.0.1:{mcp_port}/mcp", timeout_sec=5.0)
        res = ensure_koharu_ready(
            client,
            [str(img1)],
            koharu_bin=fake_bin_explicit,
            restart_for_config=False,
            startup_timeout_sec=5.0,
            poll_interval_sec=0.05,
        )
        assert res["launched"] is True
        assert res["restarted"] is False
        assert res["opened_via_cli"] is True
        assert res["page_count"] == 1
        assert len(launched_cmds) == 1
        assert launched_cmds[0] == [str(fake_bin_explicit.resolve()), str(img1.resolve())]
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=5.0)


def _start_fake_koharu_mcp_server(state: dict[str, Any]) -> tuple[Any, Any, int]:
    """Spin up a lightweight local Streamable HTTP fake Koharu MCP server driven by ``state``."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    run_counter = {"n": 0}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Mcp-Session-Id", "sess-phase-c-test")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _tool_ok(self, req_id: Any, data: Any) -> None:
            self._send_json(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
                        "isError": False,
                    },
                }
            )

        def _tool_err(self, req_id: Any, message: str) -> None:
            self._send_json(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": message}],
                        "isError": True,
                    },
                }
            )

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            method = body.get("method")
            req_id = body.get("id")
            if method == "initialize":
                self._send_json(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "koharu-fake", "version": "0.127.2"},
                        },
                    }
                )
                return
            if method == "notifications/initialized":
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if method == "tools/list":
                self._send_json(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "tools": [
                                {"name": n}
                                for n in ("get_project", "get_page", "import", "run", "wait", "export", "edit")
                            ]
                        },
                    }
                )
                return
            if method == "tools/call":
                params = body.get("params") or {}
                name = params.get("name")
                args = params.get("arguments") or {}
                if not state.get("project_open", True):
                    self._tool_err(req_id, "no project is open")
                    return
                if name == "get_project":
                    self._tool_ok(req_id, {"pages": list(state.get("pages") or [])})
                    return
                if name == "get_page":
                    pid = args.get("page")
                    for pg in state.get("pages") or []:
                        if isinstance(pg, dict) and pg.get("id") == pid:
                            self._tool_ok(req_id, pg)
                            return
                    self._tool_ok(req_id, {"id": pid, "layers": []})
                    return
                if name == "import":
                    created = []
                    for p in args.get("paths") or []:
                        pid = f"page_{len(state.setdefault('pages', [])) + 1}"
                        state["pages"].append({"id": pid, "name": Path(p).stem, "path": p})
                        created.append({"kind": "page", "id": pid})
                    self._tool_ok(req_id, {"created": created})
                    return
                if name == "run":
                    run_counter["n"] += 1
                    self._tool_ok(req_id, {"run": run_counter["n"]})
                    return
                if name == "wait":
                    self._tool_ok(
                        req_id,
                        {"events": [{"kind": "ended", "run": args.get("run"), "outcome": {"kind": "done"}}]},
                    )
                    return
                if name == "export":
                    self._tool_ok(req_id, {"ok": True, "destination": args.get("destination")})
                    return
                self._tool_ok(req_id, {"ok": True})
                return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, port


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


def test_cdp_thinking_stall_stops_and_retries_fresh_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 60s Thinking... stall clicks Stop, raises cdp_thinking_stall, and invoke_web_cdp retries fresh chat."""
    import asyncio
    import sys
    import types
    from cli_anything.manga_translator.translators.cdp import protocol as cdp_mod

    monkeypatch.setenv("MANGA_TRANSLATOR_CDP_THINKING_TIMEOUT", "60")
    stop_clicked_flag = {"count": 0}

    class _FakeStallWs:
        def __init__(self) -> None:
            self._queue: list[str] = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: Any):
            return False

        async def send(self, raw: str) -> None:
            req = json.loads(raw)
            msg_id = req["id"]
            method = req["method"]
            params = req.get("params") or {}
            value: Any = {}
            if method == "Runtime.evaluate":
                expr = str(params.get("expression") or "")
                if expr == "window.location.href":
                    value = "https://gemini.google.com/app/stall"
                elif "offsetParent !== null) return s;" in expr:
                    value = "div.ql-editor"
                elif "lastText" in expr:
                    value = {"count": 0, "lastText": "", "sel": ""}
                elif "range.selectNodeContents" in expr:
                    value = True
                elif "btn.click()" in expr and "stopSels" in expr:
                    stop_clicked_flag["count"] += 1
                    value = True
                elif "btn.click()" in expr:
                    value = True
                elif "stopSels" in expr:
                    value = {"generating": True, "count": 1, "text": "Thinking…", "url": "https://gemini.google.com/app/stall"}
                else:
                    value = None
                self._queue.append(json.dumps({"id": msg_id, "result": {"result": {"value": value}}}))
            else:
                self._queue.append(json.dumps({"id": msg_id, "result": {}}))

        async def recv(self) -> str:
            return self._queue.pop(0)

    fake_ws_exc = types.SimpleNamespace(WebSocketException=Exception)
    fake_ws_mod = types.SimpleNamespace(exceptions=fake_ws_exc, connect=lambda *a, **kw: _FakeStallWs())
    monkeypatch.setitem(sys.modules, "websockets", fake_ws_mod)
    monkeypatch.setitem(sys.modules, "websockets.exceptions", fake_ws_exc)

    fake_now = [0.0]

    async def _fast_sleep(sec: float) -> None:
        fake_now[0] += float(sec)

    with (
        monkeypatch.context() as mp,
    ):
        mp.setattr(cdp_mod.time, "monotonic", lambda: fake_now[0])
        mp.setattr(cdp_mod.asyncio, "sleep", _fast_sleep)
        with pytest.raises(cdp_mod.WebCdpError) as exc_info:
            asyncio.run(
                cdp_mod._run_cdp_interaction(
                    "ws://127.0.0.1:9333/devtools/page/1",
                    "translate",
                    site_key="gemini",
                    profile=cdp_mod.load_cdp_site_profile("gemini"),
                    timeout_sec=180,
                    continue_chat=True,
                    delete_old_chat_url=None,
                    attach_files=None,
                )
            )
    assert exc_info.value.exit_code == 5
    assert exc_info.value.error == "cdp_thinking_stall"
    assert exc_info.value.details["stop_clicked"] is True
    assert exc_info.value.details["retry_fresh_chat"] is True
    assert stop_clicked_flag["count"] == 1
    assert 60.0 <= fake_now[0] < 70.0

    # Verify invoke_web_cdp auto-retries once with continue_chat=False on cdp_thinking_stall
    calls: list[bool] = []

    async def _fake_run(*args: Any, continue_chat: bool = False, **kwargs: Any) -> dict[str, Any]:
        calls.append(continue_chat)
        if len(calls) == 1:
            raise cdp_mod.WebCdpError("stalled", exit_code=5, error="cdp_thinking_stall")
        return {"summary": "OK", "chat_url": "https://gemini.google.com/app/fresh", "cdp_site": "gemini"}

    monkeypatch.setattr(cdp_mod, "_select_or_open_tab", lambda *a, **kw: ("gemini", {"id": "t1", "webSocketDebuggerUrl": "ws://127.0.0.1:9333/devtools/page/1"}, False))
    monkeypatch.setattr(cdp_mod, "_run_cdp_interaction", _fake_run)
    monkeypatch.setattr(cdp_mod, "_LAST_CDP_FINISH_TS", 0.0)
    res = cdp_mod.invoke_web_cdp("translate", cdp_port=9333, cdp_site="gemini", continue_chat=True, timeout_sec=180, cooldown_range=(0, 0))
    assert calls == [True, False]
    assert res["summary"] == "OK"
    assert res["retried_after_thinking_stall"] is True


def test_koharu_via_agent_bridge_full_lifecycle(tmp_path: Path, monkeypatch: Any) -> None:
    """Phase D: full --engine koharu --via agent lifecycle (TSV/JSON, missing-key rejection, export, config restore, abort)."""
    import threading
    import time
    import tomllib
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from cli_anything.manga_translator.engines.koharu.agent_daemon import (
        agent_reply_to_koharu_json,
        koharu_json_to_compact_tsv,
        parse_koharu_source_json,
    )
    from cli_anything.manga_translator.pipeline import agent_router
    from cli_anything.manga_translator.pipeline import orchestrator as orch_mod

    # 1. Unit tests for bidirectional conversion helpers
    sample_msgs = [
        {"role": "system", "content": "Translate manga to zh-CN."},
        {"role": "user", "content": json.dumps({"01": "おはよう\n世界", "02": "ありがとう"}, ensure_ascii=False)},
    ]
    src_obj, key_order, sys_prompt = parse_koharu_source_json(sample_msgs)
    assert src_obj == {"01": "おはよう\n世界", "02": "ありがとう"}
    assert key_order == ["01", "02"]
    assert "zh-CN" in sys_prompt

    tsv_text = koharu_json_to_compact_tsv(0, src_obj, key_order)
    assert tsv_text.startswith("#P0\n")
    assert "0\tおはよう[BR]世界" in tsv_text
    assert "1\tありがとう" in tsv_text

    # TSV parsing + [BR] restoration
    parsed_tsv, miss_tsv = agent_reply_to_koharu_json("#P0\n0\t早安[BR]世界\n1\t谢谢\n", src_obj, key_order)
    assert miss_tsv == []
    assert parsed_tsv == {"01": "早安\n世界", "02": "谢谢"}

    # JSON parsing with code fences
    parsed_json, miss_json = agent_reply_to_koharu_json(
        '```json\n{"01": "早上好", "02": "多谢"}\n```',
        src_obj,
        key_order,
    )
    assert miss_json == []
    assert parsed_json == {"01": "早上好", "02": "多谢"}

    # Missing key rejected when skip_missing=False, filled when skip_missing=True
    rejected_obj, miss_keys = agent_reply_to_koharu_json("#P0\n0\t早安\n", src_obj, key_order, skip_missing=False)
    assert rejected_obj is None
    assert miss_keys == ["02"]

    filled_obj, miss_keys_filled = agent_reply_to_koharu_json("#P0\n0\t早安\n", src_obj, key_order, skip_missing=True)
    assert miss_keys_filled == ["02"]
    assert filled_obj == {"01": "早安", "02": "ありがとう"}

    # 2. Fake Koharu MCP server that actually calls POST /v1/chat/completions for 2 pages
    ch_dir = tmp_path / "ch_koharu_agent"
    ch_dir.mkdir(parents=True, exist_ok=True)
    img1 = ch_dir / "001.png"
    img2 = ch_dir / "002.png"
    img1.write_bytes(b"png1")
    img2.write_bytes(b"png2")
    out_dir = tmp_path / "koharu_agent_out"

    cfg_path = tmp_path / "koharu_config.toml"
    orig_cfg_bytes = b'[pipeline.translator]\nmodel = "deepseek/deepseek-chat"\ntarget = "en"\n'
    cfg_path.write_bytes(orig_cfg_bytes)
    monkeypatch.setenv("KOHARU_CONFIG_PATH", str(cfg_path))

    page_payloads = [
        ("pg_1", {"01": "おはよう\n世界", "02": "ありがとう"}),
        ("pg_2", {"01": "さようなら", "02": "またね"}),
    ]
    mcp_state: dict[str, Any] = {
        "pages": [
            {"id": "pg_1", "name": "001", "path": str(img1.resolve())},
            {"id": "pg_2", "name": "002", "path": str(img2.resolve())},
        ],
        "received_translations": {},
        "stopped": False,
        "exported": [],
        "run_counter": 0,
    }

    def _call_bridge_completion(base_url: str, source_dict: dict[str, str]) -> dict[str, str]:
        req_body = json.dumps(
            {
                "model": "manga-translator-bridge",
                "messages": [
                    {"role": "system", "content": "Translate manga to zh-CN."},
                    {"role": "user", "content": json.dumps(source_dict, ensure_ascii=False)},
                ],
                "stream": False,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=30.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        return json.loads(content)

    class _AgentTestMcpHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Mcp-Session-Id", "sess-phase-d")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _tool_ok(self, req_id: Any, data: Any) -> None:
            self._send_json(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
                        "isError": False,
                    },
                }
            )

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            method = body.get("method")
            req_id = body.get("id")
            if method == "initialize":
                self._send_json(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "koharu-fake-agent", "version": "0.127.2"},
                        },
                    }
                )
                return
            if method == "notifications/initialized":
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if method == "tools/list":
                self._send_json(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "tools": [
                                {"name": n}
                                for n in ("get_project", "get_page", "import", "run", "wait", "stop", "export")
                            ]
                        },
                    }
                )
                return
            if method == "tools/call":
                params = body.get("params") or {}
                name = params.get("name")
                args = params.get("arguments") or {}
                if name == "get_project":
                    self._tool_ok(req_id, {"pages": list(mcp_state["pages"])})
                    return
                if name == "get_page":
                    pid = args.get("page")
                    for pg in mcp_state["pages"]:
                        if pg["id"] == pid:
                            self._tool_ok(req_id, pg)
                            return
                    self._tool_ok(req_id, {"id": pid, "layers": []})
                    return
                if name == "run":
                    mcp_state["run_counter"] += 1
                    self._tool_ok(req_id, {"run": mcp_state["run_counter"]})
                    return
                if name == "stop":
                    mcp_state["stopped"] = True
                    self._tool_ok(req_id, {"ok": True})
                    return
                if name == "wait":
                    parsed_cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
                    base_url = parsed_cfg["providers"]["openai-compatible"]["base_url"]
                    for pid, src_dict in page_payloads:
                        if mcp_state["stopped"]:
                            break
                        try:
                            translated = _call_bridge_completion(base_url, src_dict)
                            mcp_state["received_translations"][pid] = translated
                        except Exception:
                            break
                    self._tool_ok(
                        req_id,
                        {"events": [{"kind": "ended", "run": args.get("run"), "outcome": {"kind": "done"}}]},
                    )
                    return
                if name == "export":
                    dest = Path(args["destination"])
                    dest.mkdir(parents=True, exist_ok=True)
                    created_files: list[str] = []
                    for pid in args.get("pages") or []:
                        f = dest / f"{pid}.png"
                        f.write_bytes(b"rendered")
                        created_files.append(str(f))
                    mcp_state["exported"] = created_files
                    self._tool_ok(req_id, {"ok": True, "destination": str(dest), "files": created_files})
                    return
                self._tool_ok(req_id, {"ok": True})

    server = ThreadingHTTPServer(("127.0.0.1", 0), _AgentTestMcpHandler)
    mcp_port = int(server.server_address[1])
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        proj = {
            "pages": [{"image_path": str(img1)}, {"image_path": str(img2)}],
            "config_overrides": {},
        }
        work_dir = ch_dir / "manga_translator_work"

        # 3. Full lifecycle: start -> status -> next -> missing-key reject -> TSV page 1 -> JSON page 2 -> completed
        start_res = orch_mod.run_pipeline(
            proj,
            engine="koharu",
            via="agent",
            output_dir=str(out_dir),
            inpaint=True,
            no_render=False,
            koharu_mcp_url=f"http://127.0.0.1:{mcp_port}/mcp",
            koharu_bridge_port=0,
            koharu_auto_launch=False,
            daemon_idle_timeout=60,
        )
        assert start_res["ok"] is True
        assert start_res["engine"] == "koharu"
        assert start_res["status"] == "awaiting_agent_translation"
        assert start_res["batch_index"] == 1
        assert start_res["total_batches"] == 2
        assert start_res["expected_keys"] == ["01", "02"]
        assert "[BR]" in start_res["source_tsv"]
        assert Path(start_res["source_tsv_file"]).is_file()
        assert Path(start_res["source_json_file"]).is_file()
        assert (work_dir / "koharu_agent_session.json").is_file()
        assert (work_dir / "koharu_agent_batches").is_dir()

        status_res = agent_router.get_agent_status(proj)
        assert status_res["ok"] is True
        assert status_res["engine"] == "koharu"
        assert status_res["active_session"] is True
        assert status_res["daemon_running"] is True

        next_res = agent_router.get_current_agent_batch(proj)
        assert next_res["task_id"] == start_res["task_id"]

        # Reject missing key submission
        bad_res = agent_router.submit_agent_batch(proj, "#P0\n0\t早安[BR]世界\n", skip_missing=False)
        assert bad_res["ok"] is False
        assert bad_res["status"] == "missing_keys"
        assert bad_res["missing_keys"] == ["02"]

        # Submit Page 1 via Compact TSV -> advances to Page 2
        p2_res = agent_router.submit_agent_batch(proj, "#P0\n0\t早安[BR]世界\n1\t谢谢\n")
        assert p2_res["ok"] is True
        assert p2_res["status"] == "awaiting_agent_translation"
        assert p2_res["batch_index"] == 2
        assert p2_res["total_batches"] == 2
        assert p2_res["task_id"] != start_res["task_id"]

        # Submit Page 2 via fenced JSON -> completes & exports
        done_res = agent_router.submit_agent_batch(proj, '```json\n{"01": "再见", "02": "回头见"}\n```')
        assert done_res["ok"] is True
        assert done_res["status"] == "completed"
        assert len(done_res["exported_files"]) == 2
        assert not (work_dir / "koharu_agent_session.json").exists()

        assert mcp_state["received_translations"]["pg_1"] == {"01": "早安\n世界", "02": "谢谢"}
        assert mcp_state["received_translations"]["pg_2"] == {"01": "再见", "02": "回头见"}

        # Wait briefly for daemon to exit and restore config.toml byte-for-byte
        restore_deadline = time.monotonic() + 5.0
        while time.monotonic() < restore_deadline and cfg_path.read_bytes() != orig_cfg_bytes:
            time.sleep(0.1)
        assert cfg_path.read_bytes() == orig_cfg_bytes

        # 4. Abort lifecycle: start session -> abort -> session cleaned + stop called + config restored
        mcp_state["stopped"] = False
        mcp_state["received_translations"] = {}
        abort_start = orch_mod.run_pipeline(
            proj,
            engine="koharu",
            via="agent",
            output_dir=str(out_dir),
            inpaint=True,
            no_render=False,
            koharu_mcp_url=f"http://127.0.0.1:{mcp_port}/mcp",
            koharu_bridge_port=0,
            koharu_auto_launch=False,
            daemon_idle_timeout=60,
        )
        assert abort_start["status"] == "awaiting_agent_translation"
        assert (work_dir / "koharu_agent_session.json").is_file()

        abort_res = agent_router.abort_agent_session(proj)
        assert abort_res["ok"] is True
        assert abort_res["status"] == "aborted"
        assert not (work_dir / "koharu_agent_session.json").exists()

        restore_deadline = time.monotonic() + 5.0
        while time.monotonic() < restore_deadline and cfg_path.read_bytes() != orig_cfg_bytes:
            time.sleep(0.1)
        assert cfg_path.read_bytes() == orig_cfg_bytes
        assert mcp_state["stopped"] is True
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=5.0)


def test_koharu_agent_restart_conflict_and_port_fallback(tmp_path: Path, monkeypatch: Any) -> None:
    """Phase D2: occupied port + stale active session auto-aborts old daemon and falls back to an available port."""
    import socket
    import subprocess
    import sys
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from cli_anything.manga_translator.engines.koharu import agent_daemon as ad_mod
    from cli_anything.manga_translator.engines.koharu import engine as ke_mod

    ch_dir = tmp_path / "ch_restart"
    ch_dir.mkdir(parents=True, exist_ok=True)
    img1 = ch_dir / "001.png"
    img1.write_bytes(b"png1")
    proj = {"pages": [{"image_path": str(img1)}], "config_overrides": {}}
    work_dir = ch_dir / "manga_translator_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Occupy a loopback port so preferred port is busy
    busy_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    busy_sock.bind(("127.0.0.1", 0))
    busy_sock.listen(1)
    busy_port = int(busy_sock.getsockname()[1])

    # Fake old bridge HTTP server recording /agent/abort
    old_abort_hits = {"count": 0}

    class _OldAbortHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/agent/abort":
                old_abort_hits["count"] += 1
            raw = b'{"ok": true, "status": "aborted"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    old_srv = ThreadingHTTPServer(("127.0.0.1", 0), _OldAbortHandler)
    old_port = int(old_srv.server_address[1])
    old_thread = threading.Thread(target=old_srv.serve_forever, daemon=True)
    old_thread.start()

    # Spawn a real sleeper subprocess as the stale daemon PID (does not exit on HTTP abort -> must be terminated)
    old_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert ad_mod.is_pid_alive(old_proc.pid) is True
        fallback_port = ad_mod.pick_available_loopback_port(busy_port)
        assert fallback_port != busy_port
        assert fallback_port > 0

        (work_dir / "koharu_agent_session.json").write_text(
            json.dumps(
                {
                    "engine": "koharu",
                    "via": "agent",
                    "pid": old_proc.pid,
                    "bridge_url": f"http://127.0.0.1:{old_port}",
                    "token": "old-tok",
                }
            ),
            encoding="utf-8",
        )

        spawned_cfg: dict[str, Any] = {}

        def _fake_spawn(cfg: dict[str, Any], wd: Path) -> int:
            spawned_cfg.update(cfg)
            picked = int(cfg["bridge_port"])
            Path(cfg["ready_file"]).write_text(
                json.dumps({"ok": True, "pid": 999999, "port": picked, "bridge_url": f"http://127.0.0.1:{picked}"}),
                encoding="utf-8",
            )
            return 999999

        def _fake_http(bridge_url: str, path: str, token: str, method: str = "GET", payload: Any = None, timeout: float = 15.0) -> dict[str, Any]:
            if bridge_url == f"http://127.0.0.1:{old_port}":
                return ad_mod.http_agent_request(bridge_url, path, token, method=method, payload=payload, timeout=timeout)
            return {
                "status": "awaiting_agent_translation",
                "total_batches": 1,
                "batch_index": 1,
                "pending": {
                    "task_id": "t-new-1",
                    "batch_index": 1,
                    "total_batches": 1,
                    "source_tsv_file": str(work_dir / "koharu_agent_batches" / "p1.tsv"),
                    "source_json_file": str(work_dir / "koharu_agent_batches" / "p1.json"),
                    "source_tsv": "#P0\n0\thi\n",
                    "source_json": {"01": "hi"},
                    "expected_keys": ["01"],
                },
            }

        monkeypatch.setattr(ke_mod, "spawn_koharu_agent_daemon", _fake_spawn)
        monkeypatch.setattr(ke_mod, "http_agent_request", _fake_http)
        monkeypatch.setattr(ke_mod, "wait_pid_exit", lambda pid, timeout=5.0: ad_mod.wait_pid_exit(pid, timeout=0.2))

        t0 = time.monotonic()
        eng = ke_mod.KoharuEngine(bridge_port=busy_port, auto_launch=False)
        res = eng.start_agent_bridge_session(
            proj,
            image_paths=[str(img1)],
            bridge_port=busy_port,
            timeout_sec=1200,
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 5.0
        assert old_abort_hits["count"] == 1
        assert ad_mod.wait_pid_exit(old_proc.pid, timeout=2.0) is True
        assert spawned_cfg["bridge_port"] != busy_port
        assert res["status"] == "awaiting_agent_translation"
        saved = json.loads((work_dir / "koharu_agent_session.json").read_text(encoding="utf-8"))
        assert saved["timeout_sec"] == 1200
        assert saved["bridge_port"] == spawned_cfg["bridge_port"]
    finally:
        ad_mod.terminate_pid(old_proc.pid)
        try:
            old_proc.wait(timeout=2.0)
        except Exception:
            pass
        busy_sock.close()
        old_srv.shutdown()
        old_srv.server_close()
        old_thread.join(timeout=2.0)


def test_koharu_agent_daemon_early_crash_fails_fast_and_cleans_config(tmp_path: Path, monkeypatch: Any) -> None:
    """Phase D2: daemon crashing on startup fails in <2s with log tail and cleans koharu_agent_daemon_config.json."""
    import subprocess
    import sys
    import time

    from cli_anything.manga_translator.engines.koharu import engine as ke_mod

    ch_dir = tmp_path / "ch_crash"
    ch_dir.mkdir(parents=True, exist_ok=True)
    img1 = ch_dir / "001.png"
    img1.write_bytes(b"png1")
    proj = {"pages": [{"image_path": str(img1)}], "config_overrides": {}}
    work_dir = ch_dir / "manga_translator_work"

    def _crashing_spawn(cfg: dict[str, Any], wd: Path) -> int:
        wd.mkdir(parents=True, exist_ok=True)
        (wd / "koharu_agent_daemon_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (wd / "koharu_agent_daemon.log").write_text(
            "Traceback...\nSimulatedFatalCrash: cannot bind bridge port\n",
            encoding="utf-8",
        )
        proc = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(1)"])
        proc.wait(timeout=5.0)
        return int(proc.pid)

    monkeypatch.setattr(ke_mod, "spawn_koharu_agent_daemon", _crashing_spawn)

    t0 = time.monotonic()
    eng = ke_mod.KoharuEngine(bridge_port=0, auto_launch=False)
    with pytest.raises(RuntimeError) as exc_info:
        eng.start_agent_bridge_session(proj, image_paths=[str(img1)], bridge_port=0, timeout_sec=30)
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0
    assert "SimulatedFatalCrash: cannot bind bridge port" in str(exc_info.value)
    assert not (work_dir / "koharu_agent_daemon_config.json").exists()


def test_agent_router_koharu_and_mtu_session_isolation(tmp_path: Path) -> None:
    """Phase D2: koharu_agent_session.json and MTU agent_session.json stay isolated and route cleanly."""
    import os

    from cli_anything.manga_translator.engines.koharu.engine import KoharuEngine
    from cli_anything.manga_translator.pipeline import agent_router

    ch_dir = tmp_path / "ch_iso"
    ch_dir.mkdir(parents=True, exist_ok=True)
    img1 = ch_dir / "001.png"
    img1.write_bytes(b"png1")
    proj = {"pages": [{"image_path": str(img1)}], "config_overrides": {}}
    work_dir = ch_dir / "manga_translator_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. MTU session only -> routes to mtu
    mtu_session = work_dir / "agent_session.json"
    mtu_batches = work_dir / "agent_batches"
    mtu_batches.mkdir(parents=True, exist_ok=True)
    (mtu_batches / "batch_1.txt").write_text("mtu", encoding="utf-8")
    mtu_session.write_text(json.dumps({"engine": "mtu", "batch": 1}), encoding="utf-8")
    assert agent_router._resolve_session_engine(proj) == "mtu"

    # 2. Live Koharu session coexists -> routes to koharu without touching MTU session
    koharu_session = work_dir / "koharu_agent_session.json"
    koharu_batches = work_dir / "koharu_agent_batches"
    koharu_batches.mkdir(parents=True, exist_ok=True)
    (koharu_batches / "page_1.tsv").write_text("#P0\n0\thi\n", encoding="utf-8")
    koharu_session.write_text(json.dumps({"engine": "koharu", "pid": os.getpid()}), encoding="utf-8")
    assert agent_router._resolve_session_engine(proj) == "koharu"

    # 2b. Stale Koharu session (dead PID) does NOT shadow an active MTU session
    koharu_session.write_text(json.dumps({"engine": "koharu", "pid": 99999999}), encoding="utf-8")
    assert agent_router._resolve_session_engine(proj) == "mtu"

    # 3. Koharu cleanup removes only koharu files and preserves MTU session + batches
    KoharuEngine._cleanup_agent_session_files(proj, keep_batches=False)
    assert not koharu_session.exists()
    assert not koharu_batches.exists()
    assert mtu_session.is_file()
    assert (mtu_batches / "batch_1.txt").is_file()
    assert agent_router._resolve_session_engine(proj) == "mtu"

    # 4. Legacy agent_session.json with engine=koharu still supported for read & cleanup
    mtu_session.write_text(json.dumps({"engine": "koharu", "bridge_url": "http://127.0.0.1:19999", "token": "t"}), encoding="utf-8")
    assert agent_router._resolve_session_engine(proj) == "koharu"
    loaded_path, loaded_data = KoharuEngine._load_agent_session(proj)
    assert loaded_path == mtu_session
    assert loaded_data["engine"] == "koharu"
    KoharuEngine._cleanup_agent_session_files(proj, keep_batches=False)
    assert not mtu_session.exists()


def test_cdp_thinking_stall_without_stop_button_and_meta_passthrough(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Phase D2: Thinking stall triggers even when saw_generating=False; model_switch cleans menu on error; meta passthrough & skip_missing warning."""
    import asyncio
    import sys
    import threading
    import types

    from cli_anything.manga_translator.engines.koharu.agent_daemon import KoharuAgentBridgeController
    from cli_anything.manga_translator.translators import prompt_kit as pk_mod
    from cli_anything.manga_translator.translators.cdp import protocol as cdp_mod

    monkeypatch.setenv("MANGA_TRANSLATOR_CDP_THINKING_TIMEOUT", "60")
    monkeypatch.setenv("MANGA_TRANSLATOR_CDP_MODEL", "none")
    monkeypatch.setenv("MANGA_TRANSLATOR_CDP_THINKING_LEVEL", "none")

    class _FakeNoStopStallWs:
        def __init__(self) -> None:
            self._queue: list[str] = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: Any):
            return False

        async def send(self, raw: str) -> None:
            req = json.loads(raw)
            msg_id = req["id"]
            method = req["method"]
            params = req.get("params") or {}
            value: Any = {}
            if method == "Runtime.evaluate":
                expr = str(params.get("expression") or "")
                if expr == "window.location.href":
                    value = "https://gemini.google.com/app/stall-no-stop"
                elif "offsetParent !== null) return s;" in expr:
                    value = "div.ql-editor"
                elif "lastText" in expr:
                    value = {"count": 0, "lastText": "", "sel": ""}
                elif "range.selectNodeContents" in expr:
                    value = True
                elif "btn.click()" in expr and "stopSels" in expr:
                    value = False
                elif "btn.click()" in expr:
                    value = True
                elif "stopSels" in expr:
                    value = {
                        "generating": False,
                        "count": 1,
                        "text": "Thinking…",
                        "url": "https://gemini.google.com/app/stall-no-stop",
                    }
                else:
                    value = None
                self._queue.append(json.dumps({"id": msg_id, "result": {"result": {"value": value}}}))
            else:
                self._queue.append(json.dumps({"id": msg_id, "result": {}}))

        async def recv(self) -> str:
            return self._queue.pop(0)

    fake_ws_exc = types.SimpleNamespace(WebSocketException=Exception)
    fake_ws_mod = types.SimpleNamespace(exceptions=fake_ws_exc, connect=lambda *a, **kw: _FakeNoStopStallWs())
    monkeypatch.setitem(sys.modules, "websockets", fake_ws_mod)
    monkeypatch.setitem(sys.modules, "websockets.exceptions", fake_ws_exc)

    fake_now = [0.0]

    async def _fast_sleep(sec: float) -> None:
        fake_now[0] += float(sec)

    with monkeypatch.context() as mp:
        mp.setattr(cdp_mod.time, "monotonic", lambda: fake_now[0])
        mp.setattr(cdp_mod.asyncio, "sleep", _fast_sleep)
        with pytest.raises(cdp_mod.WebCdpError) as exc_info:
            asyncio.run(
                cdp_mod._run_cdp_interaction(
                    "ws://127.0.0.1:9333/devtools/page/1",
                    "translate",
                    site_key="gemini",
                    profile=cdp_mod.load_cdp_site_profile("gemini"),
                    timeout_sec=180,
                    continue_chat=True,
                    delete_old_chat_url=None,
                    attach_files=None,
                )
            )
    assert exc_info.value.exit_code == 5
    assert exc_info.value.error == "cdp_thinking_stall"
    assert exc_info.value.details["saw_generating"] is False
    assert exc_info.value.details["retry_fresh_chat"] is True

    # Verify _ensure_gemini_model_and_thinking sends Escape on exception and records error
    escape_events: list[dict[str, Any]] = []

    class _BoomCdp:
        async def eval_js(self, expr: str) -> Any:
            if "btn.click()" in expr:
                return True
            if "menuitemradio" in expr:
                raise RuntimeError("menu dom exploded")
            return {"text": "Flash", "aria": "Model selector"}

        async def send(self, method: str, params: dict[str, Any]) -> None:
            if method == "Input.dispatchKeyEvent" and params.get("key") == "Escape":
                escape_events.append(params)

    switch_res = asyncio.run(
        cdp_mod._ensure_gemini_model_and_thinking(
            _BoomCdp(),  # type: ignore[arg-type]
            target_model="helium",
            target_thinking="low",
            check_thinking=True,
        )
    )
    assert "menu dom exploded" in str(switch_res.get("error") or "")
    assert len(escape_events) >= 2

    # Verify _extract_reply_meta passes through retried_after_thinking_stall and model_switch
    meta = pk_mod._extract_reply_meta(
        {
            "provider": "cdp",
            "retried_after_thinking_stall": True,
            "model_switch": switch_res,
        }
    )
    assert meta["retried_after_thinking_stall"] is True
    assert meta["model_switch"] == switch_res

    # Verify KoharuAgentBridgeController.submit logs stderr warning on skip_missing=True with missing keys
    ctrl = KoharuAgentBridgeController(token="tok", batches_dir=tmp_path / "b", total_pages=1)
    ctrl.pending_event = threading.Event()
    ctrl.pending_task = {
        "task_id": "t-warn",
        "batch_index": 1,
        "total_batches": 1,
        "source_json": {"01": "hello", "02": "world"},
        "expected_keys": ["01", "02"],
    }
    sub_res = ctrl.submit("t-warn", "#P0\n0\t你好\n", skip_missing=True)
    assert sub_res["ok"] is True
    assert sub_res["filled_missing_keys"] == ["02"]
    assert "02" in str(sub_res.get("warning") or "")
    captured = capsys.readouterr()
    assert "skip_missing=True" in captured.err
    assert "02" in captured.err


def test_work_and_export_collisions(tmp_path: Path) -> None:
    from cli_anything.manga_translator.pipeline.batch_executor import validate_render_paths

    first = _write_dummy_image(tmp_path / "a" / "1.jpg")
    second = _write_dummy_image(tmp_path / "a" / "1.png")
    with pytest.raises(ValueError, match="Shared translation JSON"):
        create_project([str(first), str(second)], profile="default")
    third = _write_dummy_image(tmp_path / "b" / "1.png")
    with pytest.raises(ValueError, match="Conflicting render output"):
        validate_render_paths([str(first), str(third)], str(tmp_path / "out"), "png")
    validate_render_paths([str(first), str(third)], None, "png")


def test_refresh_invalid_artifacts(tmp_path: Path) -> None:
    from cli_anything.manga_translator.pipeline.batch_executor import page_has_json_and_regions

    image = _write_dummy_image(tmp_path / "1.png")
    project = create_project([str(image)], profile="default")
    page = project["pages"][0]
    page["inpainted_path"] = str(tmp_path / "deleted.png")
    page["output_path"] = str(tmp_path / "deleted.png")
    path = _write_page_json(image, [])
    refresh_project_pages(project)
    assert page["inpainted_path"] is None and page["output_path"] is None
    assert page_has_json_and_regions(page) == (True, [])
    for invalid in ("{", "{}", '{"page":{"regions":"bad"}}'):
        path.write_text(invalid, encoding="utf-8")
        refresh_project_pages(project)
        assert page["status"] == "corrupted"
        assert page_has_json_and_regions(page) == (False, [])


def test_clipped_page_range() -> None:
    assert parse_pages_spec("10000000-1", 3) == [1, 2]


def test_cmd_invalid_utf8() -> None:
    from cli_anything.manga_translator.translators.cmd import CmdTranslator, CmdTranslateError

    command = [sys.executable, "-c", "import sys; sys.stdout.buffer.write(bytes([255]))"]
    with pytest.raises(CmdTranslateError, match="UTF-8"):
        CmdTranslator(command=command, shell=False).translate_batch("test")


@pytest.mark.parametrize("old_file", [True, False])
def test_render_requires_success_and_file(tmp_path: Path, old_file: bool) -> None:
    image = _write_dummy_image(tmp_path / "1.png")
    _write_page_json(image, [])
    project = create_project([str(image)], profile="default")
    output = tmp_path / "Chinese" / "1.png"
    if old_file:
        _write_dummy_image(output)

    class Worker(_FakeWorker):
        def run_stage(self, stage, image_paths, **kwargs):
            assert stage == "render"
            return {"ok": not old_file, "items": [{"output_path": str(output)}]}

    with (
        patch.object(export_mod, "check_gemlatch_health", return_value={"ok": True}),
        patch.object(export_mod, "find_gemlatch_binary", return_value="/bin/gemlatch"),
    ):
        result = export_mod.run_concurrent_pipeline(
            project, overwrite=True, inpaint=False,
            worker_factory=lambda: Worker([], threading.Event(), threading.Event(), project["pages"]),
        )
    assert not result["ok"] and not result["stages"]["render"]["ok"]
    assert result["rendered_pages"] == 0
    assert result["failed_pages"][0]["stage"] == "render"


def test_extract_requires_valid_json(tmp_path: Path) -> None:
    image = _write_dummy_image(tmp_path / "1.png")
    project = create_project([str(image)], profile="default")

    class Worker(_FakeWorker):
        def run_stage(self, stage, image_paths, **kwargs):
            assert stage == "extract"
            return {"ok": True, "items": []}

    with (
        patch.object(export_mod, "check_gemlatch_health", return_value={"ok": True}),
        patch.object(export_mod, "find_gemlatch_binary", return_value="/bin/gemlatch"),
    ):
        result = export_mod.run_concurrent_pipeline(
            project, worker_factory=lambda: Worker([], threading.Event(), threading.Event(), project["pages"]),
        )
    assert not result["ok"] and not result["stages"]["extract"]["ok"]
    assert result["extracted_pages"] == 0
    assert result["failed_pages"][0]["reason"] == "missing_or_invalid_json"
