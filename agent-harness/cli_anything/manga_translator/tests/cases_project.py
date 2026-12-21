from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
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
    apply_style_to_region,
)
from cli_anything.manga_translator.tests.helpers import (
    _make_two_page_workspace,
    _write_dummy_image,
    _write_page_json,
)
from cli_anything.manga_translator.utils.manga_backend import _RUNNER_SCRIPT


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


def test_backend_runner_checks_translation_error_before_error() -> None:
    compile(_RUNNER_SCRIPT, "<backend_runner>", "exec")
    expr = 'getattr(ctx, "translation_error", None) or getattr(ctx, "error", None)'
    assert expr in _RUNNER_SCRIPT

    assert eval(expr, {"ctx": types.SimpleNamespace(translation_error="tr_err", error=None)}) == "tr_err"
    assert eval(expr, {"ctx": types.SimpleNamespace(translation_error=None, error="gen_err")}) == "gen_err"
    assert eval(expr, {"ctx": types.SimpleNamespace(translation_error=None, error=None)}) is None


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


def test_parse_pages_spec_rejects_negative_and_malformed_ranges() -> None:
    from cli_anything.manga_translator.core.project import parse_pages_spec

    with pytest.raises(ValueError):
        parse_pages_spec("-1", 5)
    with pytest.raises(ValueError):
        parse_pages_spec("0--2", 5)
    with pytest.raises(ValueError):
        parse_pages_spec("abc", 5)
    assert parse_pages_spec("0,2-3", 5) == [0, 2, 3]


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


def test_cmd_invalid_utf8() -> None:
    from cli_anything.manga_translator.translators.cmd import CmdTranslator, CmdTranslateError

    command = [sys.executable, "-c", "import sys; sys.stdout.buffer.write(bytes([255]))"]
    with pytest.raises(CmdTranslateError, match="UTF-8"):
        CmdTranslator(command=command, shell=False).translate_batch("test")

