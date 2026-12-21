from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from cli_anything.manga_translator import manga_translator_cli as cli_mod
from cli_anything.manga_translator.core import export as export_mod
from cli_anything.manga_translator.core import gemlatch_translator as gl_mod
from cli_anything.manga_translator.core.manifest import (
    export_manifest,
)
from cli_anything.manga_translator.core.project import (
    create_project,
)
from cli_anything.manga_translator.core.session import _locked_save_json
from cli_anything.manga_translator.tests.helpers import (
    _FakeWorker,
    _make_two_page_workspace,
    _write_dummy_image,
    _write_page_json,
)
from click.testing import CliRunner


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

