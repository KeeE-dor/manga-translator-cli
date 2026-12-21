from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

from cli_anything.manga_translator import manga_translator_cli as cli_mod
from cli_anything.manga_translator.core import export as export_mod
from cli_anything.manga_translator.core import gemlatch_translator as gl_mod
from cli_anything.manga_translator.core.project import (
    create_project,
    save_project,
)
from cli_anything.manga_translator.tests.helpers import (
    _write_dummy_image,
    _write_page_json,
)
from click.testing import CliRunner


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

