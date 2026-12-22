"""Concurrent pipeline contract tests without a GPU or network."""

from contextlib import nullcontext
from queue import Queue
from threading import Event

from cli_anything.manga_translator.contracts.models import (
    HealthStatus,
    TranslateReply,
    TranslatorCapabilities,
)
from cli_anything.manga_translator.core.project import create_project
from cli_anything.manga_translator.pipeline.batching import TranslationBatch, pull_batch
from cli_anything.manga_translator.pipeline.concurrent_runner import (
    run_concurrent_pipeline,
)
from cli_anything.manga_translator.tests.test_core import (
    _write_dummy_image,
    _write_page_json,
)
from cli_anything.manga_translator.translators import registry


def test_batch_queue_preserves_order_and_end_marker():
    source = Queue()
    for item in (3, 1, 4, None):
        source.put(item)
    stop = Event()
    assert pull_batch(source, stop, 2, 0) == ([3, 1], False)
    assert pull_batch(source, stop, 2, 0) == ([4], True)
    stop.set()
    assert pull_batch(source, stop, 2, 0) == ([], False)


def test_retry_partition_recomputed_after_partial_reply():
    batch = TranslationBatch(active_pages=[4, 7, 2])
    batch.missing_info = {"missing_regions": [(7, 3), (7, 5), (4, 1)]}
    batch.partition()
    assert batch.done_pages == [2]
    assert batch.fallback_pages == [4, 7]
    batch.missing_info = {}
    batch.partition()
    assert batch.done_pages == [4, 7, 2]
    assert not batch.fallback_pages


def test_registered_transport_runs_without_gateway(tmp_path, monkeypatch):
    image = _write_dummy_image(tmp_path / "1.png")
    _write_page_json(image, [{"text": "hello", "translation": ""}])
    project = create_project([str(image)], profile="default")
    calls = []

    class Offline:
        def health_check(self):
            return HealthStatus(ok=True)

        def translate_batch(self, prompt, **kwargs):
            calls.append(prompt)
            return TranslateReply(text="<<<TRANSLATIONS_START>>>\n#P0\n0\t你好\n<<<TRANSLATIONS_END>>>")

    for key in ("_TRANSLATOR_REGISTRY", "_TRANSLATOR_CAPABILITIES"):
        monkeypatch.setattr(registry, key, getattr(registry, key).copy())
    registry.register_translator(
        "offline", Offline, capabilities=TranslatorCapabilities(name="offline", supports_concurrent=True)
    )
    result = run_concurrent_pipeline(
        project, via="offline", no_render=True, inpaint=False, worker_factory=nullcontext
    )
    assert result["ok"] and len(calls) == 1
    assert result["stages"]["translate_offline"]["translated_pages"] == 1
    assert result["qa_report"]["empty_count"] == 0


def test_zero_retry_budget_still_allows_first_fallback():
    from cli_anything.manga_translator.pipeline.batching import retry_attempts

    assert not retry_attempts(0)
    assert list(retry_attempts(0, fallback=True)) == [1]
    assert list(retry_attempts(2)) == [1, 2]


def test_missing_json_after_enqueue_marks_translation_failed(tmp_path, monkeypatch):
    from cli_anything.manga_translator.pipeline import concurrent_runner as runner

    image = _write_dummy_image(tmp_path / "1.png")
    _write_page_json(image, [{"text": "hello", "translation": ""}])
    project = create_project([str(image)], profile="default")
    read = runner.page_has_json_and_regions
    reads = iter([True, False])

    def disappear(page):
        return read(page) if next(reads, False) else (False, [])

    monkeypatch.setattr(runner, "page_has_json_and_regions", disappear)
    result = run_concurrent_pipeline(
        project,
        via="cdp",
        no_render=True,
        inpaint=False,
        worker_factory=nullcontext,
        invoke_gemlatch_fn=lambda *args, **kwargs: None,
    )
    assert not result["ok"]
    assert not result["stages"]["translate_cdp"]["ok"]
    assert result["failed_pages"] == [{"page": 0, "stage": "translate", "reason": "missing_translations_json"}]


def test_engine_route_precedence_and_fallback():
    from types import SimpleNamespace
    from cli_anything.manga_translator.contracts.models import EngineCapabilities
    from cli_anything.manga_translator.pipeline.strategy import EngineStrategy, select_strategy

    caps = EngineCapabilities(supports_builtin_translate=True, supports_agent_bridge=True, supports_openai_bridge=True)
    engine = SimpleNamespace(capabilities=lambda: caps, run_bridge_pipeline=bool, run_builtin_pipeline=bool, start_agent_bridge_session=bool)
    assert select_strategy(engine, "api", "external") is EngineStrategy.EXTERNAL
    assert select_strategy(engine, "agent", "builtin") is EngineStrategy.BUILTIN
    assert select_strategy(engine, "agent", "bridge") is EngineStrategy.AGENT_BRIDGE
    assert select_strategy(engine, "api", "bridge") is EngineStrategy.BRIDGE
    engine.run_bridge_pipeline = None
    assert select_strategy(engine, "api", "bridge") is EngineStrategy.EXTERNAL


def test_shared_daemon_lifecycle(tmp_path, monkeypatch):
    import json
    from cli_anything.manga_translator.infra import lifecycle

    clock = iter([0, 5, 6, 7, 8])
    monkeypatch.setattr(lifecycle.time, "monotonic", lambda: next(clock))
    beat = lifecycle.Heartbeat()
    assert not beat.expired(3, busy=True)
    assert beat.expired(3)
    beat.touch()
    assert not beat.expired(3)
    monkeypatch.undo()
    path = tmp_path / "nested" / "session.json"
    lifecycle.write_state(path, {"page": 1})
    lifecycle.write_state(path, {"page": 2})
    assert json.loads(path.read_text()) == {"page": 2}
    assert list(path.parent.iterdir()) == [path]


def test_portable_root_without_mtu(tmp_path, monkeypatch):
    from cli_anything.manga_translator.infra.paths import find_repo_root
    for name in ("agent-harness/cli_anything/manga_translator/__main__.py", "config/config-example.json"):
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.touch()
    monkeypatch.setenv("MANGA_TRANSLATOR_HOME", str(tmp_path))
    assert find_repo_root() == tmp_path.resolve()


def test_pipeline_modules_keep_layer_boundaries():
    import ast
    from pathlib import Path

    package = Path(__file__).resolve().parents[1]
    for name in ("pipeline/batching.py", "infra/lifecycle.py"):
        tree = ast.parse((package / name).read_text(encoding="utf8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not node.level and not (node.module or "").startswith("cli_anything")
            if isinstance(node, ast.Import):
                assert all(not alias.name.startswith("cli_anything") for alias in node.names)
    runner = ast.parse((package / "pipeline/concurrent_runner.py").read_text(encoding="utf8"))
    assert not any(isinstance(n, ast.Nonlocal) for n in ast.walk(runner))


def test_cdp_background_target(monkeypatch):
    import inspect
    import json
    import sys
    from types import SimpleNamespace
    from cli_anything.manga_translator.translators.cdp import protocol

    sent = []

    class Socket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def send(self, raw):
            sent.append(json.loads(raw))

        async def recv(self):
            return json.dumps({"id": 1, "result": {"targetId": "new"}})

    monkeypatch.setitem(sys.modules, "websockets", SimpleNamespace(connect=lambda *a, **kw: Socket()))
    monkeypatch.setattr(protocol, "_fetch_cdp_json", lambda *a, **kw: {"webSocketDebuggerUrl": "ws://localhost"})
    monkeypatch.setattr(protocol, "list_cdp_tabs", lambda **kw: [{"id": "new", "webSocketDebuggerUrl": "ws://localhost/tab"}])
    assert protocol._open_background_tab("http://localhost", "https://gemini.google.com/", 1)["id"] == "new"
    assert sent[0]["method"] == "Target.createTarget"
    assert sent[0]["params"]["background"] is True
    assert "Page.bringToFront" not in inspect.getsource(protocol._run_cdp_interaction)


def test_cdp_auto_route_is_per_job_and_ignores_login_pages(monkeypatch):
    import pytest
    from cli_anything.manga_translator.translators.cdp import protocol

    def tab(url):
        return {"url": url, "webSocketDebuggerUrl": "ws://localhost/test"}

    tabs = [tab("https://chatgpt.com/auth/login"), tab("https://gemini.google.com/app")]
    monkeypatch.setattr(protocol, "list_cdp_tabs", lambda **kwargs: tabs)
    route = protocol.CdpRoute()
    endpoint = "http://localhost:9333"
    assert route.select(endpoint, "auto")[0] == "gemini"
    tabs.pop()
    with pytest.raises(protocol.WebCdpError, match="Login required"):
        protocol.CdpRoute().select(endpoint, "auto")
    tabs[0] = tab("https://chatgpt.com/")
    monkeypatch.setattr(protocol, "_open_background_tab", lambda endpoint, url, timeout: tab(url))
    assert route.select(endpoint, "auto")[0] == "gemini"
    assert protocol.CdpRoute().select(endpoint, "auto")[0] == "chatgpt"


def test_external_cdp_batches_and_retries_missing_only(monkeypatch):
    from types import SimpleNamespace
    from cli_anything.manga_translator.pipeline import external_cdp as ext

    monkeypatch.setattr(ext, "load_prompt_instructions", lambda _: "")
    monkeypatch.setattr(ext, "_build_task_prompt", lambda batch, **kw: batch["pages"])
    calls = []

    def send(group, **kwargs):
        calls.append(list(group))
        text = "\n".join(f"#P{p}\n0\ttranslation" for p in group if len(group) == 1 or p != 4)
        return TranslateReply(text=text + "\n#P99\n1\twrong")

    patch, stats = ext.translate_pages(
        SimpleNamespace(send_batch=send), {i: [(0, "source")] for i in range(2, 8)},
        batch_pages=5, max_retries=1, target_lang="CHS", prompt_file=None, timeout=30,
    )
    assert calls == [[2, 3, 4, 5, 6], [4], [7]]
    assert set(patch["pages"]) == set(range(2, 8))
    assert stats["requests"] == 3


def test_external_cdp_disconnect_falls_back_but_login_stops(monkeypatch):
    import pytest
    from types import SimpleNamespace
    from cli_anything.manga_translator.pipeline import external_cdp as ext

    monkeypatch.setattr(ext, "load_prompt_instructions", lambda _: "")
    monkeypatch.setattr(ext, "_build_task_prompt", lambda batch, **kw: batch["pages"])
    calls = []

    def send(group, **kwargs):
        calls.append(list(group))
        if len(group) > 1:
            raise ext.WebCdpError("failed", error=reason)
        return TranslateReply(text=f"#P{next(iter(group))}\n0\tok")

    def run(retries):
        return ext.translate_pages(
            SimpleNamespace(send_batch=send), {2: [(0, "a")], 4: [(0, "b")]},
            batch_pages=2, max_retries=retries, target_lang="CHS", prompt_file=None, timeout=30,
        )

    reason = "cdp_connection_error"
    patch, stats = run(1)
    assert calls == [[2, 4], [2], [4]]
    assert stats["transient_failures"] == 1 and stats["requests"] == 3
    assert set(patch["pages"]) == {2, 4}
    for reason, retries in [("cdp_login_required", 3), ("cdp_rate_limited", 3), ("cdp_timeout", 0)]:
        calls.clear()
        with pytest.raises(ext.WebCdpError):
            run(retries)
        assert calls == [[2, 4]]


def test_koharu_cdp_batch_cli_routing(tmp_path, monkeypatch):
    import json
    from click.testing import CliRunner
    from cli_anything.manga_translator.cli import cli
    from cli_anything.manga_translator.cli import cmd_pipeline

    calls = []

    def run(*args, **kwargs):
        calls.append(kwargs)
        return {"ok": True, "stages": {}}

    monkeypatch.setattr(cmd_pipeline, "run_pipeline", run)
    _write_dummy_image(tmp_path / "001.png")
    args = ["--json", "pipeline", "run", str(tmp_path), "--engine", "koharu", "--via", "cdp", "--batch-pages", "3"]
    for flags, expected in [(["--no-multimodal"], "bridge"), (["--koharu-mode", "external"], "external"), (["--koharu-mode", "bridge"], "bridge"), (["--multimodal"], "bridge")]:
        result = CliRunner().invoke(cli, args + flags)
        assert result.exit_code == 0, (result.output, result.exception)
        assert json.loads(result.stdout)["ok"]
        assert calls[-1]["koharu_mode"] == expected
        assert calls[-1]["batch_pages"] == 3


def test_koharu_denied_port_fails_before_launch(monkeypatch):
    import pytest
    from types import SimpleNamespace
    from cli_anything.manga_translator.engines.koharu import launcher

    class Denied(launcher.socket.socket):
        def bind(self, address):
            assert address == ("127.0.0.1", 7878)
            raise PermissionError(10013, "denied")

    monkeypatch.setattr(launcher.socket, "socket", Denied)
    monkeypatch.setattr(launcher, "_probe_koharu_mcp", lambda *args: (False, False, [], "offline"))
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected launch"))
    with pytest.raises(RuntimeError, match="7878.*10013"):
        launcher.ensure_koharu_ready(SimpleNamespace(mcp_url="http://localhost:7878/mcp"), [])
    launcher._check_mcp_bind("localhost", 18000)


def test_external_cdp_preflight_stops_before_send():
    from types import SimpleNamespace
    import pytest
    from cli_anything.manga_translator.pipeline import external_cdp as ext
    offline = SimpleNamespace(ok=False, detail="offline", error="cdp_unreachable")
    translator = SimpleNamespace(health_check=lambda **kw: offline,
                                 send_batch=lambda *a, **kw: pytest.fail("unexpected send"))
    with pytest.raises(ext.WebCdpError) as exc:
        ext.translate_pages(translator, {1: [(0, "text")]}, batch_pages=5,
                            max_retries=3, target_lang="CHS", prompt_file=None, timeout=30)
    assert exc.value.error == "cdp_unreachable"


def test_backend_requires_dependencies_even_with_package(monkeypatch):
    from cli_anything.manga_translator.engines.mtu import worker_client
    monkeypatch.setattr(worker_client.importlib.util, "find_spec",
                        lambda name: None if name == "torch" else object())
    assert not worker_client._current_env_has_backend(None)


def test_cache_metrics_distinguish_absent_and_reported():
    from cli_anything.manga_translator.pipeline.concurrent_runner import _Pipeline
    runner = object.__new__(_Pipeline)
    runner.cache_stats_available = False
    runner.cache_hits = 0
    runner._record_cache_hits({"cached_tokens": 100})
    assert not runner.cache_stats_available
    runner._record_cache_hits({"cache_hits": 3})
    assert runner.cache_stats_available and runner.cache_hits == 3
