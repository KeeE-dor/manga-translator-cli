from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from cli_anything.manga_translator.core import export as export_mod
from cli_anything.manga_translator.core import gemlatch_translator as gl_mod
from cli_anything.manga_translator.core.manifest import (
    export_manifest,
)
from cli_anything.manga_translator.core.project import (
    create_project,
)
from cli_anything.manga_translator.tests.helpers import (
    _make_two_page_workspace,
    _write_dummy_image,
    _write_page_json,
)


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

