"""Zero-dependency local web UI for editing ``config/config.json``."""

from __future__ import annotations

import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from cli_anything.manga_translator.core.cli_config import (
    DEFAULT_CLI_CONFIG,
    get_cli_config_paths,
    load_cli_config,
    save_cli_config,
)
from cli_anything.manga_translator.core.engine_params import (
    SECTIONS,
    list_engine_params,
    load_engine_config,
    reset_engine_config,
    save_engine_config,
)
from cli_anything.manga_translator.core.export import EXPORT_PRESETS
from cli_anything.manga_translator.utils.manga_backend import find_repo_root

SECTION_LABELS: dict[str, tuple[str, str]] = {
    "quick": ("常用设置", "高频参数一站式调整，日常调参看这里就够了"),
    "agent_cli": ("CLI 与翻译模式", "控制翻译通道（agent/gemlatch/api）、批次、重试、术语表与端口"),
    "detector": ("文本检测 detector", "控制气泡与文字区域检测模型和阈值"),
    "ocr": ("文字识别 ocr", "控制 OCR 模型、混合识别与气泡过滤"),
    "inpainter": ("修复擦除 inpainter", "控制去字修复模型、精度与尺寸"),
    "render": ("嵌字渲染 render", "控制字体、字号、对齐、换行与排版模式"),
    "translator": ("引擎翻译 translator", "控制内置 API 翻译参数与译后检查"),
    "upscale": ("超分放大 upscale", "控制图片放大模型与倍率"),
    "colorizer": ("上色增强 colorizer", "控制黑白漫画上色参数"),
    "cli": ("引擎运行 cli", "控制 GPU、批次、输出格式与导出选项"),
    "root": ("全局杂项 root", "控制全局排序、蒙版膨胀等底层参数"),
}

FIELD_META_ZH: dict[str, tuple[str, str]] = {
    # agent_cli
    "agent_cli.via": ("翻译通道", "唯一翻译模式开关：agent（Agent 自翻）、gemlatch（网页 Gemini）、api（直连 API）"),
    "agent_cli.concurrent": ("流水线并发", "提取与翻译阶段并发执行"),
    "agent_cli.batch_pages": ("每批页数", "每次翻译批次打包多少页"),
    "agent_cli.batch_regions": ("每批文本块上限", "单批最多包含多少个文本区域"),
    "agent_cli.max_retries": ("最大重试次数", "翻译失败或格式异常时的重试次数"),
    "agent_cli.prompt_file": ("CLI 提示词文件路径", "CLI 流水线专用；留空使用默认 system_prompt_hq.yaml"),
    "agent_cli.prompt_refresh_every": ("提示词刷新间隔", "每隔多少批重新注入一次系统提示词"),
    "agent_cli.skip_on_refusal": ("拒答跳过", "遇到模型拒答时跳过该批而不是中断整本"),
    "agent_cli.multimodal": ("多模态带图", "把原图一起发给翻译模型辅助理解语境"),
    "agent_cli.multimodal_max_size": ("多模态最大边长", "发送图片前缩放到不超过该像素"),
    "agent_cli.delete_old_chat": ("自动清理旧会话", "GemLatch 模式完成后删除临时聊天记录"),
    "agent_cli.glossary": ("术语表路径", "指定加载的术语表文件（留空不加载）"),
    "agent_cli.save_glossary": ("保存新提取术语", "会话结束时保存新提取的术语表"),
    "agent_cli.save_glossary_name": ("保存术语表名称", "留空按项目名自动命名"),
    "agent_cli.preset": ("输出预设", "默认 chinese_png"),
    "agent_cli.inpaint": ("执行去字修复", "流水线是否执行擦除/修补"),
    "agent_cli.render": ("执行嵌字渲染", "流水线是否渲染最终中文图"),
    "agent_cli.port": ("GemLatch 网关端口", "默认 3006"),
    "agent_cli.cdp_port": ("浏览器 CDP 端口", "默认 9333"),
    "agent_cli.mention": ("GemLatch @Mention", "默认 Gemlatch"),
    "agent_cli.web_model": ("网页端模型", "留空使用网页端当前选中的模型"),
    "agent_cli.ui_mode": ("GemLatch UI 模式", "留空使用默认模式"),
    "agent_cli.gemlatch_bin": ("gemlatch 可执行文件", "留空自动探测路径"),
    "agent_cli.timeout_sec": ("流水线超时(秒)", "默认 3600"),
    "agent_cli.gemlatch_timeout_sec": ("GemLatch 超时(秒)", "默认 600"),
    "agent_cli.daemon_idle_timeout": ("Daemon 空闲超时(秒)", "默认 600"),
    "agent_cli.api_provider": ("API 服务商", "CLI api 模式专用，例如 openai / deepseek"),
    "agent_cli.api_model": ("API 模型名", "CLI api 模式专用，填写模型 ID"),
    "agent_cli.api_base": ("API Base URL", "CLI api 模式专用，兼容 OpenAI 的接口地址"),
    # detector
    "detector.detector": ("检测模型", "气泡/文字框检测后端"),
    "detector.detection_size": ("检测分辨率", "检测前缩放到的目标尺寸，常用 1536 / 2048"),
    "detector.text_threshold": ("文字置信度阈值", "越低检出越多，但可能多出误检"),
    "detector.box_threshold": ("文本框阈值", "控制合并成框的敏感度"),
    "detector.unclip_ratio": ("框外扩比例", "检测框向外扩展系数，默认 2.3"),
    "detector.use_sfx_filter": ("拟声词过滤", "过滤背景拟声词减少误翻"),
    # ocr
    "ocr.ocr": ("OCR 模型", "日漫推荐 48px 或 hayai_ocr"),
    "ocr.use_hybrid_ocr": ("混合 OCR", "主 OCR 失败或置信度低时回退副 OCR"),
    "ocr.secondary_ocr": ("副 OCR 模型", "混合 OCR 模式下使用的备选模型"),
    "ocr.min_text_length": ("最小文本长度", "忽略过短的识别结果"),
    "ocr.ignore_bubble": ("气泡忽略阈值", "大于 0 时忽略气泡外零散文字"),
    # inpainter
    "inpainter.inpainter": ("修复模型", "去字擦除模型，常用 lama_large / default"),
    "inpainter.inpainting_size": ("修复分辨率", "常用 2048"),
    "inpainter.inpainting_precision": ("修复精度", "bf16 / fp16 / fp32，显存小可选 fp16"),
    "inpainter.solid_fill_pure_bubbles": ("纯色气泡直接填色", "加快纯白/纯色气泡擦除速度"),
    # render
    "render.renderer": ("渲染器", "默认 default"),
    "render.layout_mode": ("排版模式", "默认 smart_scaling"),
    "render.alignment": ("对齐方式", "auto / left / center / right"),
    "render.direction": ("排字方向", "auto / horizontal / vertical"),
    "render.font_family": ("字体名或路径", "留空使用默认字体"),
    "render.font_size_offset": ("字号偏移", "整体增大或减小字号"),
    "render.font_scale_ratio": ("字号缩放倍率", "默认 1.0"),
    "render.stroke_width": ("描边粗细", "文字描边宽度比例，默认 0.07"),
    "render.center_text_in_bubble": ("气泡内居中", "强制译文在气泡中心对齐"),
    "render.disable_font_border": ("关闭文字描边", "去掉白边/黑边描边"),
    "render.semantic_linebreak": ("语义换行", "按语义断句而非强行截断"),
    "render.rtl": ("从右到左", "日漫阅读习惯建议开启"),
    # translator
    "translator.target_lang": ("目标语言（全局唯一）", "例如 CHS（简体中文）、CHT（繁体中文）、ENG（英文）"),
    "translator.translator": ("内置翻译后端（非 CLI 主控）", "仅直接调用底层引擎翻译时生效；平时走 CLI 流水线请改 agent_cli.via"),
    "translator.high_quality_prompt_path": ("引擎提示词路径（非 CLI 主控）", "仅直接调用底层引擎时生效；CLI 流水线请改 agent_cli.prompt_file"),
    "translator.extract_glossary": ("自动提取术语（全局唯一）", "翻译时自动抽取专有名词到术语表"),
    "translator.user_api_model": ("引擎 API 模型（非 CLI 主控）", "仅底层引擎直连生效；CLI api 模式请改 agent_cli.api_model"),
    "translator.user_api_base": ("引擎 API 地址（非 CLI 主控）", "仅底层引擎直连生效；CLI api 模式请改 agent_cli.api_base"),
    "translator.convert_to_traditional": ("转为繁体中文", "与 convert_to_simplified 互斥，不要同时开启"),
    "translator.convert_to_simplified": ("转为简体中文", "与 convert_to_traditional 互斥，不要同时开启"),
    "translator.enable_post_translation_check": ("译后质量检查", "检查漏翻/重复/残留"),
    # upscale / colorizer / cli / root
    "upscale.upscaler": ("超分模型", "放大后端"),
    "upscale.upscale_ratio": ("放大倍率", "留空不放大"),
    "colorizer.colorizer": ("上色模型", "默认 none（不启用）"),
    "cli.use_gpu": ("启用 GPU", "有独立显卡建议开启"),
    "cli.disable_onnx_gpu": ("禁用 ONNX GPU", "ONNX 显存异常或报错时开启"),
    "cli.context_size": ("上下文页数（全局唯一）", "翻译时参考的前文页数"),
    "cli.format": ("输出图片格式", "留空使用预设或 png/jpg/webp"),
    "cli.save_quality": ("图片保存质量", "1-100，默认 100"),
    "cli.overwrite": ("覆盖已有输出（全局唯一）", "重新运行时覆盖已生成的输出文件"),
    "cli.verbose": ("详细输出", "打印更多引擎日志"),
    "mask_dilation_offset": ("蒙版膨胀偏移", "擦除遮罩向外扩多少像素，默认 20"),
    "kernel_size": ("核大小", "遮罩形态学核大小，默认 3"),
    "force_simple_sort": ("简单排序", "关闭复杂分镜排序"),
    "use_custom_api_params": ("启用自定义 API 参数", "使用 custom_api_params 配置"),
}

QUICK_KEYS: tuple[str, ...] = (
    "agent_cli.via",
    "translator.target_lang",
    "agent_cli.batch_pages",
    "agent_cli.batch_regions",
    "agent_cli.multimodal",
    "agent_cli.delete_old_chat",
    "agent_cli.port",
    "agent_cli.cdp_port",
    "cli.overwrite",
    "cli.context_size",
    "detector.detector",
    "ocr.ocr",
    "inpainter.inpainter",
    "render.layout_mode",
    "render.semantic_linebreak",
    "render.font_size_offset",
    "render.stroke_width",
    "render.alignment",
    "cli.use_gpu",
    "mask_dilation_offset",
)

CLI_CHOICES: dict[str, list[str]] = {
    "via": ["agent", "gemlatch", "api"],
    "preset": list(EXPORT_PRESETS.keys()),
}


def _infer_cli_type(key: str, default_value: Any) -> str:
    if key in CLI_CHOICES:
        return "enum(str)"
    if isinstance(default_value, bool):
        return "bool"
    if isinstance(default_value, int):
        return "int"
    if isinstance(default_value, float):
        return "float"
    if default_value is None:
        if key in {"semantic_linebreak", "extract_glossary"}:
            return "Optional[bool]"
        if key in {"context_size"}:
            return "Optional[int]"
        return "Optional[str]"
    return "str"


def _cli_param_rows(repo_root: Optional[Path] = None) -> list[dict[str, Any]]:
    current = load_cli_config(repo_root)
    rows: list[dict[str, Any]] = []
    for key, default_val in DEFAULT_CLI_CONFIG.items():
        full_name = f"agent_cli.{key}"
        label, desc = FIELD_META_ZH.get(full_name, (key, ""))
        rows.append(
            {
                "name": full_name,
                "key": key,
                "section": "agent_cli",
                "type": _infer_cli_type(key, default_val),
                "choices": CLI_CHOICES.get(key),
                "default": default_val,
                "current_value": current.get(key, default_val),
                "label": label,
                "description": desc,
                "quick": full_name in QUICK_KEYS,
            }
        )
    return rows


def build_config_ui_schema(repo_root: Optional[Path] = None) -> dict[str, Any]:
    """Build combined schema + current values for the visual config editor."""
    root = repo_root if repo_root is not None else find_repo_root()
    cfg_path, example_path = get_cli_config_paths(root)

    params: list[dict[str, Any]] = []
    params.extend(_cli_param_rows(root))
    for item in list_engine_params(repo_root=root):
        full_name = str(item["name"])
        short_key = full_name.split(".", 1)[1] if "." in full_name else full_name
        label, zh_desc = FIELD_META_ZH.get(full_name, ("", ""))
        desc = zh_desc or str(item.get("description") or "")
        params.append(
            {
                "name": full_name,
                "key": short_key,
                "section": item["section"],
                "type": item["type"],
                "choices": item["choices"],
                "default": item["default"],
                "current_value": item["current_value"],
                "label": label or short_key,
                "description": desc,
                "quick": full_name in QUICK_KEYS,
            }
        )

    section_order = ["quick", "agent_cli", *SECTIONS, "root"]
    sections = [
        {
            "id": sec_id,
            "label": SECTION_LABELS[sec_id][0],
            "description": SECTION_LABELS[sec_id][1],
        }
        for sec_id in section_order
        if sec_id in SECTION_LABELS
    ]

    full_config = load_engine_config(root)
    full_config["agent_cli"] = load_cli_config(root)

    return {
        "config_path": str(cfg_path),
        "example_path": str(example_path),
        "sections": sections,
        "quick_keys": list(QUICK_KEYS),
        "params": params,
        "config": full_config,
    }


def apply_config_ui_payload(
    payload: dict[str, Any],
    repo_root: Optional[Path] = None,
) -> Path:
    """Validate and save a full ``config/config.json`` dict from the web UI."""
    if not isinstance(payload, dict):
        raise ValueError("配置必须是 JSON 对象")
    root = repo_root if repo_root is not None else find_repo_root()
    agent_cli_data = payload.get("agent_cli")
    engine_data = {k: v for k, v in payload.items() if k != "agent_cli"}
    saved_path = save_engine_config(engine_data, root)
    if isinstance(agent_cli_data, dict):
        merged_cli = dict(DEFAULT_CLI_CONFIG)
        merged_cli.update(agent_cli_data)
        saved_path = save_cli_config(merged_cli, root)
    return saved_path


def render_config_ui_html(embedded_schema: Optional[dict[str, Any]] = None) -> str:
    """Render a self-contained single-file HTML config editor (zero external CDN deps)."""
    embedded_json = json.dumps(embedded_schema, ensure_ascii=False).replace("</", "<\\/")
    return _HTML_TEMPLATE.replace("__EMBEDDED_SCHEMA__", embedded_json)


def export_config_ui_html(
    output_path: Path,
    repo_root: Optional[Path] = None,
) -> Path:
    """Export an offline standalone HTML editor preloaded with current config."""
    schema = build_config_ui_schema(repo_root)
    html = render_config_ui_html(embedded_schema=schema)
    out = output_path.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def _make_handler(repo_root: Path):
    class ConfigUiHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html: str, status: int = HTTPStatus.OK) -> None:
            raw = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in {"/", "/index.html"}:
                self._send_html(render_config_ui_html(embedded_schema=None))
                return
            if path == "/api/schema":
                self._send_json(build_config_ui_schema(repo_root))
                return
            if path == "/api/config":
                full = load_engine_config(repo_root)
                full["agent_cli"] = load_cli_config(repo_root)
                self._send_json({"ok": True, "config": full})
                return
            self._send_json({"ok": False, "error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def _is_allowed_local_origin(self, raw_url: Optional[str]) -> bool:
            if not raw_url:
                return True
            try:
                parsed = urlparse(raw_url)
            except Exception:
                return False
            return parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            origin = self.headers.get("Origin")
            referer = self.headers.get("Referer")
            if (origin and not self._is_allowed_local_origin(origin)) or (
                not origin and referer and not self._is_allowed_local_origin(referer)
            ):
                self._send_json({"ok": False, "error": "禁止跨站请求 (Origin/Referer 不合法)"}, status=HTTPStatus.FORBIDDEN)
                return
            max_body_bytes = 4 * 1024 * 1024
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except Exception as exc:
                self._send_json({"ok": False, "error": f"无效 Content-Length: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return
            if length < 0:
                self._send_json({"ok": False, "error": "Content-Length 不能为负数"}, status=HTTPStatus.BAD_REQUEST)
                return
            if length > max_body_bytes:
                self._send_json(
                    {"ok": False, "error": f"请求体过大 (最大 {max_body_bytes} 字节)"},
                    status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                )
                return
            try:
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json({"ok": False, "error": f"无效 JSON: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/config":
                try:
                    saved = apply_config_ui_payload(body, repo_root)
                    self._send_json(
                        {
                            "ok": True,
                            "config_path": str(saved),
                            "schema": build_config_ui_schema(repo_root),
                        }
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/reset":
                try:
                    reset_engine_config(repo_root)
                    _, example_path = get_cli_config_paths(repo_root)
                    example_raw: dict[str, Any] = {}
                    if example_path.is_file():
                        loaded = json.loads(example_path.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            example_raw = loaded
                    reset_cli = dict(DEFAULT_CLI_CONFIG)
                    if isinstance(example_raw.get("agent_cli"), dict):
                        reset_cli.update(example_raw["agent_cli"])
                    saved = save_cli_config(reset_cli, repo_root)
                    self._send_json(
                        {
                            "ok": True,
                            "config_path": str(saved),
                            "schema": build_config_ui_schema(repo_root),
                        }
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            self._send_json({"ok": False, "error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return ConfigUiHandler


def serve_config_ui(
    port: int = 8765,
    open_browser: bool = True,
    repo_root: Optional[Path] = None,
) -> None:
    """Start a local HTTP server hosting the visual config editor until Ctrl+C."""
    root = repo_root if repo_root is not None else find_repo_root()
    server = ThreadingHTTPServer(("127.0.0.1", int(port)), _make_handler(root))
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}/"
    print(f"manga-translator-cli 可视化调参面板已启动：{url}")
    print(f"目标配置文件：{get_cli_config_paths(root)[0]}")
    print("按 Ctrl+C 停止服务。")
    if open_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止服务。")
    finally:
        server.server_close()


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>manga-translator-cli 可视化调参</title>
<style>
  :root {
    --bg: #f6f7f9;
    --panel: #ffffff;
    --panel-2: #f0f2f5;
    --text: #1c2431;
    --muted: #64748b;
    --border: #e2e8f0;
    --accent: #2563eb;
    --accent-hover: #1d4ed8;
    --accent-soft: #eff6ff;
    --danger: #dc2626;
    --ok: #16a34a;
    --warn: #d97706;
    --radius: 10px;
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0f141c;
      --panel: #161d27;
      --panel-2: #1e2736;
      --text: #e6edf5;
      --muted: #94a3b8;
      --border: #2a3444;
      --accent: #3b82f6;
      --accent-hover: #60a5fa;
      --accent-soft: rgba(59, 130, 246, 0.14);
      --danger: #f87171;
      --ok: #4ade80;
      --warn: #fbbf24;
      --shadow: 0 1px 4px rgba(0, 0, 0, 0.3);
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 12px 18px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
  }
  .brand {
    display: flex;
    flex-direction: column;
    min-width: 210px;
  }
  .brand strong { font-size: 15px; letter-spacing: -0.01em; }
  .brand span { font-size: 11px; color: var(--muted); font-family: ui-monospace, Consolas, monospace; }
  .mode-pill {
    font-size: 11px;
    padding: 3px 8px;
    border-radius: 999px;
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 600;
  }
  .search-wrap { flex: 1; min-width: 200px; max-width: 420px; }
  .search-wrap input {
    width: 100%;
    padding: 8px 12px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--text);
    font-size: 13px;
    outline: none;
  }
  .search-wrap input:focus { border-color: var(--accent); background: var(--panel); }
  .toolbar-actions { display: flex; align-items: center; gap: 8px; margin-left: auto; flex-wrap: wrap; }
  button, .btn-label {
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--text);
    padding: 7px 12px;
    border-radius: 8px;
    font-size: 13px;
    cursor: pointer;
    font-weight: 500;
    transition: background 0.12s, border-color 0.12s;
  }
  button:hover, .btn-label:hover { background: var(--panel-2); }
  button.primary {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }
  button.primary:hover { background: var(--accent-hover); }
  button.danger { color: var(--danger); }
  .toggle-inline {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: var(--muted);
    cursor: pointer;
    user-select: none;
  }
  .layout {
    flex: 1;
    display: flex;
    min-height: 0;
  }
  aside {
    width: 230px;
    background: var(--panel);
    border-right: 1px solid var(--border);
    overflow-y: auto;
    padding: 10px;
    flex-shrink: 0;
  }
  .nav-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 10px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 13px;
    color: var(--text);
    margin-bottom: 2px;
  }
  .nav-item:hover { background: var(--panel-2); }
  .nav-item.active {
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 600;
  }
  .badge {
    font-size: 11px;
    padding: 1px 6px;
    border-radius: 999px;
    background: var(--panel-2);
    color: var(--muted);
  }
  .badge.dirty {
    background: var(--accent);
    color: #fff;
  }
  main {
    flex: 1;
    overflow-y: auto;
    padding: 20px 24px 60px;
  }
  .section-head {
    margin-bottom: 16px;
  }
  .section-head h2 { margin: 0 0 4px; font-size: 18px; }
  .section-head p { margin: 0; font-size: 13px; color: var(--muted); }
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(340px, 1fr));
    gap: 12px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 13px 14px;
    box-shadow: var(--shadow);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .card.modified { border-color: var(--accent); }
  .card-top {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
  }
  .card-title { font-size: 14px; font-weight: 600; line-height: 1.3; }
  .card-key {
    font-size: 11px;
    color: var(--muted);
    font-family: ui-monospace, Consolas, monospace;
    margin-top: 2px;
    word-break: break-all;
  }
  .card-desc { font-size: 12px; color: var(--muted); line-height: 1.45; }
  .type-tag {
    font-size: 10px;
    padding: 2px 6px;
    border-radius: 6px;
    background: var(--panel-2);
    color: var(--muted);
    font-family: ui-monospace, Consolas, monospace;
    white-space: nowrap;
  }
  .control-row {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: auto;
  }
  .control-row input[type="text"],
  .control-row input[type="number"],
  .control-row select {
    flex: 1;
    min-width: 0;
    padding: 7px 9px;
    border-radius: 7px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    font-size: 13px;
  }
  .control-row input:focus, .control-row select:focus {
    outline: none;
    border-color: var(--accent);
  }
  .reset-mini {
    padding: 5px 8px;
    font-size: 11px;
    color: var(--muted);
  }
  .card-meta {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: var(--muted);
    font-family: ui-monospace, Consolas, monospace;
  }
  .switch {
    position: relative;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    cursor: pointer;
    font-size: 13px;
  }
  .switch input { width: 38px; height: 21px; accent-color: var(--accent); cursor: pointer; }
  .toast {
    position: fixed;
    right: 20px;
    bottom: 20px;
    padding: 10px 16px;
    border-radius: 9px;
    background: #1e293b;
    color: #fff;
    font-size: 13px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    opacity: 0;
    transform: translateY(8px);
    transition: all 0.18s;
    pointer-events: none;
    z-index: 99;
  }
  .toast.show { opacity: 1; transform: translateY(0); }
  .toast.ok { background: #15803d; }
  .toast.err { background: #b91c1c; }
  dialog {
    width: min(760px, 92vw);
    border: 1px solid var(--border);
    border-radius: 12px;
    background: var(--panel);
    color: var(--text);
    padding: 18px;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
  }
  dialog::backdrop { background: rgba(0, 0, 0, 0.45); }
  dialog pre {
    max-height: 55vh;
    overflow: auto;
    background: var(--bg);
    padding: 12px;
    border-radius: 8px;
    border: 1px solid var(--border);
    font-size: 12px;
    margin: 12px 0;
  }
  .empty {
    color: var(--muted);
    font-size: 14px;
    padding: 40px 0;
    text-align: center;
  }
  @media (max-width: 760px) {
    .layout { flex-direction: column; }
    aside { width: 100%; max-height: 160px; border-right: none; border-bottom: 1px solid var(--border); display: flex; flex-wrap: wrap; gap: 4px; }
    .nav-item { margin-bottom: 0; }
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <strong>manga-translator-cli 调参面板</strong>
    <span id="cfgPath">加载中...</span>
  </div>
  <span class="mode-pill" id="modePill">连接中</span>
  <div class="search-wrap">
    <input id="searchInput" type="search" placeholder="搜索参数名、中文说明或选项 (例如: ocr / font / batch)..." />
  </div>
  <div class="toolbar-actions">
    <label class="toggle-inline">
      <input id="onlyModified" type="checkbox" /> 仅看非默认值
    </label>
    <button id="previewBtn" type="button">预览 JSON</button>
    <label class="btn-label">导入 JSON<input id="importFile" type="file" accept=".json,application/json" hidden /></label>
    <button id="exportBtn" type="button">导出 JSON</button>
    <button id="resetBtn" class="danger" type="button">恢复默认</button>
    <button id="saveBtn" class="primary" type="button">保存配置</button>
  </div>
</header>
<div class="layout">
  <aside id="nav"></aside>
  <main id="main"></main>
</div>
<div id="toast" class="toast"></div>
<dialog id="jsonDialog">
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <strong>当前 config.json 预览（含未保存改动）</strong>
    <button id="closeDialogBtn" type="button">关闭</button>
  </div>
  <pre id="jsonPreview"></pre>
  <div style="display:flex;gap:8px;justify-content:flex-end;">
    <button id="copyJsonBtn" type="button">复制 JSON</button>
    <button id="downloadJsonBtn" class="primary" type="button">下载 config.json</button>
  </div>
</dialog>

<script>
const EMBEDDED_SCHEMA = __EMBEDDED_SCHEMA__;
const IS_SERVER = EMBEDDED_SCHEMA === null;

let schema = null;
let workingConfig = {};
let activeSection = "quick";
let searchTerm = "";
let onlyModified = false;

const $ = (id) => document.getElementById(id);

function showToast(msg, kind = "") {
  const el = $("toast");
  el.textContent = msg;
  el.className = "toast show " + kind;
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => { el.className = "toast"; }, 2600);
}

function deepClone(v) { return JSON.parse(JSON.stringify(v)); }

function getVal(name) {
  const parts = name.split(".");
  if (parts.length === 1) return workingConfig[parts[0]];
  const [sec, key] = parts;
  return workingConfig[sec] ? workingConfig[sec][key] : undefined;
}

function setVal(name, value) {
  const parts = name.split(".");
  if (parts.length === 1) {
    workingConfig[parts[0]] = value;
  } else {
    const [sec, key] = parts;
    if (!workingConfig[sec] || typeof workingConfig[sec] !== "object") workingConfig[sec] = {};
    workingConfig[sec][key] = value;
  }
}

function sameVal(a, b) {
  if (a === b) return true;
  if (a === null || a === undefined) return b === null || b === undefined;
  return JSON.stringify(a) === JSON.stringify(b);
}

function fmtVal(v) {
  if (v === null || v === undefined) return "null";
  if (typeof v === "string") return v === "" ? '""' : v;
  return String(v);
}

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function isOptional(typeStr) {
  return String(typeStr || "").startsWith("Optional[");
}

function baseType(typeStr) {
  let t = String(typeStr || "str");
  if (t.startsWith("Optional[") && t.endsWith("]")) t = t.slice(9, -1);
  return t;
}

function renderNav() {
  const nav = $("nav");
  nav.innerHTML = "";
  for (const sec of schema.sections) {
    const items = schema.params.filter((p) =>
      sec.id === "quick" ? p.quick : p.section === sec.id
    );
    const modCount = items.filter((p) => !sameVal(getVal(p.name), p.default)).length;
    const div = document.createElement("div");
    div.className = "nav-item" + (activeSection === sec.id && !searchTerm ? " active" : "");
    div.innerHTML = `<span>${escHtml(sec.label)}</span><span class="badge ${modCount ? "dirty" : ""}">${modCount ? modCount + "/" : ""}${items.length}</span>`;
    div.onclick = () => {
      activeSection = sec.id;
      if (searchTerm) {
        searchTerm = "";
        $("searchInput").value = "";
      }
      renderNav();
      renderMain();
    };
    nav.appendChild(div);
  }
}

function makeControl(param) {
  const cur = getVal(param.name);
  const opt = isOptional(param.type);
  const bt = baseType(param.type);
  const wrap = document.createElement("div");
  wrap.className = "control-row";

  const onChanged = (newVal) => {
    setVal(param.name, newVal);
    renderNav();
    const card = wrap.closest(".card");
    if (card) card.classList.toggle("modified", !sameVal(newVal, param.default));
    const curSpan = card && card.querySelector("[data-cur]");
    if (curSpan) curSpan.textContent = "当前: " + fmtVal(newVal);
  };

  if (Array.isArray(param.choices) && param.choices.length > 0) {
    const sel = document.createElement("select");
    if (opt) {
      const noneOpt = document.createElement("option");
      noneOpt.value = "__NULL__";
      noneOpt.textContent = "(留空 / null)";
      sel.appendChild(noneOpt);
    }
    for (const c of param.choices) {
      const o = document.createElement("option");
      o.value = c;
      o.textContent = c;
      sel.appendChild(o);
    }
    sel.value = cur === null || cur === undefined ? "__NULL__" : String(cur);
    sel.onchange = () => onChanged(sel.value === "__NULL__" ? null : sel.value);
    wrap.appendChild(sel);
  } else if (bt === "bool" && !opt) {
    const lbl = document.createElement("label");
    lbl.className = "switch";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = Boolean(cur);
    const txt = document.createElement("span");
    txt.textContent = cb.checked ? "开启 (true)" : "关闭 (false)";
    cb.onchange = () => {
      txt.textContent = cb.checked ? "开启 (true)" : "关闭 (false)";
      onChanged(cb.checked);
    };
    lbl.appendChild(cb);
    lbl.appendChild(txt);
    wrap.appendChild(lbl);
  } else if (bt === "bool" && opt) {
    const sel = document.createElement("select");
    [
      ["__NULL__", "跟随默认 (null)"],
      ["true", "开启 (true)"],
      ["false", "关闭 (false)"],
    ].forEach(([v, t]) => {
      const o = document.createElement("option");
      o.value = v;
      o.textContent = t;
      sel.appendChild(o);
    });
    sel.value = cur === null || cur === undefined ? "__NULL__" : String(cur);
    sel.onchange = () => onChanged(sel.value === "__NULL__" ? null : sel.value === "true");
    wrap.appendChild(sel);
  } else if (bt === "int" || bt === "float") {
    const inp = document.createElement("input");
    inp.type = "number";
    inp.step = bt === "int" ? "1" : "any";
    inp.placeholder = opt ? "留空为 null" : String(param.default ?? "");
    inp.value = cur === null || cur === undefined ? "" : String(cur);
    inp.oninput = () => {
      const raw = inp.value.trim();
      if (raw === "") {
        onChanged(opt ? null : param.default);
        return;
      }
      if (bt === "int") {
        if (/^-?\d+$/.test(raw)) onChanged(parseInt(raw, 10));
      } else {
        const num = parseFloat(raw);
        if (!Number.isNaN(num)) onChanged(num);
      }
    };
    wrap.appendChild(inp);
  } else {
    const inp = document.createElement("input");
    inp.type = "text";
    inp.placeholder = opt ? "留空为 null" : "";
    inp.value = cur === null || cur === undefined ? "" : String(cur);
    inp.oninput = () => {
      const raw = inp.value;
      onChanged(raw === "" && opt ? null : raw);
    };
    wrap.appendChild(inp);
  }

  const resetBtn = document.createElement("button");
  resetBtn.type = "button";
  resetBtn.className = "reset-mini";
  resetBtn.title = "恢复此项为默认值";
  resetBtn.textContent = "重置";
  resetBtn.onclick = () => {
    setVal(param.name, param.default);
    renderNav();
    renderMain();
  };
  wrap.appendChild(resetBtn);
  return wrap;
}

function renderMain() {
  const main = $("main");
  main.innerHTML = "";

  const q = searchTerm.trim().toLowerCase();
  let items = schema.params.filter((p) => {
    if (q) {
      const hay = [
        p.name,
        p.label,
        p.description,
        p.section,
        Array.isArray(p.choices) ? p.choices.join(" ") : "",
      ].join(" ").toLowerCase();
      return hay.includes(q);
    }
    return activeSection === "quick" ? p.quick : p.section === activeSection;
  });

  if (onlyModified) {
    items = items.filter((p) => !sameVal(getVal(p.name), p.default));
  }

  const head = document.createElement("div");
  head.className = "section-head";
  if (q) {
    head.innerHTML = `<h2>搜索结果：${escHtml(q)}</h2><p>匹配到 ${items.length} 个参数</p>`;
  } else {
    const meta = schema.sections.find((s) => s.id === activeSection) || { label: activeSection, description: "" };
    head.innerHTML = `<h2>${escHtml(meta.label)}</h2><p>${escHtml(meta.description)}（共 ${items.length} 项）</p>`;
  }
  main.appendChild(head);

  if (items.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "没有匹配的参数。";
    main.appendChild(empty);
    return;
  }

  const grid = document.createElement("div");
  grid.className = "grid";
  for (const p of items) {
    const cur = getVal(p.name);
    const modified = !sameVal(cur, p.default);
    const card = document.createElement("div");
    card.className = "card" + (modified ? " modified" : "");
    card.innerHTML = `
      <div class="card-top">
        <div>
          <div class="card-title">${escHtml(p.label)}</div>
          <div class="card-key">${escHtml(p.name)}</div>
        </div>
        <span class="type-tag">${escHtml(p.type)}</span>
      </div>
      ${p.description ? `<div class="card-desc">${escHtml(p.description)}</div>` : ""}
    `;
    card.appendChild(makeControl(p));
    const meta = document.createElement("div");
    meta.className = "card-meta";
    meta.innerHTML = `<span>默认: ${escHtml(fmtVal(p.default))}</span><span data-cur>当前: ${escHtml(fmtVal(cur))}</span>`;
    card.appendChild(meta);
    grid.appendChild(card);
  }
  main.appendChild(grid);
}

function downloadJson() {
  const blob = new Blob([JSON.stringify(workingConfig, null, 2) + "\n"], { type: "application/json;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "config.json";
  a.click();
  URL.revokeObjectURL(a.href);
  showToast("已导出 config.json", "ok");
}

async function saveConfig() {
  if (!IS_SERVER) {
    downloadJson();
    return;
  }
  try {
    const resp = await fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(workingConfig),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || "保存失败");
    schema = data.schema;
    workingConfig = deepClone(schema.config);
    renderNav();
    renderMain();
    showToast("已保存到 config/config.json", "ok");
  } catch (err) {
    showToast("保存失败: " + err.message, "err");
  }
}

async function resetAll() {
  if (!confirm("确定要把所有配置恢复为 config-example.json 默认值吗？")) return;
  if (!IS_SERVER) {
    for (const p of schema.params) setVal(p.name, p.default);
    renderNav();
    renderMain();
    showToast("已在页面中恢复默认（请导出覆盖）", "ok");
    return;
  }
  try {
    const resp = await fetch("/api/reset", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || "重置失败");
    schema = data.schema;
    workingConfig = deepClone(schema.config);
    renderNav();
    renderMain();
    showToast("已恢复默认并写入 config.json", "ok");
  } catch (err) {
    showToast("重置失败: " + err.message, "err");
  }
}

async function init() {
  try {
    if (IS_SERVER) {
      const resp = await fetch("/api/schema");
      if (!resp.ok) throw new Error("无法加载 /api/schema");
      schema = await resp.json();
      $("modePill").textContent = "直连保存模式";
      $("saveBtn").textContent = "保存配置";
    } else {
      schema = EMBEDDED_SCHEMA;
      $("modePill").textContent = "离线单文件模式";
      $("saveBtn").textContent = "保存(导出 JSON)";
    }
    workingConfig = deepClone(schema.config || {});
    $("cfgPath").textContent = schema.config_path || "config/config.json";
    renderNav();
    renderMain();
  } catch (err) {
    $("main").innerHTML = `<div class="empty">加载失败：${escHtml(err.message)}</div>`;
  }
}

$("searchInput").addEventListener("input", (e) => {
  searchTerm = e.target.value;
  renderNav();
  renderMain();
});
$("onlyModified").addEventListener("change", (e) => {
  onlyModified = e.target.checked;
  renderMain();
});
$("saveBtn").addEventListener("click", saveConfig);
$("exportBtn").addEventListener("click", downloadJson);
$("resetBtn").addEventListener("click", resetAll);
$("previewBtn").addEventListener("click", () => {
  $("jsonPreview").textContent = JSON.stringify(workingConfig, null, 2);
  $("jsonDialog").showModal();
});
$("closeDialogBtn").addEventListener("click", () => $("jsonDialog").close());
$("copyJsonBtn").addEventListener("click", async () => {
  await navigator.clipboard.writeText(JSON.stringify(workingConfig, null, 2));
  showToast("已复制 JSON", "ok");
});
$("downloadJsonBtn").addEventListener("click", downloadJson);
$("importFile").addEventListener("change", async (e) => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  try {
    const parsed = JSON.parse(await file.text());
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("根节点必须是对象");
    workingConfig = parsed;
    renderNav();
    renderMain();
    showToast("已导入 JSON，记得点保存", "ok");
  } catch (err) {
    showToast("导入失败: " + err.message, "err");
  }
  e.target.value = "";
});

init();
</script>
</body>
</html>
"""
