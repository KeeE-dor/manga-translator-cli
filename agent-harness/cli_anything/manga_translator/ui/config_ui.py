"""Zero-dependency local web UI for editing ``config/config.json``."""

from __future__ import annotations

import json
import re
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import yaml

from cli_anything.manga_translator.contracts.presets import EXPORT_PRESETS
from cli_anything.manga_translator.engines.registry import list_engines
from cli_anything.manga_translator.infra.config_store import (
    DEFAULT_CLI_CONFIG,
    SECTIONS,
    get_cli_config_paths,
    list_engine_params,
    load_cli_config,
    load_engine_config,
    reset_engine_config,
    save_cli_config,
    save_engine_config,
)
from cli_anything.manga_translator.infra.paths import find_repo_root

SECTION_LABELS: dict[str, tuple[str, str]] = {
    "quick": ("常用设置", "高频参数一站式调整，日常调参看这里就够了"),
    "agent_cli": ("CLI 与翻译模式", "控制图像引擎后端、翻译通道（agent/gemlatch/cdp/api）、批次、重试、术语表与端口"),
    "detector": ("文本检测 detector", "控制气泡与文字区域检测模型和阈值"),
    "ocr": ("文字识别 ocr", "控制 OCR 模型、混合识别与气泡过滤"),
    "inpainter": ("修复擦除 inpainter", "控制去字修复模型、精度与尺寸"),
    "render": ("嵌字渲染 render", "控制字体、字号、对齐、换行与排版模式"),
    "translator": ("引擎翻译 translator", "控制内置 API 翻译参数与译后检查"),
    "upscale": ("超分放大 upscale", "控制图片放大模型与倍率"),
    "colorizer": ("上色增强 colorizer", "控制黑白漫画上色参数"),
    "cli": ("引擎运行 cli", "控制 GPU、批次、输出格式与导出选项"),
    "root": ("全局杂项 root", "控制全局排序、蒙版膨胀等底层参数"),
    "text_replacements": ("文本替换规则", "编辑 config/text_replacements.yaml（支持普通/正则替换与竖排标点映射）"),
    "rich_text_rules": ("富文本/旋转规则", "编辑 config/rich_text_rules.yaml（支持竖排旋转 -90°、纵中横 tcy 等）"),
    "aux_files": ("过滤词与辅助文件", "编辑 filter_list.json、custom_api_params.json、translation_template.json"),
    "glossaries": ("术语表 glossaries", "查看与编辑 dict/glossaries/*.yaml 术语表"),
}

FIELD_META_ZH: dict[str, tuple[str, str]] = {
    # agent_cli
    "agent_cli.engine": ("图像引擎后端", "视觉检测、去字修复与嵌字渲染后端，默认 mtu（动态读取 engines.registry 已注册引擎）"),
    "agent_cli.via": ("翻译通道", "唯一翻译模式开关：agent（Agent 自翻）、gemlatch（网页 Gemini）、cdp（多站点直连 CDP）、api（直连 API）"),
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
    "agent_cli.cdp_site": ("CDP 目标站点", "auto（自动探测）、gemini、chatgpt、claude、aistudio、deepseek、qwen"),
    "agent_cli.cdp_url": ("CDP 端点 URL", "留空默认 http://127.0.0.1:<cdp_port>"),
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
    "agent_cli.log_detail": ("运行日志详细度", "控制 result/ 运行日志记录粒度：standard（摘要）、detailed（长文本截断）、full（全量原文/译文/提示词）"),
    "agent_cli.log_readable": ("同步可读日志(.log)", "在输出 .jsonl 的同时同步生成便于直接阅读的同名 .log 文本日志"),
    "agent_cli.koharu_mcp_url": ("Koharu MCP 地址", "Koharu 0.127.x 本地 Streamable HTTP MCP 端点，默认 http://127.0.0.1:7878/mcp"),
    "agent_cli.koharu_mode": ("Koharu 集成模式", "bridge（本地 OpenAI 兼容桥接，复用 Koharu 原生排版）或 external（逐阶段外部编排）"),
    "agent_cli.koharu_bridge_port": ("Koharu 桥接端口", "bridge 模式下本地 127.0.0.1 OpenAI 兼容桥接监听端口，默认 18787"),
    "agent_cli.koharu_bin": ("Koharu 可执行文件", "koharu.exe 路径，留空自动探测常见安装目录或环境变量 KOHARU_BIN"),
    "agent_cli.koharu_auto_launch": ("Koharu 自动拉起", "启用后自动覆写配置、拉起/重启 Koharu 并传入图片，结束时无条件恢复原配置"),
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
    "agent_cli.engine",
    "agent_cli.via",
    "translator.target_lang",
    "agent_cli.batch_pages",
    "agent_cli.batch_regions",
    "agent_cli.multimodal",
    "agent_cli.delete_old_chat",
    "agent_cli.port",
    "agent_cli.cdp_port",
    "agent_cli.log_detail",
    "agent_cli.log_readable",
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
    "via": ["agent", "gemlatch", "cdp", "api"],
    "cdp_site": ["auto", "gemini", "chatgpt", "claude", "aistudio", "deepseek", "qwen"],
    "preset": list(EXPORT_PRESETS.keys()),
    "log_detail": ["standard", "detailed", "full"],
    "koharu_mode": ["bridge", "external"],
}


def _get_cli_choices() -> dict[str, list[str]]:
    """Return static CLI choices merged with dynamic ``engines.registry.list_engines()``."""
    choices = {k: list(v) for k, v in CLI_CHOICES.items()}
    engines = list_engines()
    choices["engine"] = engines if engines else ["mtu"]
    return choices


def _infer_cli_type(key: str, default_value: Any) -> str:
    if key == "engine" or key in CLI_CHOICES:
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
    choices_map = _get_cli_choices()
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
                "choices": choices_map.get(key),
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

    section_order = [
        "quick",
        "agent_cli",
        *SECTIONS,
        "root",
        "text_replacements",
        "rich_text_rules",
        "aux_files",
        "glossaries",
    ]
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
    rules = load_ui_rules(root)
    fonts = scan_local_fonts(root)
    aux_files = load_aux_files(root)
    glossaries = load_ui_glossaries(root)

    return {
        "config_path": str(cfg_path),
        "example_path": str(example_path),
        "sections": sections,
        "quick_keys": list(QUICK_KEYS),
        "params": params,
        "config": full_config,
        "rules": rules,
        "fonts": fonts,
        "aux_files": aux_files,
        "glossaries": glossaries,
    }


_FONT_SCAN_CACHE: dict[tuple[str, int], list[dict[str, str]]] = {}
_AUX_FILE_SPECS: dict[str, tuple[str, bool]] = {
    "filter_list.json": ("过滤词列表（contains / exact）", True),
    "custom_api_params.json": ("自定义 API 附加参数", True),
    "translation_template.json": ("翻译提示模板文本", False),
}


def _read_font_family_name(font_path: Path) -> str:
    """Fast-read primary font family name via fontTools (falls back to file stem)."""
    try:
        from fontTools.ttLib import TTFont

        kw = {"fontNumber": 0} if font_path.suffix.lower() == ".ttc" else {}
        with TTFont(str(font_path), lazy=True, **kw) as tf:
            name_tbl = tf["name"]
            # Prefer Windows Unicode family name (nameID=1), then any nameID=1
            preferred = name_tbl.getName(1, 3, 1, 0x0804) or name_tbl.getName(1, 3, 1, 0x0409)
            if preferred:
                val = preferred.toUnicode().strip()
                if val:
                    return val
            for rec in name_tbl.names:
                if rec.nameID == 1:
                    try:
                        val = rec.toUnicode().strip()
                        if val:
                            return val
                    except Exception:
                        continue
    except Exception:
        pass
    return font_path.stem


def scan_local_fonts(repo_root: Optional[Path] = None) -> list[dict[str, str]]:
    """Scan ``<repo_root>/fonts/`` for font files and return unique family entries."""
    root = repo_root if repo_root is not None else find_repo_root()
    fonts_dir = root / "fonts"
    if not fonts_dir.is_dir():
        return []
    files = sorted(
        p for p in fonts_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".ttf", ".otf", ".ttc"}
    )
    cache_key = (str(fonts_dir.resolve()), len(files))
    cached = _FONT_SCAN_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)
    seen: dict[str, str] = {}
    for fpath in files:
        fam = _read_font_family_name(fpath)
        if fam not in seen:
            seen[fam] = fpath.name
    rows = [{"family": fam, "file": fname} for fam, fname in sorted(seen.items(), key=lambda x: x[0].lower())]
    _FONT_SCAN_CACHE[cache_key] = rows
    return list(rows)


def load_aux_files(repo_root: Optional[Path] = None) -> dict[str, dict[str, Any]]:
    """Load auxiliary config files under ``<repo_root>/config/``."""
    root = repo_root if repo_root is not None else find_repo_root()
    cfg_dir = root / "config"
    out: dict[str, dict[str, Any]] = {}
    for fname, (desc, is_json) in _AUX_FILE_SPECS.items():
        fpath = cfg_dir / fname
        content = fpath.read_text(encoding="utf-8") if fpath.is_file() else ("{}\n" if is_json else "")
        out[fname] = {
            "name": fname,
            "path": str(fpath),
            "description": desc,
            "is_json": is_json,
            "content": content,
        }
    return out


def save_aux_file(name: str, content: str, repo_root: Optional[Path] = None) -> Path:
    """Validate and atomically write an auxiliary config file under ``<repo_root>/config/``."""
    if name not in _AUX_FILE_SPECS:
        raise ValueError(f"Unsupported aux config file: {name!r}")
    _desc, is_json = _AUX_FILE_SPECS[name]
    text = str(content or "")
    if is_json:
        try:
            parsed = json.loads(text)
        except Exception as exc:
            raise ValueError(f"{name} 不是合法 JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"{name} 根节点必须是 JSON 对象")
        text = json.dumps(parsed, ensure_ascii=False, indent=2) + "\n"
    root = repo_root if repo_root is not None else find_repo_root()
    target = root / "config" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(target)
    return target


def _safe_glossary_filename(name: str) -> str:
    clean = Path(str(name or "").strip()).name
    if not clean or clean in {".", ".."}:
        raise ValueError("术语表文件名不能为空")
    if not clean.lower().endswith((".yaml", ".yml")):
        clean += ".yaml"
    if not re.match(r"^[\w.\-\u4e00-\u9fff()\[\] ]+$", clean):
        raise ValueError(f"术语表文件名包含非法字符: {clean!r}")
    return clean


def load_ui_glossaries(repo_root: Optional[Path] = None) -> list[dict[str, str]]:
    """List YAML glossary files under ``<repo_root>/dict/glossaries/``."""
    root = repo_root if repo_root is not None else find_repo_root()
    gdir = root / "dict" / "glossaries"
    if not gdir.is_dir():
        return []
    rows: list[dict[str, str]] = []
    for p in sorted(gdir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".yaml", ".yml"}:
            try:
                content = p.read_text(encoding="utf-8")
            except Exception:
                content = ""
            rows.append({"name": p.name, "path": str(p), "content": content})
    return rows


def save_ui_glossary(name: str, content: str, repo_root: Optional[Path] = None) -> Path:
    """Validate YAML syntax and save ``<repo_root>/dict/glossaries/<name>``."""
    fname = _safe_glossary_filename(name)
    text = str(content or "")
    try:
        yaml.safe_load(text)
    except Exception as exc:
        raise ValueError(f"YAML 语法错误: {exc}") from exc
    root = repo_root if repo_root is not None else find_repo_root()
    target = root / "dict" / "glossaries" / fname
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def delete_ui_glossary(name: str, repo_root: Optional[Path] = None) -> bool:
    """Delete a glossary YAML file under ``<repo_root>/dict/glossaries/``."""
    fname = _safe_glossary_filename(name)
    root = repo_root if repo_root is not None else find_repo_root()
    target = root / "dict" / "glossaries" / fname
    if target.is_file():
        target.unlink()
        return True
    return False


def _empty_rules_doc() -> dict[str, list[dict[str, Any]]]:
    return {"common": [], "horizontal": [], "vertical": []}


def _normalize_rules_doc(raw: Any) -> dict[str, list[dict[str, Any]]]:
    out = _empty_rules_doc()
    if not isinstance(raw, dict):
        return out
    for key in ("common", "horizontal", "vertical"):
        items = raw.get(key)
        if isinstance(items, list):
            out[key] = [dict(item) for item in items if isinstance(item, dict)]
    return out


def load_ui_rules(repo_root: Optional[Path] = None) -> dict[str, Any]:
    """Load ``config/text_replacements.yaml`` and ``config/rich_text_rules.yaml``."""
    root = repo_root if repo_root is not None else find_repo_root()
    cfg_dir = root / "config"
    result: dict[str, Any] = {}
    for kind, fname in (
        ("text_replacements", "text_replacements.yaml"),
        ("rich_text_rules", "rich_text_rules.yaml"),
    ):
        fpath = cfg_dir / fname
        loaded: Any = None
        if fpath.is_file():
            try:
                loaded = yaml.safe_load(fpath.read_text(encoding="utf-8"))
            except Exception:
                loaded = None
        result[kind] = {
            "path": str(fpath),
            "data": _normalize_rules_doc(loaded),
        }
    return result


def save_ui_rules(
    kind: str,
    data: dict[str, Any],
    repo_root: Optional[Path] = None,
) -> Path:
    """Validate and atomically write ``text_replacements.yaml`` or ``rich_text_rules.yaml``."""
    if kind not in {"text_replacements", "rich_text_rules"}:
        raise ValueError(f"Unsupported rules kind: {kind!r}")
    if not isinstance(data, dict):
        raise ValueError("规则数据必须是对象")
    normalized = _normalize_rules_doc(data)
    for group_name, items in normalized.items():
        for idx, rule in enumerate(items):
            pattern = str(rule.get("pattern") or "")
            if rule.get("regex") and pattern:
                try:
                    re.compile(pattern)
                except re.error as exc:
                    raise ValueError(f"{group_name}[{idx}] 正则表达式无效 ({pattern!r}): {exc}") from exc
    root = repo_root if repo_root is not None else find_repo_root()
    fname = "text_replacements.yaml" if kind == "text_replacements" else "rich_text_rules.yaml"
    target = root / "config" / fname
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".yaml.tmp")
    tmp.write_text(
        yaml.safe_dump(normalized, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    tmp.replace(target)
    if kind == "rich_text_rules":
        try:
            from manga_translator.rendering.rich_text_rules import invalidate_rich_text_rules_cache

            invalidate_rich_text_rules_cache()
        except Exception:
            pass
    return target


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

        def _is_allowed_local_host(self) -> bool:
            host = str(self.headers.get("Host") or "").strip().lower()
            if not host:
                return True
            hostname = host.split(":", 1)[0]
            return hostname in {"127.0.0.1", "localhost"}

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if not self._is_allowed_local_host():
                self._send_json({"ok": False, "error": "禁止非本地 Host 访问 (DNS rebinding 防护)"}, status=HTTPStatus.FORBIDDEN)
                return
            if path in {"/", "/index.html"}:
                self._send_html(render_config_ui_html(embedded_schema=None))
                return
            if path == "/api/schema":
                self._send_json(build_config_ui_schema(repo_root))
                return
            if path == "/api/config":
                origin = self.headers.get("Origin")
                if origin and not self._is_allowed_local_origin(origin):
                    self._send_json({"ok": False, "error": "禁止跨站读取配置"}, status=HTTPStatus.FORBIDDEN)
                    return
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
            if not self._is_allowed_local_host():
                self._send_json({"ok": False, "error": "禁止非本地 Host 访问 (DNS rebinding 防护)"}, status=HTTPStatus.FORBIDDEN)
                return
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

            if path == "/api/rules":
                try:
                    kind = str(body.get("kind") or "")
                    rules_data = body.get("data")
                    saved = save_ui_rules(kind, rules_data, repo_root)
                    self._send_json(
                        {
                            "ok": True,
                            "path": str(saved),
                            "schema": build_config_ui_schema(repo_root),
                        }
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/rules/import-yaml":
                try:
                    kind = str(body.get("kind") or "")
                    raw_yaml = str(body.get("yaml_text") or "")
                    parsed_yaml = yaml.safe_load(raw_yaml)
                    if not isinstance(parsed_yaml, dict):
                        raise ValueError("YAML 根节点必须是包含 common/horizontal/vertical 的映射对象")
                    saved = save_ui_rules(kind, parsed_yaml, repo_root)
                    self._send_json(
                        {
                            "ok": True,
                            "path": str(saved),
                            "schema": build_config_ui_schema(repo_root),
                        }
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/aux":
                try:
                    name = str(body.get("name") or "")
                    content = str(body.get("content") or "")
                    saved = save_aux_file(name, content, repo_root)
                    self._send_json(
                        {
                            "ok": True,
                            "path": str(saved),
                            "schema": build_config_ui_schema(repo_root),
                        }
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/glossary":
                try:
                    action = str(body.get("action") or "save")
                    name = str(body.get("name") or "")
                    if action == "delete":
                        delete_ui_glossary(name, repo_root)
                    else:
                        save_ui_glossary(name, str(body.get("content") or ""), repo_root)
                    self._send_json(
                        {
                            "ok": True,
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
    handler_cls = _make_handler(root)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", int(port)), handler_cls)
    except OSError as exc:
        print(f"端口 {port} 不可用（{exc}），自动切换到空闲端口...")
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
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
  .rule-bar {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 14px;
    flex-wrap: wrap;
  }
  .tab-btn.active {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }
  .rule-table {
    width: 100%;
    border-collapse: collapse;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
    font-size: 13px;
  }
  .rule-table th, .rule-table td {
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    text-align: left;
    vertical-align: middle;
  }
  .rule-table th {
    background: var(--panel-2);
    font-size: 12px;
    color: var(--muted);
    font-weight: 600;
  }
  .rule-table input[type="text"], .rule-table input[type="number"] {
    width: 100%;
    padding: 5px 8px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    font-size: 12px;
    font-family: ui-monospace, Consolas, monospace;
  }
  .code-editor {
    width: 100%;
    min-height: 300px;
    padding: 12px;
    border-radius: var(--radius);
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--text);
    font-family: ui-monospace, Consolas, monospace;
    font-size: 13px;
    line-height: 1.5;
    resize: vertical;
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
<datalist id="fontFamilyList"></datalist>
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
let workingRules = { text_replacements: { common: [], horizontal: [], vertical: [] }, rich_text_rules: { common: [], horizontal: [], vertical: [] } };
let workingAux = {};
let workingGlossaries = [];
let activeRuleGroup = "vertical";
let activeAuxFile = "filter_list.json";
let activeGlossaryName = "";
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
    const isRuleSec = sec.id === "text_replacements" || sec.id === "rich_text_rules";
    let countText = "";
    let modCount = 0;
    if (isRuleSec) {
      const doc = workingRules[sec.id] || { common: [], horizontal: [], vertical: [] };
      const total = (doc.common || []).length + (doc.horizontal || []).length + (doc.vertical || []).length;
      countText = String(total);
    } else if (sec.id === "aux_files") {
      countText = String(Object.keys(workingAux || {}).length);
    } else if (sec.id === "glossaries") {
      countText = String((workingGlossaries || []).length);
    } else {
      const items = schema.params.filter((p) =>
        sec.id === "quick" ? p.quick : p.section === sec.id
      );
      modCount = items.filter((p) => !sameVal(getVal(p.name), p.default)).length;
      countText = (modCount ? modCount + "/" : "") + items.length;
    }
    const div = document.createElement("div");
    div.className = "nav-item" + (activeSection === sec.id && !searchTerm ? " active" : "");
    div.innerHTML = `<span>${escHtml(sec.label)}</span><span class="badge ${modCount ? "dirty" : ""}">${escHtml(countText)}</span>`;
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
    if (param.name === "render.font_family") {
      inp.setAttribute("list", "fontFamilyList");
      inp.placeholder = "可从 fonts/ 下拉选择或手填系统字体名";
    } else {
      inp.placeholder = opt ? "留空为 null" : "";
    }
    inp.value = cur === null || cur === undefined ? "" : String(cur);
    inp.oninput = () => {
      const raw = inp.value;
      onChanged(raw === "" && opt ? null : raw);
    };
    if (param.name === "render.font_family") {
      const box = document.createElement("div");
      box.style.display = "flex";
      box.style.flexDirection = "column";
      box.style.gap = "6px";
      box.style.flex = "1";
      box.appendChild(inp);
      const fonts = Array.isArray(SCHEMA && SCHEMA.fonts) ? SCHEMA.fonts : [];
      if (fonts.length > 0) {
        const fontSel = document.createElement("select");
        const ph = document.createElement("option");
        ph.value = "";
        ph.textContent = `-- 从 fonts/ 文件夹选择（共 ${fonts.length} 个字体）--`;
        fontSel.appendChild(ph);
        let matched = false;
        fonts.forEach((f) => {
          const fam = String(f.family || "");
          if (!fam) return;
          const o = document.createElement("option");
          o.value = fam;
          o.textContent = f.file ? `${fam} (${f.file})` : fam;
          if (fam === inp.value) {
            o.selected = true;
            matched = true;
          }
          fontSel.appendChild(o);
        });
        if (!matched) ph.selected = true;
        fontSel.onchange = () => {
          if (fontSel.value) {
            inp.value = fontSel.value;
            onChanged(fontSel.value);
          }
        };
        inp.addEventListener("input", () => {
          fontSel.value = fonts.some((f) => f.family === inp.value) ? inp.value : "";
        });
        box.appendChild(fontSel);
      }
      wrap.appendChild(box);
    } else {
      wrap.appendChild(inp);
    }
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

function yamlSerializeObj(obj, indent) {
  const pad = " ".repeat(indent);
  const entries = Object.entries(obj || {});
  if (!entries.length) return "{}";
  const out = [];
  for (const [k, v] of entries) {
    if (v && typeof v === "object" && !Array.isArray(v)) {
      const sub = Object.keys(v).length ? "\n" + yamlSerializeObj(v, indent + 2) : " {}";
      out.push(`${pad}${k}:${sub}`);
    } else if (typeof v === "boolean" || typeof v === "number" || v === null) {
      out.push(`${pad}${k}: ${v === null ? "null" : String(v)}`);
    } else {
      out.push(`${pad}${k}: ${JSON.stringify(String(v))}`);
    }
  }
  return out.join("\n");
}

function dumpSimpleYaml(kind, doc) {
  const esc = (s) => JSON.stringify(String(s ?? ""));
  const lines = [];
  for (const g of ["common", "horizontal", "vertical"]) {
    const list = (doc && doc[g]) || [];
    if (!list.length) {
      lines.push(`${g}: []`);
      continue;
    }
    lines.push(`${g}:`);
    for (const r of list) {
      if (kind === "text_replacements") {
        lines.push(`- pattern: ${esc(r.pattern || "")}`);
        lines.push(`  replace: ${esc(r.replace || "")}`);
        if (r.regex) lines.push(`  regex: true`);
        if (r.enabled === false) lines.push(`  enabled: false`);
        if (r.comment) lines.push(`  comment: ${esc(r.comment)}`);
      } else {
        lines.push(`- enabled: ${r.enabled === false ? "false" : "true"}`);
        lines.push(`  pattern: ${esc(r.pattern || "")}`);
        lines.push(`  regex: ${r.regex ? "true" : "false"}`);
        const st = r.style && typeof r.style === "object" ? r.style : {};
        if (Object.keys(st).length) {
          lines.push(`  style:\n${yamlSerializeObj(st, 4)}`);
        } else {
          lines.push(`  style: {}`);
        }
        lines.push(`  ruby: ${esc(r.ruby || "")}`);
        lines.push(`  tcy: ${r.tcy ? "true" : "false"}`);
        lines.push(`  comment: ${esc(r.comment || "")}`);
      }
    }
  }
  return lines.join("\n") + "\n";
}

function downloadRulesYaml(kind) {
  const text = dumpSimpleYaml(kind, workingRules[kind]);
  const fname = kind === "text_replacements" ? "text_replacements.yaml" : "rich_text_rules.yaml";
  const blob = new Blob([text], { type: "text/yaml;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = fname;
  a.click();
  URL.revokeObjectURL(a.href);
  showToast(`已导出 ${fname}`, "ok");
}

async function saveRules(kind) {
  if (!IS_SERVER) {
    downloadRulesYaml(kind);
    return;
  }
  try {
    const resp = await fetch("/api/rules", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind, data: workingRules[kind] }),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || "保存规则失败");
    schema = data.schema;
    syncWorkingExtrasFromSchema();
    renderNav();
    renderMain();
    showToast(`已保存 ${kind}.yaml`, "ok");
  } catch (err) {
    showToast("保存失败: " + err.message, "err");
  }
}

function renderRulesSection(kind) {
  const main = $("main");
  const meta = schema.sections.find((s) => s.id === kind) || { label: kind, description: "" };
  const doc = workingRules[kind] || { common: [], horizontal: [], vertical: [] };
  const list = doc[activeRuleGroup] || [];

  const head = document.createElement("div");
  head.className = "section-head";
  head.innerHTML = `<h2>${escHtml(meta.label)}</h2><p>${escHtml(meta.description)}</p>`;
  main.appendChild(head);

  const bar = document.createElement("div");
  bar.className = "rule-bar";
  const groupLabels = { common: "通用 common", horizontal: "横排 horizontal", vertical: "竖排 vertical" };
  for (const g of ["common", "horizontal", "vertical"]) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "tab-btn" + (activeRuleGroup === g ? " active" : "");
    btn.textContent = `${groupLabels[g]} (${(doc[g] || []).length})`;
    btn.onclick = () => { activeRuleGroup = g; renderMain(); };
    bar.appendChild(btn);
  }
  const addBtn = document.createElement("button");
  addBtn.type = "button";
  addBtn.textContent = "+ 新增规则";
  addBtn.onclick = () => {
    if (kind === "text_replacements") {
      list.push({ pattern: "", replace: "", regex: false, enabled: true, comment: "" });
    } else {
      list.push({ enabled: true, pattern: "", regex: false, style: { transform: { rotation: -90.0 } }, ruby: "", tcy: false, comment: "" });
    }
    renderNav();
    renderMain();
  };
  bar.appendChild(addBtn);

  const impLbl = document.createElement("label");
  impLbl.className = "btn-label";
  impLbl.textContent = "导入 YAML";
  const impInput = document.createElement("input");
  impInput.type = "file";
  impInput.accept = ".yaml,.yml,text/yaml";
  impInput.hidden = true;
  impInput.onchange = async (e) => {
    const f = e.target.files && e.target.files[0];
    if (!f) return;
    if (!IS_SERVER) {
      showToast("导入 YAML 需要直连模式（运行 manga-translator-cli config ui）", "err");
      e.target.value = "";
      return;
    }
    try {
      const yamlText = await f.text();
      const resp = await fetch("/api/rules/import-yaml", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ kind, yaml_text: yamlText }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || "导入失败");
      schema = data.schema;
      syncWorkingExtrasFromSchema();
      renderNav();
      renderMain();
      showToast(`已导入并保存 ${kind}.yaml`, "ok");
    } catch (err) {
      showToast("导入失败: " + err.message, "err");
    }
    e.target.value = "";
  };
  impLbl.appendChild(impInput);
  bar.appendChild(impLbl);

  const expBtn = document.createElement("button");
  expBtn.type = "button";
  expBtn.textContent = "导出 YAML";
  expBtn.onclick = () => downloadRulesYaml(kind);
  bar.appendChild(expBtn);

  const saveRuleBtn = document.createElement("button");
  saveRuleBtn.type = "button";
  saveRuleBtn.className = "primary";
  saveRuleBtn.textContent = IS_SERVER ? "保存规则到 YAML" : "保存(导出 YAML)";
  saveRuleBtn.onclick = () => saveRules(kind);
  bar.appendChild(saveRuleBtn);
  main.appendChild(bar);

  const q = searchTerm.trim().toLowerCase();
  const indexedRows = list
    .map((rule, idx) => ({ rule, idx }))
    .filter(({ rule }) => {
      if (!q) return true;
      const hay = [rule.pattern, rule.replace, rule.comment, rule.ruby].join(" ").toLowerCase();
      return hay.includes(q);
    });

  if (!indexedRows.length) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = q ? "当前分组没有匹配的规则。" : "当前分组暂无规则，点击「+ 新增规则」添加。";
    main.appendChild(empty);
    return;
  }

  const table = document.createElement("table");
  table.className = "rule-table";
  const thead = document.createElement("thead");
  if (kind === "text_replacements") {
    thead.innerHTML = "<tr><th style='width:54px'>启用</th><th style='width:22%'>匹配 pattern</th><th style='width:22%'>替换为 replace</th><th style='width:54px'>正则</th><th>备注 comment</th><th style='width:68px'>操作</th></tr>";
  } else {
    thead.innerHTML = "<tr><th style='width:54px'>启用</th><th style='width:26%'>匹配 pattern</th><th style='width:54px'>正则</th><th style='width:90px'>旋转角度</th><th style='width:64px'>纵中横</th><th>备注 comment</th><th style='width:68px'>操作</th></tr>";
  }
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  indexedRows.forEach(({ rule, idx }) => {
    const tr = document.createElement("tr");

    const tdEn = document.createElement("td");
    const cbEn = document.createElement("input");
    cbEn.type = "checkbox";
    cbEn.checked = rule.enabled !== false;
    cbEn.onchange = () => { rule.enabled = cbEn.checked; };
    tdEn.appendChild(cbEn);
    tr.appendChild(tdEn);

    const tdPat = document.createElement("td");
    const inPat = document.createElement("input");
    inPat.type = "text";
    inPat.value = String(rule.pattern ?? "");
    inPat.oninput = () => { rule.pattern = inPat.value; };
    tdPat.appendChild(inPat);
    tr.appendChild(tdPat);

    if (kind === "text_replacements") {
      const tdRep = document.createElement("td");
      const inRep = document.createElement("input");
      inRep.type = "text";
      inRep.value = String(rule.replace ?? "");
      inRep.oninput = () => { rule.replace = inRep.value; };
      tdRep.appendChild(inRep);
      tr.appendChild(tdRep);

      const tdRx = document.createElement("td");
      const cbRx = document.createElement("input");
      cbRx.type = "checkbox";
      cbRx.checked = Boolean(rule.regex);
      cbRx.onchange = () => { rule.regex = cbRx.checked; };
      tdRx.appendChild(cbRx);
      tr.appendChild(tdRx);
    } else {
      const tdRx = document.createElement("td");
      const cbRx = document.createElement("input");
      cbRx.type = "checkbox";
      cbRx.checked = Boolean(rule.regex);
      cbRx.onchange = () => { rule.regex = cbRx.checked; };
      tdRx.appendChild(cbRx);
      tr.appendChild(tdRx);

      const tdRot = document.createElement("td");
      const inRot = document.createElement("input");
      inRot.type = "number";
      inRot.step = "any";
      const curRot = Number(((rule.style || {}).transform || {}).rotation || 0);
      inRot.value = String(curRot);
      inRot.oninput = () => {
        const v = Number(inRot.value);
        if (!Number.isNaN(v)) {
          if (v === 0) {
            if (rule.style && rule.style.transform) {
              delete rule.style.transform.rotation;
              if (!Object.keys(rule.style.transform).length) delete rule.style.transform;
            }
          } else {
            rule.style = rule.style || {};
            rule.style.transform = Object.assign({}, rule.style.transform || {}, { rotation: v });
          }
        }
      };
      tdRot.appendChild(inRot);
      tr.appendChild(tdRot);

      const tdTcy = document.createElement("td");
      const cbTcy = document.createElement("input");
      cbTcy.type = "checkbox";
      cbTcy.checked = Boolean(rule.tcy);
      cbTcy.onchange = () => { rule.tcy = cbTcy.checked; };
      tdTcy.appendChild(cbTcy);
      tr.appendChild(tdTcy);
    }

    const tdCmt = document.createElement("td");
    const inCmt = document.createElement("input");
    inCmt.type = "text";
    inCmt.value = String(rule.comment ?? "");
    inCmt.oninput = () => { rule.comment = inCmt.value; };
    tdCmt.appendChild(inCmt);
    tr.appendChild(tdCmt);

    const tdDel = document.createElement("td");
    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "danger reset-mini";
    delBtn.textContent = "删除";
    delBtn.onclick = () => {
      list.splice(idx, 1);
      renderNav();
      renderMain();
    };
    tdDel.appendChild(delBtn);
    tr.appendChild(tdDel);

    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  main.appendChild(table);
}

function renderAuxSection() {
  const main = $("main");
  const meta = schema.sections.find((s) => s.id === "aux_files") || { label: "过滤词与辅助文件", description: "" };
  const head = document.createElement("div");
  head.className = "section-head";
  head.innerHTML = `<h2>${escHtml(meta.label)}</h2><p>${escHtml(meta.description)}</p>`;
  main.appendChild(head);

  const names = Object.keys(workingAux || {});
  if (!names.length) {
    main.innerHTML += '<div class="empty">暂无辅助配置文件。</div>';
    return;
  }
  if (!workingAux[activeAuxFile]) activeAuxFile = names[0];
  const cur = workingAux[activeAuxFile];

  const bar = document.createElement("div");
  bar.className = "rule-bar";
  for (const name of names) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "tab-btn" + (activeAuxFile === name ? " active" : "");
    btn.textContent = name;
    btn.onclick = () => { activeAuxFile = name; renderMain(); };
    bar.appendChild(btn);
  }
  const saveAuxBtn = document.createElement("button");
  saveAuxBtn.type = "button";
  saveAuxBtn.className = "primary";
  saveAuxBtn.textContent = IS_SERVER ? `保存 ${cur.name}` : `导出 ${cur.name}`;
  saveAuxBtn.onclick = async () => {
    if (!IS_SERVER) {
      const blob = new Blob([cur.content || ""], { type: "text/plain;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = cur.name;
      a.click();
      URL.revokeObjectURL(a.href);
      showToast(`已导出 ${cur.name}`, "ok");
      return;
    }
    try {
      const resp = await fetch("/api/aux", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: cur.name, content: cur.content }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || "保存失败");
      schema = data.schema;
      syncWorkingExtrasFromSchema();
      renderMain();
      showToast(`已保存 ${cur.name}`, "ok");
    } catch (err) {
      showToast("保存失败: " + err.message, "err");
    }
  };
  bar.appendChild(saveAuxBtn);
  main.appendChild(bar);

  const desc = document.createElement("p");
  desc.style.cssText = "font-size:12px;color:var(--muted);margin:0 0 8px;";
  desc.textContent = `${cur.description}（${cur.path}）`;
  main.appendChild(desc);

  const ta = document.createElement("textarea");
  ta.className = "code-editor";
  ta.value = cur.content || "";
  ta.oninput = () => { cur.content = ta.value; };
  main.appendChild(ta);
}

function renderGlossariesSection() {
  const main = $("main");
  const meta = schema.sections.find((s) => s.id === "glossaries") || { label: "术语表 glossaries", description: "" };
  const head = document.createElement("div");
  head.className = "section-head";
  head.innerHTML = `<h2>${escHtml(meta.label)}</h2><p>${escHtml(meta.description)}</p>`;
  main.appendChild(head);

  const bar = document.createElement("div");
  bar.className = "rule-bar";
  for (const g of workingGlossaries) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "tab-btn" + (activeGlossaryName === g.name ? " active" : "");
    btn.textContent = g.name;
    btn.onclick = () => { activeGlossaryName = g.name; renderMain(); };
    bar.appendChild(btn);
  }
  const newBtn = document.createElement("button");
  newBtn.type = "button";
  newBtn.textContent = "+ 新建术语表";
  newBtn.onclick = () => {
    const raw = prompt("输入术语表文件名（如 my_manga.yaml）：");
    if (!raw || !raw.trim()) return;
    const fname = raw.trim().endsWith(".yaml") || raw.trim().endsWith(".yml") ? raw.trim() : raw.trim() + ".yaml";
    if (!workingGlossaries.some((x) => x.name === fname)) {
      workingGlossaries.push({ name: fname, path: `dict/glossaries/${fname}`, content: "Person:\n  - original: \"\"\n    translation: \"\"\n" });
    }
    activeGlossaryName = fname;
    renderNav();
    renderMain();
  };
  bar.appendChild(newBtn);
  main.appendChild(bar);

  if (!workingGlossaries.length) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "dict/glossaries/ 暂无术语表，点击「+ 新建术语表」创建。";
    main.appendChild(empty);
    return;
  }
  let cur = workingGlossaries.find((g) => g.name === activeGlossaryName);
  if (!cur) {
    cur = workingGlossaries[0];
    activeGlossaryName = cur.name;
  }

  const actBar = document.createElement("div");
  actBar.className = "rule-bar";
  const saveBtn = document.createElement("button");
  saveBtn.type = "button";
  saveBtn.className = "primary";
  saveBtn.textContent = IS_SERVER ? `保存 ${cur.name}` : `导出 ${cur.name}`;
  saveBtn.onclick = async () => {
    if (!IS_SERVER) {
      const blob = new Blob([cur.content || ""], { type: "text/yaml;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = cur.name;
      a.click();
      URL.revokeObjectURL(a.href);
      showToast(`已导出 ${cur.name}`, "ok");
      return;
    }
    try {
      const resp = await fetch("/api/glossary", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "save", name: cur.name, content: cur.content }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || "保存失败");
      schema = data.schema;
      syncWorkingExtrasFromSchema();
      renderNav();
      renderMain();
      showToast(`已保存 ${cur.name}`, "ok");
    } catch (err) {
      showToast("保存失败: " + err.message, "err");
    }
  };
  actBar.appendChild(saveBtn);

  if (IS_SERVER) {
    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "danger";
    delBtn.textContent = "删除此术语表";
    delBtn.onclick = async () => {
      if (!confirm(`确定删除术语表 ${cur.name} 吗？`)) return;
      try {
        const resp = await fetch("/api/glossary", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action: "delete", name: cur.name }),
        });
        const data = await resp.json();
        if (!resp.ok || !data.ok) throw new Error(data.error || "删除失败");
        schema = data.schema;
        activeGlossaryName = "";
        syncWorkingExtrasFromSchema();
        renderNav();
        renderMain();
        showToast(`已删除 ${cur.name}`, "ok");
      } catch (err) {
        showToast("删除失败: " + err.message, "err");
      }
    };
    actBar.appendChild(delBtn);
  }
  main.appendChild(actBar);

  const ta = document.createElement("textarea");
  ta.className = "code-editor";
  ta.value = cur.content || "";
  ta.oninput = () => { cur.content = ta.value; };
  main.appendChild(ta);
}

function renderMain() {
  const main = $("main");
  main.innerHTML = "";

  const q = searchTerm.trim().toLowerCase();
  if (activeSection === "text_replacements" || activeSection === "rich_text_rules") {
    renderRulesSection(activeSection);
    return;
  }
  if (!q && activeSection === "aux_files") {
    renderAuxSection();
    return;
  }
  if (!q && activeSection === "glossaries") {
    renderGlossariesSection();
    return;
  }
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

function syncWorkingExtrasFromSchema() {
  const r = (schema && schema.rules) || {};
  workingRules = {
    text_replacements: deepClone((r.text_replacements && r.text_replacements.data) || { common: [], horizontal: [], vertical: [] }),
    rich_text_rules: deepClone((r.rich_text_rules && r.rich_text_rules.data) || { common: [], horizontal: [], vertical: [] }),
  };
  workingAux = deepClone((schema && schema.aux_files) || {});
  workingGlossaries = deepClone((schema && schema.glossaries) || []);
  const dl = $("fontFamilyList");
  if (dl) {
    dl.innerHTML = "";
    for (const f of ((schema && schema.fonts) || [])) {
      const opt = document.createElement("option");
      opt.value = f.family;
      opt.label = `${f.family} (${f.file})`;
      dl.appendChild(opt);
    }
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
    syncWorkingExtrasFromSchema();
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
