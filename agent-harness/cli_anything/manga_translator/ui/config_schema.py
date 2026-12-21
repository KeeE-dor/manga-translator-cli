"""Config schema."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from cli_anything.manga_translator.contracts.presets import EXPORT_PRESETS
from cli_anything.manga_translator.engines.registry import list_engines
from cli_anything.manga_translator.infra.config_store import (
    DEFAULT_CLI_CONFIG,
    SECTIONS,
    get_cli_config_paths,
    list_engine_params,
    load_cli_config,
    load_engine_config,
)
from cli_anything.manga_translator.infra.paths import find_repo_root

from .config_files import (
    load_aux_files,
    load_ui_glossaries,
    load_ui_rules,
    scan_local_fonts,
)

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
    "agent_cli.via": ("翻译通道", "唯一翻译模式开关：agent（Agent 自翻）、gemlatch（网页 Gemini）、cdp（多站点直连 CDP）、api（直连 API）、manual（roundtrip 手动导图/回传）"),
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
    "agent_cli.roundtrip_detector": ("Roundtrip 检测器", "白底引导图文本检测来源：auto（优先 Koharu MCP，失败回退 MTU）、koharu、mtu"),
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
    "via": ["agent", "gemlatch", "cdp", "api", "manual"],
    "cdp_site": ["auto", "gemini", "chatgpt", "claude", "aistudio", "deepseek", "qwen"],
    "preset": list(EXPORT_PRESETS.keys()),
    "log_detail": ["standard", "detailed", "full"],
    "koharu_mode": ["bridge", "external"],
    "roundtrip_detector": ["auto", "koharu", "mtu"],
}


def _get_cli_choices() -> dict[str, list[str]]:
    """Return static CLI choices merged with dynamic ``engines.registry.list_engines()``."""
    choices = {k: list(v) for k, v in CLI_CHOICES.items()}
    from cli_anything.manga_translator.translators.registry import pipeline_modes

    choices["via"] = list(dict.fromkeys([*choices["via"], *pipeline_modes()]))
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
