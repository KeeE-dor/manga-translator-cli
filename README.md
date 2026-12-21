# manga-translator-cli

独立、轻量化、Agent 原生的漫画全自动翻译命令行工具。

本项目与桌面端 [manga-translator-ui](https://github.com/hgmzhn/manga-translator-ui)（MTU）**完全独立**：剔除了 Qt 桌面窗口 UI、84 个 Web Server 文件（FastAPI/uvicorn 等）和桌面插件包袱，同时**100% 完整保留了 MTU 的检测、OCR、去字修图与离屏排版渲染能力**，并将全部翻译与图像参数 CLI 化。**所有翻译产物（`manga_translator_work/`）100% 兼容原版 MTU 桌面端，随时拖进 MTU 即可直接编辑。**

## 核心亮点

- **零 API 费用 + 免部署本地大语言模型**：本地显卡仅负责轻量的检测、OCR、修图与嵌字，翻译交由免费的 AI Agent（如 WorkBuddy `Hy4 Flash`、Antigravity、Cursor 等）或外挂 [GemLatch](https://github.com/DicSeek/gemlatch) 调用免费网页端 Gemini，同时保留 `--via api` 备用。
- **三路并发流水线**：单常驻 GPU 进程（模型整本只加载一次），提取、翻译、修图渲染并行推进，边翻边出图。
- **全部 MTU 参数 CLI 化**：支持 `--detector`、`--ocr`、`--inpainter`、`--layout-mode`、`--font-size-offset`、`--mask-dilation-offset` 等全量一等 CLI 选项，外加万能 `--set section.key=value` 与 `config list-params / engine-set / engine-show / engine-reset`，无需再开桌面端调参。
- **高质量纯文本连贯翻译**：分镜/格子感知阅读顺序（OpenCV + 递归 XY-cut）、前 N 页滑动上下文、提示词与术语表解耦（自动提取术语默认阅后即焚，连载可开 `--save-glossary`）、0 成本本地译后 QA（残留假名与空译文检测）。
- **100% MTU 编辑器兼容**：生成的 `manga_translator_work/json/*_translations.json`、`originals/`、`inpainted/`、`masks/` 和 `Chinese/` 与原版 MTU 完全一致。

## 快速安装

```powershell
git clone https://github.com/KeeE-dor/manga-translator-cli.git
cd manga-translator-cli
.\install.ps1
```

可选参数：
- CPU 环境：`.\install.ps1 -CudaVersion cpu`
- 仅装轻量 CLI：`.\install.ps1 -CliOnly`

`install.ps1` 会自动以可编辑模式同时安装 `agent-harness` 与 `koharu-harness`（如需手动安装 Koharu 伴生包，可运行 `pip install -e ./koharu-harness`）。

安装完成后运行环境体检：

```powershell
manga-translator-cli doctor --no-gemlatch
```

### 按引擎安装与打包

Windows 默认使用 Full。可用 `-ShowPlan` 查看组件清单，不会安装依赖或创建打包目录。

| EngineProfile | 安装组件 | 默认虚拟环境 |
| --- | --- | --- |
| Full | CLI、MTU、Koharu 客户端 | .venv |
| MTU | CLI、MTU | .venv |
| Koharu | CLI、Koharu 客户端，另需可运行的 Koharu | .venv-koharu |
| Lite | CLI、项目与文本工具，无本地图像引擎 | .venv-lite |

```powershell
.\install.ps1 -EngineProfile Lite -ShowPlan
.\install.ps1 -EngineProfile Koharu
.\.venv-koharu\Scripts\manga-translator-cli.exe --help
.\build_portable.ps1 -EngineProfile Koharu -EnvDir D:\envs\koharu-python -Format dir
```

已有配置会保留。切换到 Koharu 时请显式传入 `--engine koharu`。旧参数 `-CliOnly` 继续使用 .venv 和两个 harness，不能与 `-EngineProfile` 同用。便携版会复制源 Python 环境，请使用根目录有 python.exe 的独立环境。Lite 和 Koharu 需要不含 Torch 的源环境，不支持打包 MTU 模型。

### 调度与兼容性

- 引擎的原生翻译、Agent 桥接、OpenAI 桥接、外部编辑由 `pipeline/strategy.py` 根据能力和运行选项选择。使用 MTU 工作文件协议的引擎可声明 `uses_project_artifacts`。
- 并发调度由 `pipeline/concurrent_runner.py` 负责，批次与重试规则位于 `pipeline/batching.py`，渠道连接位于 `pipeline/transport.py`。CDP 的阶段结果使用 `stages.translate_cdp`。
- 两套守护进程共用 `infra/lifecycle.py`。项目与译文操作保留 `core/project.py` 和 `core/manifest.py` 导入路径。界面参数、辅助文件和模板分别位于 `ui/config_schema.py`、`ui/config_files.py`、`ui/config_template.py`。
- 测试入口 `tests/test_core.py` 汇集各主题的 `cases_*.py`。新增并发及模块边界测试在 `tests/test_concurrent.py`。从仓库根目录执行以下命令，真实 Koharu 集成测试还需要运行中的服务和 `KOHARU_LIVE_TEST=1`。

```powershell
$env:PYTHONPATH = "$PWD\agent-harness;$PWD\koharu-harness;$PWD"
python -m pytest agent-harness/cli_anything/manga_translator/tests/test_core.py agent-harness/cli_anything/manga_translator/tests/test_concurrent.py koharu-harness/cli_anything/koharu/tests -q
```

## 接入 AI Agent

将仓库中的 `skills/manga-translator-cli/SKILL.md` 复制或导入到你使用的 AI Agent（如 WorkBuddy、Antigravity、Cursor、Claude Code 等）的技能目录即可用自然语言直接指挥翻译。

## 常用命令

```powershell
# 1. 默认 Agent 自翻译（零配置、三路并发、完全免费）
manga-translator-cli --json pipeline run "D:\manga\ch01" --via agent --inpaint --preset chinese_png

# 2. 外挂 GemLatch 调用免费网页端 Gemini（质量更高，支持 5 页分批与风控降级逐页重试）
manga-translator-cli --json translate check-gemlatch --port 3006
manga-translator-cli --json pipeline run "D:\manga\ch01" --via gemlatch --inpaint --preset chinese_png

# 2b. 直连浏览器 CDP（无需启动 GemLatch 网关，支持 gemini/deepseek/chatgpt/claude/aistudio/qwen）
manga-translator-cli --json translate check-cdp --cdp-port 9333 --cdp-site auto
manga-translator-cli --json pipeline run "D:\manga\ch01" --via cdp --cdp-site gemini --inpaint --preset chinese_png
# 如需连接远程 CDP 调试端点（默认拒绝），需显式设置环境变量 MANGA_TRANSLATOR_ALLOW_REMOTE_CDP=1 并传入 --cdp-url
# MANGA_TRANSLATOR_CDP_COOLDOWN 控制相邻 CDP 请求间的差值冷却（秒，默认 3-8；设为 0 禁用，或如 "5-10" 自定义区间）
# MANGA_TRANSLATOR_CDP_MODEL / MANGA_TRANSLATOR_CDP_THINKING_LEVEL 控制 Gemini 网页端自动切换的模型与思考等级（默认 helium / low；设为 none/off/keep 可关闭）
# MANGA_TRANSLATOR_CDP_THINKING_TIMEOUT 控制停留在 Thinking 占位态的最大等待秒数（默认 60；超时自动点停止并开新会话重试，设为 0 禁用）
# 如需自定义站点 DOM 选择器，可复制 config/cdp_selectors.example.json 为 config/cdp_selectors.json

# 3. 切换默认翻译通道（config/config.json -> agent_cli）
manga-translator-cli --json config cli-set via agent     # 或 gemlatch / cdp / api
manga-translator-cli --json config cli-set engine mtu    # 默认视觉/OCR/修图/渲染引擎

# 3b. 单次运行指定引擎后端（默认遵循 agent_cli.engine）
manga-translator-cli --json pipeline run "D:\manga\ch01" --engine mtu --via agent --inpaint --preset chinese_png

# 3c. 使用 Koharu 0.127.x 引擎（--engine koharu，install.ps1 会自动安装 koharu-harness；手动安装：pip install -e ./koharu-harness）
# - bridge 模式（默认）：复用 Koharu 原生提示词与 Placement 排版，由本地 127.0.0.1:18787/v1 OpenAI 兼容桥接转发给 cdp/gemlatch/api/cmd（支持自动临时覆写 ~/.koharu/config.toml 并在结束时恢复）
manga-translator-cli --json pipeline run "D:\manga\ch01" --engine koharu --koharu-mode bridge --koharu-bridge-port 18787 --via cdp --cdp-site gemini --inpaint --preset chinese_png
# - agent 模式（--via agent）：保留 Koharu 原生 Placement 排版，由后台桥接守护进程将每页转为 Compact TSV/JSON 交由当前 AI Agent 翻译，完全复用 translate agent-submit / agent-next / agent-status / agent-abort 协议并在结束时自动恢复 ~/.koharu/config.toml
manga-translator-cli --json pipeline run "D:\manga\ch01" --engine koharu --via agent --inpaint --preset chinese_png
# - builtin 模式：不启动本地桥接、不修改 ~/.koharu/config.toml，直接走 Koharu 自身配置的 LLM 完成 detect/recognize/inpaint/translate 与导出
manga-translator-cli --json pipeline run "D:\manga\ch01" --engine koharu --via builtin --inpaint --preset chinese_png
# - external 模式：由 CLI 逐阶段外部编排 Koharu MCP（extract -> 单批 Compact TSV 外部翻译 -> edit 写回 -> inpaint -> export）
manga-translator-cli --json pipeline run "D:\manga\ch01" --engine koharu --koharu-mode external --koharu-mcp-url http://127.0.0.1:7878/mcp --via cdp --inpaint --preset chinese_png
# 也可使用独立伴生 CLI 直接操作 Koharu MCP：
cli-anything-koharu --json doctor
cli-anything-koharu --json project status

# 3d. 白底引导图回传引擎（--engine roundtrip，适配 Folirina MIT 算法，零 API 费用）
# - 全自动 CDP 模式：自动导出白底引导图 -> 经本机 Chrome CDP 上传至网页端 Gemini 并回收出图 -> SIFT+RANSAC 对齐并局部无损贴回原图
manga-translator-cli --json pipeline run "D:\manga\ch01" --engine roundtrip --via cdp --cdp-site gemini --preset chinese_png
# - 半自动手动模式：仅导出白底引导图与 prompt.txt，手动拖进 Gemini 网页端保存回传图后执行 roundtrip apply
manga-translator-cli --json pipeline run "D:\manga\ch01" --engine roundtrip --via manual
manga-translator-cli --json roundtrip export "D:\manga\ch01" --detector auto
manga-translator-cli --json roundtrip apply "D:\manga\ch01" --returned-dir "D:\manga\ch01\manga_translator_work\roundtrip\02_returned" --preset chinese_png

# 4. 查看与修改全部引擎参数（无需打开桌面端）
manga-translator-cli config list-params --section detector
manga-translator-cli config engine-set detector.detector koharu_layout_highres
manga-translator-cli config engine-set ocr.ocr hayai_ocr
manga-translator-cli config engine-set inpainter.inpainter lama_large

# 5. 单次运行直接覆盖引擎参数（一等参数 + 万能 --set）
manga-translator-cli --json pipeline run "D:\manga\ch01" --via agent \
  --detector default --ocr hayai_ocr --inpainter lama_large \
  --font-size-offset 2 --mask-dilation-offset 24 \
  --set detector.yolo_obb_conf=0.35

# 6. 本地 0 成本译后 QA 质检
manga-translator-cli --json --project "D:\manga\ch01\manga_translator_work\cli_project.json" text qa
```

## 模块化架构与扩展指南

项目采用严格分层的模块化架构（`agent-harness/cli_anything/manga_translator/`）：

- `contracts/`：核心协议与数据结构（`EngineBackend`、`TranslatorBackend`、`HealthStatus`、`EXPORT_PRESETS` 等）。
- `infra/`：持久化配置、项目存储、会话撤销/重做、术语表与运行日志等基础设施。
- `engines/`：视觉/OCR/修图/渲染引擎后端及注册表（`engines/registry.py`，默认注册 `mtu` 与 `koharu`）。
- `translators/`：翻译通道后端及注册表（`translators/registry.py`，支持 `agent`、`gemlatch`、`cdp`、`api`、`cmd`、`builtin`）。
- `pipeline/`：阶段编排、三路并发调度与本地译后 QA，仅通过协议与注册表解耦调用引擎与翻译器。
- `diagnostics/`、`ui/`、`cli/`：环境体检（`doctor`）、可视化配置编辑器（`config ui`）及拆分后的 Click 命令模块。

### 扩展自定义引擎或翻译器

1. **新增引擎后端（`EngineBackend`）**：在 `engines/<name>/` 中实现 `contracts.protocols.EngineBackend`（`extract`、`inpaint`、`render`、`check_health` 等方法），并在 `engines/registry.py` 中调用 `register_engine("<name>", factory, capabilities=...)` 注册；之后即可通过 `--engine <name>` 或 `config cli-set engine <name>` 使用，并自动出现在 `doctor` 体检与 `config ui` 选项中。
2. **新增翻译器** 在 CLI 命令加载前通过 `register_translator` 注册 `TranslatorBackend`，明确设置 `TranslatorCapabilities(supports_concurrent=True, name=...)` 以接入 MTU 并发路径。自定义串行、Agent 交互或桥接协议需要独立适配。

## 打包绿色便携版

```powershell
.\build_portable.ps1 -Format 7z
# 如需分卷上传 GitHub Release (<2GB):
.\build_portable.ps1 -Format 7z -SplitVolume 1900m
```

## 致谢与协议

本项目的图像检测、OCR、去字修图与离屏排版渲染核心抽离自 [hgmzhn/manga-translator-ui](https://github.com/hgmzhn/manga-translator-ui) 及 [zyddnys/manga-image-translator](https://github.com/zyddnys/manga-image-translator)，遵循 **GNU GPL-3.0** 协议开源（见 `LICENSE.txt`）。
