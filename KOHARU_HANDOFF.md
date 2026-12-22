# Koharu External 文本翻译验收

本流程校验 CDP 批处理、Koharu 写回与成品渲染。按 6352512 回滚后的能力验收，不要求跨引擎编辑。Gemini 生图属于单独的 Roundtrip 流程。

## 运行
在能访问本机服务的 PowerShell 中，确认 Koharu MCP 7878 可用、调试浏览器 9333 已登录 Gemini。脚本会从 D:\manga\Normal 选择至少六张图片的目录，复制到独立临时目录，向 Gemini 发送提取的文字。不要提交副本、日志或登录信息。

```powershell
Set-Location -LiteralPath 'D:\manga-translator-cli'
& 'D:\Anaconda\envs\manga-env\python.exe' -B .\verify_koharu_book.py
```

## 判定
- 记录脚本打印的副本路径。确认图片目录对应完整章节，原目录不写入。
- 固定 --engine koharu --via cdp --cdp-site gemini --koharu-mode external --batch-pages 5。按实际有待译内容的页面分批，8 个有效页应为 5+3。少于 6 个有效页无法证明跨批，需换章节。
- 核对写入区域数、请求和重试次数、渲染成功数、PNG 文件名和可解码性。输出改名会导致验收失败，应核实映射。
- PASS 只代表结构校验通过，译文语义和排版质量仍需单独检查。失败时只报告阶段、脱敏错误和统计。
