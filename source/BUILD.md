# 成书构建说明

主书为第一至十一篇，共 112 个编号小节。第十二至二十二篇及旧附录保留源稿，但不进入成书、目录或搜索。内容取舍以已确认的核心学习范围为准，不通过删除失败测试来代替验证。

## 构建与检查

在本目录运行：

```bash
python -B build_html.py --write
python -B verify_build.py
python -B validate_book.py
python -B check_svg.py
python -B check_md2.py
python -B check_browser.py
python -B -m unittest discover -p 'test_*.py'
```

`build_html.py` 从十一篇篇首与正文标题生成目录，生成 `售前技术指南.build.html`；`--write` 同步仓库根目录 `index.html`，不提交或推送。`--embed` 可生成内嵌图片版。正式发布另需浏览器验证。

构建时使用本机 Edge、Chrome、Chromium 或 Playwright 自带浏览器，把块公式预渲染为独立的 SVG 文件并保留原始 TeX、MathJax 3.2.2 与 Apache-2.0 许可证；正式 HTML 不再加载 MathJax 运行时，公式仍可离线显示。可用 `PLAYWRIGHT_BROWSER_EXECUTABLE` 指定浏览器路径。`--embed` 会把正文插图与公式 SVG 一并内嵌。固定资源为 `shell/mathjax-3.2.2-tex-svg-full.js`，许可证为 `shell/mathjax-LICENSE.txt`；前者 SHA-256 为 `a4354ff94fd868aea0cc6eaaa79a57fda0588646fc46ee3700a349ee0a11cbe6`。更新资源后须重新核对来源、许可、块公式往返及离线浏览器结果。

## 正本与范围

| 路径 | 职责 |
| --- | --- |
| `md/1/` 至 `md/11/` | 112 节核心正文 |
| `md/篇首/01_*.md` 至 `11_*.md` | 十一篇篇首；旧锚点保留用于引用 |
| `md/目录/目录.md` | 构建时从实际标题生成，不手工维护重复标题 |
| `md/目录/导读.md` | 学习主线与公开课入口 |
| `md/目录/面试冲刺.md` | 文件名保留，内容已改为概念速查 |
| `md/目录/阅读工具.md` | 环境、诊断与术语 |
| `md/INDEX.md` | 从构建产物生成的清单，不替代内容验收 |
| `shell/head.html`、`shell/tail.html` | 样式与阅读交互模板 |
| `code/` | 对应正文链接的脚本；历史文件名不代表当前节号 |
| `md/12/` 至 `md/22/`、旧题组 | 保留资料，不在当前主书中发布 |

## 修改约束

修改正文应编辑 Markdown，不直接编辑成书。保留当前核心正文的锚点和原图；代码与命令按教学需要保留完整内容，长实现通过配套文件链接提供。中文采用 UTF-8。来源写入对应章节，区分原论文、官方接口与教学假设；不把配置预览、离线测试或历史记录写成真实模型训练结果。

构建检查分别覆盖结构、目录标题、内部链接、正文一致性与图形语法。数值测试只证明各自契约，浏览器测试只证明已走过的交互；它们都不替代逐节主审、来源核对或真实训练验收。
