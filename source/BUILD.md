# 成书构建说明（模板驱动）

正本链路：

```
md/**.md  +  shell/head.html  +  shell/tail.html
                 │
                 ▼
          build_html.py
                 │
                 ▼
   售前技术指南.build.html ──复制──▶ 仓库根目录 index.html
```

## 命令

```bash
python build_html.py && \
python validate_book.py 售前技术指南.build.html && \
python check_svg.py && \
cp 售前技术指南.build.html ../index.html && \
python verify_build.py && \
python check_md2.py
```

`build_html.py --write` 仍保留桌面书面模式，并会自动生成 `.bak-legacy`；日常维护 GitHub Pages 时不需要用它。单文件分发单独执行 `python build_html.py --embed`，缺图会直接失败，不再读取桌面目录。

## 三条规矩

1. **改 UI 只改模板**：`shell/head.html`（CSS + 侧栏脚本）与 `shell/tail.html`（阅读进度 / 徽标 / `read-enhance`）。`index.html` 是产物，直接改会在下次构建时丢失。
2. **来源边界写进正文**：`md/目录/来源与边界.md` 是固定前置单元；参考第三方资料时只写链接和原创摘要，不转载原文。
3. **锚点与编号不动**：目录、跳转、复现都依赖 `{#id}`。新增节先更新 `md/目录/目录.md`，再更新 `md/INDEX.md`。
4. **正文不内嵌代码**：公式、手算、选型表和 SVG 保留；Python、Bash、JSON、YAML、SQL、命令、配置和运行输出不进正文，可选脚本放 `source/code/`。

## 目录约定

| 路径 | 作用 |
| --- | --- |
| `md/目录/目录.md` | 目录（TOC） |
| `md/目录/导读.md` | 阅读路线与环境说明 |
| `md/目录/第一篇导读.md` | 第一篇 h1 与篇导读 |
| `md/目录/面试冲刺.md` | 两周冲刺与一个月稳妥的一页日程 |
| `md/目录/面试冲刺-速记卡.md` | 16 句判断、口述稿与追问题库 |
| `md/目录/来源与边界.md` | 来源分层与 19 篇定位 |
| `md/目录/阅读工具.md` | 环境、排错、量级与术语速查 |
| `md/目录/附录导读.md` | 附录 h1 + 引言 |
| `md/<篇号>/<节号>.md` | 正文 171 节；全书共 186 个 h2 单元 |
| `md/<题组>/<题组>.md` | 附录 9 个题组（idx-1..9） |
| `shell/head.html` | 书面开头到 `<div id='write'>` |
| `shell/tail.html` | 尾部脚本到 `</body></html>` |
| `images/` | 16 张图的源文件（仓库与桌面各一份） |
