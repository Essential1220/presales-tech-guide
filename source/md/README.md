# md 工作副本使用说明（2026-11-24）

> 成书与模板（`shell/head.html`、`shell/tail.html`）见 `BUILD.md`；`index.html` 是产物，改 UI 请改模板。

目录结构：`md/<篇号>/<节号>.md`，例如 `md/2/2.6.md`。正文有 171 节，附录有 9 组题目索引；另有目录、导读、面试路线、速记卡、来源与边界、阅读工具六个独立单元，合计 186 个带 `h2` 的内容单元。

`md/INDEX.md` 是唯一章节清单：每节的 HTML 字数、md 字数、图数、代码块数。正文已去代码化，新内容的代码块数应为 0；可选脚本放 `source/code/`，不进入在线阅读。

## 常用命令

```bash
python export_md.py             # 书 → md（会覆盖 md 改动，慎跑）
python check_md2.py             # md 与成书可见文本保真
python push_md.py 2.6           # dry-run
python push_md.py 2.6 --write   # 写回 index.html，不额外生成整书备份
python push_md.py 附录 --write  # 更新附录标题与九组题目索引
python validate_book.py         # 标签、锚点、禁语与结构检查
```

## md 里用到的写法

| 写法 | 转成 |
| --- | --- |
| `## 1.6 标题 {#原id}` | `<h2 id='原id'>标题</h2>` |
| `### 小节 {#id}` / `#### 照实说` | `<h3>` / `<h4>` |
| 普通一行 | 一个 `<p>`（一行就是一段，不要跨行折行） |
| `**词**` / `` `码` `` | `<strong>` / `<code>` |
| `- 项` / `1. 项` | `<ul><li>` / `<ol><li>` |
| 竖线表格 | `<figure><table>…` |
| `:::core` / `:::why` | `<blockquote class="bq-core">` / `bq-why` |
| `<figure>` `<svg>` | 原样透传 |
| `---` | `<hr />` |

## 硬规矩

1. **别动 `{#id}`**：目录、跳转和复现锚点全靠它。
2. **正文不写 fenced code block**：Python、Bash、JSON、YAML、SQL、命令、配置和运行输出都不进正文；公式、手算、表格和 SVG 保留。
3. **一行一段**：想把两段合成一行会变成同一段。
4. 表格单元格里的 `|` 写成 `&#124;`。
5. 每节末尾保留 `---`。
6. 改完先 dry-run，再跑 `check_md2.py` 与 `validate_book.py`。
7. 篇末文件可能带下一篇 h1 和导读；修改时保留边界。`19.8` 后还有阅读工具与附录，不能覆盖。
8. 参考第三方资料只写来源名称和原创摘要，不转载原文；重写章节保留节首“来源说明”。

## 前置与工具文件

- `目录/导读.md`：依赖图和两条路线；更新用 `push_md.py 导读 --write`。
- `目录/面试冲刺.md`：两周/一个月一页日程；更新用 `push_md.py 冲刺 --write`。
- `目录/面试冲刺-速记卡.md`：判断、口述稿和追问；更新用 `push_md.py 速记 --write`。
- `目录/第一篇导读.md`：第一篇 h1 与导读；更新用 `push_md.py 第一篇 --write`。
- `目录/阅读工具.md`：环境、排错、量级和术语；更新用 `push_md.py 工具 --write`。
- `目录/附录导读.md`：附录边界；更新附录用 `push_md.py 附录 --write`。
