# 成书构建说明（模板驱动）

正本链路：

```
md/**.md  +  shell/head.html  +  shell/tail.html
                 │
                 ▼
          build_html.py
                 │
                 ▼
   售前技术指南.build.html  ──(--write)──▶  C:\Users\Administrator\Desktop\售前技术指南.html
```

## 命令

```bash
python build_html.py            # 产出 build.html，图片走 images/ 外链（默认，约 2.7MB）
python build_html.py --embed    # 图片内嵌 base64（单文件分发用，约 20MB）
python build_html.py --write    # 接管书面，自动备份 售前技术指南.html.bak-legacy
```

构建后按顺序验证，三个都过再 `--write`：

```bash
python verify_build.py     # 结构 / TOC 锚点 / 节级文本 / 图 / 脚本
python validate_book.py    # 内容完整性、重复、段数
python check_svg.py        # SVG 与图注
```

## 三条规矩

1. **改 UI 只改模板**：`shell/head.html`（CSS + `ui-v3-js`）与 `shell/tail.html`（阅读进度 / 徽标 / `read-enhance`）。书面是产物，直接改会在下次构建时丢失。
2. **图片跟着书走**：默认外链，书在 `Desktop/`，图在 `Desktop/images/`；只拷 HTML 会丢图。要单文件分发就用 `--embed`。
3. **`push_md.py` 是逐节补丁工具**，会用书面里的壳。用它改过内容后，跑一次 `build_html.py` 对齐；构建时会检测"书面壳"与模板不一致并提示。

## 目录约定

| 路径 | 作用 |
| --- | --- |
| `md/目录/目录.md` | 目录（TOC） |
| `md/目录/导读.md` | "怎么读这本书" + 第一篇导读 |
| `md/目录/附录导读.md` | 附录 h1 + 引言 |
| `md/<篇号>/<节号>.md` | 正文 179 节 |
| `md/<题组>/<题组>.md` | 附录 9 个题组（idx-1..9） |
| `shell/head.html` | 书面开头到 `<div id='write'>` |
| `shell/tail.html` | 尾部脚本到 `</body></html>` |
| `images/` | 16 张图的源文件（仓库与桌面各一份） |
