# AI 技术与原理宝典

面向零基础售前 / 解决方案架构师的 AI 技术书，19 篇 + 附录，约 111 万字。
在线阅读（GitHub Pages）：https://essential1220.github.io/presales-tech-guide/

## 仓库结构

```
index.html          成书（GitHub Pages 入口）
images/             16 张图的源文件（书里以 images/ 相对路径引用）
source/
  md/               正文正本：179 节 + 目录 + 导读 + 附录 9 组
  shell/            书壳模板：head.html（样式 + 侧栏脚本）、tail.html（阅读进度/徽标/增强脚本）
  code/             书中代码块对应的可运行脚本
  images/           与根目录相同的图（供 source 内构建使用）
  build_html.py 等  构建与校验脚本
  BUILD.md          构建说明（md → build → 书面）
  *.md              整改计划、审查意见、进度记录
backups/
  desktop/          历史书面备份（.bak-*）
  build/            旧 build 产物备份
  md/               md 批量修改前的备份
```

## 本地重建

```bash
cd source
python build_html.py            # 产出 售前技术指南.build.html，图片走 images/ 外链
python build_html.py --embed    # 单文件版（图片内嵌，约 20MB）
python verify_build.py && python validate_book.py && python check_svg.py

# 发布：把 source/售前技术指南.build.html 覆盖到仓库根目录的 index.html
```

`build_html.py --write` 默认写回本机桌面书路径；在仓库里重建时请先改脚本顶部的 `BOOK`，或只用默认产出、手动覆盖 `index.html`。

## 说明

- 书里的数字均来自自跑实测；模型/价格/榜单类数据标注了核验时间，过期请以厂商官网为准。
- `backups/` 仅作历史留存，不参与在线阅读。
