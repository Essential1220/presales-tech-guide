# 大模型与 Agent：原理与实现

十一篇、112 节的核心教材，从预测与神经网络到语言模型、RAG、微调、强化学习和 Agent 实现。评估、成本、消息 API、权限及恢复在相应机制中讲解，不另设云厂商、产品综述、行业方案或售前篇。

在线阅读：[GitHub Pages](https://essential1220.github.io/presales-tech-guide/)

## 先读哪里

- 第一至八篇建立基础，第九篇从零实现语言模型，第十篇强化学习与后训练，第十一篇 Agent 动手。
- 第十二至二十二篇及旧题组退出主书，源稿保留，不进入成书目录与搜索。
- 开篇提供学习导航和概念速查；侧栏「概念速查」或 `Alt+S` 可直接定位。

正文使用原创讲解、参考改写与独立实验，来源链接在相关章节。模型、价格、榜单与版本信息按标注时点阅读，落地前需复核；未重跑的旧记录不作为本次实测。

## 仓库结构

```text
index.html          成书与 GitHub Pages 入口，由构建生成
images/             插图资源
source/
  md/               正文正本、篇首、目录与附录
  shell/            书壳模板
  code/             配套脚本与实验
  images/           构建用图片副本
  build_html.py     Markdown → HTML
  verify_build.py   成书结构与目录校验
  validate_book.py  内容、锚点与禁语校验
  check_svg.py      SVG 与图注校验
  check_md2.py      Markdown 与成书保真校验
```

修改正文请编辑 `source/md/`，不要直接修改生成的 `index.html`。

## 配套代码怎么找

正文不内嵌长代码，按章节链接进入脚本。在仓库根目录用 `python` 加下表路径运行：

| 节号 | 脚本 | 内容与依赖 |
| --- | --- | --- |
| 1.3 | [分类与回归](source/code/1/1.3_classification_regression.py) | softmax、阈值与连续值分档；NumPy，不训练 |
| 1.6 | [分类指标](source/code/1/1.6_classification_metrics.py) | ROC-AUC、同分处理、合成交易阈值；NumPy，scikit-learn 可选 |
| 1.7 | [回归指标](source/code/1/1.7_regression_metrics.py) | 五点手算与合成房价的线性回归/均值基线；NumPy |
| 1.8 | [排序指标](source/code/1/1.8_ranking_metrics.py) | 同样命中数，不同位置的 NDCG；NumPy |
| 1.9 | [统计算例](source/code/1/1.9_statistics.py) | 单比例区间、独立与配对检验、多重比较、同池 Lift；仅标准库 |
| 1.9 | [比较变体](source/code/1/1.9_comparison_variants.py) | 差值减半、比较次数减少、同池头部命中减半；仅标准库 |
| 11.7 | [检查点与幂等恢复](source/code/11/11.7_checkpoint_retry.py) | 本地 SQLite 故障注入，比较同键与换键重试；仅标准库 |

以上示例不下载数据、不需要 API 密钥。其余旧脚本按需查阅，旧文件名前缀不代表现行节号；第九至十一篇现有示例也可按正文进入 `source/code/fde/`。代码路线以引用文档和官方实现为主，轻量教学脚本用于解释机制；代表性回归实际运行，耗时较长的完整训练、扫描和历史脚本不逐一执行，也不把未运行结果写成本次实测。

## 在 Codespaces 运行

点击正文代码旁的「Codespaces 仓库入口」创建环境。环境会自动安装 NumPy、scikit-learn、CPU PyTorch、Playwright 和 pytest；TRL、Transformers 等训练专用依赖仍按章节另行安装。

在仓库根目录运行脚本，例如：

```bash
python -B source/code/11/agent_loop.py
```

重建和浏览器检查：

```bash
cd source
python build_html.py --write
python check_browser.py
```

构建优先使用本机 Edge、Chrome 或 Chromium；Codespaces 使用 Playwright 安装的 Chromium。

## 本地重建与校验

```bash
cd source
python -m unittest discover -p 'test_*.py'
python build_html.py --write
python verify_build.py
python validate_book.py
python check_svg.py
python check_md2.py
```

`--write` 同时更新仓库根目录 `index.html`；只构建预览时省略该参数。发布前另行检查浏览器中的目录、跳转、搜索及插图显示。
