# -*- coding: utf-8 -*-
"""verify_build.py —— build 产物体检（整改计划 P1 第 2 步）

用法：python verify_build.py [产物路径]   # 缺省用 售前技术指南.build.html
对照：仓库根目录 index.html（现行书面）
"""
import os, re, sys, html

ROOT = os.path.dirname(os.path.abspath(__file__))
BOOK = os.path.join(os.path.dirname(ROOT), "index.html")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "售前技术指南.build.html")

new = open(OUT, encoding="utf-8").read()
old = open(BOOK, encoding="utf-8").read()
probs = []


def vis(t):
    t = re.sub(r"<script.*?</script>", "", t, flags=re.S)
    t = re.sub(r"<(style|svg).*?</\1>", "", t, flags=re.S)
    return re.sub(r"\s+", "", html.unescape(re.sub(r"<[^>]+>", "", t)))


def spans(s):
    hs = [(m.start(), m.group(1))
          for m in re.finditer(r"<h2 id='([^']*)'>(.*?)</h2>", s, re.S)]
    out = []
    for i, (start, title) in enumerate(hs):
        end = hs[i + 1][0] if i + 1 < len(hs) else len(s)
        next_h1 = re.search(r"<h1[ >]", s[start:end])
        if next_h1:
            end = start + next_h1.start()
        out.append((title, s[start:end]))
    return out


# 12 个 h1 = 书名与十一篇；118 个 h2 = 112 节与六个前置/工具单元。
n1, n2 = len(re.findall(r"<h1[ >]", new)), len(re.findall(r"<h2[ >]", new))
print("h1=%d h2=%d" % (n1, n2))
if n1 != 12: probs.append("h1 数 %d ≠ 12（书名 + 十一篇）" % n1)
if n2 != 118: probs.append("h2 数 %d ≠ 118（112 节 + 6 前置/工具单元）" % n2)
expected_order = [
    "第一篇人工智能基础篇", "第二篇机器学习篇", "第三篇深度学习篇", "第四篇大模型基础篇",
    "第五篇prompt-engineering-篇", "第六篇rag-检索增强篇", "第七篇模型优化篇-----大模型微调",
    "第八篇agent-工作流篇", "第二十篇手撕llm与训练底层篇", "第二十一篇强化学习与后训练篇",
    "第二十二篇agent动手篇",
]
actual_order = [x for x in re.findall(r"<h1 id='([^']+)'", new) if x in expected_order]
if actual_order != expected_order:
    probs.append("篇首顺序不符合十一篇核心主线")

# 2 TOC 锚点双向核对：所有 href 必须存在，编号 h2 必须都有目录入口。
ids = set(re.findall(r"id='([^']+)'", new))
bad_href = [h for h in re.findall(r"href='#([^']+)'", new) if h not in ids]
print("TOC href 失配:", len(bad_href))
if bad_href:
    probs.append("TOC href 失配 %d 个: %s" % (len(bad_href), bad_href[:5]))
h2s = re.findall(r"<h2 id='([^']+)'>(.*?)</h2>", new, re.S)
toc_start = new.index("<h2 id='目录'>")
toc_end = new.index("<h2 id='d0-guide'>")
toc_entries = dict(re.findall(r"<a href='#([^']+)'>(.*?)</a>", new[toc_start:toc_end], re.S))
for hid, raw in h2s:
    if hid != "目录" and (hid not in toc_entries or vis(raw) != vis(toc_entries[hid])):
        probs.append("目录标题与正文不一致: " + hid)
required_h2 = [hid for hid, raw in h2s if hid != "目录" and not hid.startswith("idx-")]
no_toc = [hid for hid in required_h2 if not re.search(r"href='#%s'" % re.escape(hid), new)]
print("无 TOC 指向的正文/前置 h2:", len(no_toc))
if no_toc:
    probs.append("正文或前置 h2 无 TOC 入口 %d 个: %s" % (len(no_toc), no_toc[:5]))

# 3 节级可见文本对账（ALLOW = md 已修正旧书面导出瑕疵的节，差异属有意改进）
ALLOW = {"114-云服务器产品篇": "旧书面残留反引号与双连字符，md 已修正"}
old_by_title = dict(spans(old))
diff = 0
for title, seg in spans(new):
    if not re.match(r"\d+-", title):
        continue
    if title not in old_by_title:
        probs.append("书面缺少节锚点: " + title)
        continue
    a, b = vis(seg), vis(old_by_title[title])
    if a != b and title not in ALLOW:
        diff += 1
        if diff <= 5:
            print("  差异节:", title, len(b), "→", len(a))
print("节级可见文本差异:", diff, "（白名单 %d 项）" % len(ALLOW))
if diff: probs.append("%d 节与书面文本不一致" % diff)

# 4 卫生（先剥 style/script，头部的 CSS 里有 /** focus mode */）
bare = len(re.findall(re.escape("**"), re.sub(r"<pre.*?</pre>|<code>.*?</code>|<style.*?</style>|<script.*?</script>",
                                              "", new, flags=re.S)))
print("pre/code 之外裸 **:", bare)
if bare: probs.append("裸 ** %d 处" % bare)
nolang = len(re.findall(r'<pre class="md-fences(?![^>]*lang="[^"]+")', new))
print("pre 缺 lang:", nolang)
if nolang: probs.append("pre 缺 lang %d" % nolang)
empty_bq = len(re.findall(r"<blockquote>\s*</blockquote>", new))
print("空 blockquote:", empty_bq)
if empty_bq: probs.append("空 blockquote %d" % empty_bq)

# 5 壳与图
if new.count("ui-v3-js") != 1: probs.append("ui-v3 脚本数 %d ≠ 1" % new.count("ui-v3-js"))
if new.count("presales_guide_reading") < 1: probs.append("阅读进度脚本丢失")
img_ext = len(re.findall(r'src="images/(?!formulas/)', new))
img_embed = len(re.findall(r'src="data:image/(?!svg\+xml)', new))
math_external = len(re.findall(r'<img class="md-math-img" src="images/formulas/', new))
math_embed = len(re.findall(r'<img class="md-math-img" src="data:image/svg\+xml;base64,', new))
expected_images = 0
for root, dirs, files in os.walk(os.path.join(ROOT, "md")):
    relative = os.path.relpath(root, os.path.join(ROOT, "md"))
    if relative.split(os.sep)[0] not in {str(i) for i in range(1, 12)} | {"目录", "篇首"}:
        continue
    if relative == "篇首":
        files = [name for name in files if name.split("_", 1)[0].isdigit() and int(name.split("_", 1)[0]) <= 11]
    if relative == "目录":
        files = [name for name in files if name in {"目录.md", "导读.md", "面试冲刺.md", "第一篇导读.md", "阅读工具.md"}]
    for name in files:
        if not name.endswith(".md"):
            continue
        text = open(os.path.join(root, name), encoding="utf-8").read()
        expected_images += len(re.findall(r'src=["\']images/', text))
        expected_images += len(re.findall(r'!\[[^\]]*\]\(images/', text))
print("外链图 %d / 内嵌图 %d / 公式矢量 %d（外链 %d）/ 正本期望 %d" % (img_ext, img_embed, math_external + math_embed, math_external, expected_images))
if math_external + math_embed != 55:
    probs.append("公式矢量 %d ≠ 55" % (math_external + math_embed))
if img_ext + img_embed != expected_images:
    probs.append("图片数 %d ≠ 正本期望 %d" % (img_ext + img_embed, expected_images))
if img_ext and img_embed:
    probs.append("图片半外链半内嵌（%d/%d）" % (img_ext, img_embed))

print("\n结论:", "通过" if not probs else "未通过 → " + "；".join(probs))
sys.exit(1 if probs else 0)
