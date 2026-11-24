# -*- coding: utf-8 -*-
"""verify_build.py —— build 产物体检（整改计划 P1 第 2 步）

用法：python verify_build.py [产物路径]   # 缺省用 售前技术指南.build.html
对照：C:\\Users\\Administrator\\Desktop\\售前技术指南.html（现行书面）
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
    hs = [(m.start(), re.sub(r"<[^>]+>", "", m.group(2)).strip())
          for m in re.finditer(r"<h2 id='([^']*)'>(.*?)</h2>", s, re.S)]
    return [(hs[i][1], s[hs[i][0]:(hs[i + 1][0] if i + 1 < len(hs) else len(s))]) for i in range(len(hs))]


# 1 结构（186 = 目录/导读/面试路线/速记卡/来源边界/阅读工具 6 + 编号节 171 + 附录 9 组）
n1, n2 = len(re.findall(r"<h1[ >]", new)), len(re.findall(r"<h2[ >]", new))
print("h1=%d h2=%d" % (n1, n2))
if n1 != 21: probs.append("h1 数 %d ≠ 21" % n1)
if n2 != 186: probs.append("h2 数 %d ≠ 186" % n2)

# 2 TOC 锚点双向核对：所有 href 必须存在，编号 h2 必须都有目录入口。
ids = set(re.findall(r"id='([^']+)'", new))
bad_href = [h for h in re.findall(r"href='#([^']+)'", new) if h not in ids]
print("TOC href 失配:", len(bad_href))
if bad_href:
    probs.append("TOC href 失配 %d 个: %s" % (len(bad_href), bad_href[:5]))
h2s = re.findall(r"<h2 id='([^']+)'>(.*?)</h2>", new, re.S)
required_h2 = [hid for hid, raw in h2s if hid != "目录" and not hid.startswith("idx-")]
no_toc = [hid for hid in required_h2 if not re.search(r"href='#%s'" % re.escape(hid), new)]
print("无 TOC 指向的正文/前置 h2:", len(no_toc))
if no_toc:
    probs.append("正文或前置 h2 无 TOC 入口 %d 个: %s" % (len(no_toc), no_toc[:5]))

# 3 节级可见文本对账（ALLOW = md 已修正旧书面导出瑕疵的节，差异属有意改进）
ALLOW = {"11.4 云服务器产品篇": "旧书面残留反引号与双连字符，md 已修正"}
old_by_title = dict(spans(old))
diff = 0
for title, seg in spans(new):
    m = re.match(r"(\d+\.\d+)", title)
    if not m or title not in old_by_title:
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
img_ext = len(re.findall(r'src="images/', new))
img_embed = len(re.findall(r'src="data:image/', new))
expected_images = 0
for root, dirs, files in os.walk(os.path.join(ROOT, "md")):
    for name in files:
        if not name.endswith(".md"):
            continue
        text = open(os.path.join(root, name), encoding="utf-8").read()
        expected_images += len(re.findall(r'src=["\']images/', text))
        expected_images += len(re.findall(r'!\[[^\]]*\]\(images/', text))
print("外链图 %d / 内嵌图 %d / 正本期望 %d" % (img_ext, img_embed, expected_images))
if img_ext + img_embed != expected_images:
    probs.append("图片数 %d ≠ 正本期望 %d" % (img_ext + img_embed, expected_images))
if img_ext and img_embed:
    probs.append("图片半外链半内嵌（%d/%d）" % (img_ext, img_embed))

print("\n结论:", "通过" if not probs else "未通过 → " + "；".join(probs))
sys.exit(1 if probs else 0)
