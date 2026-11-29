"""md 保真校验 v2：按"散文去标签、代码保留原文"的方式取可见文字，两边同一口径。
用法：python check_md2.py          # 汇总
     python check_md2.py 1.4       # 看某节首个差异
"""
import os, re, sys, html

BOOK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "index.html")
src = open("sec_md.py", encoding="utf-8").read().replace("main()\n", "", 1)
g = {}
exec(src, g)
em = open("export_md.py", encoding="utf-8").read().split("def main()")[0]
e = {"__file__": os.path.abspath("export_md.py")}
exec(em, e)

s = open(BOOK, encoding="utf-8").read()
hs = [(m.start(), re.sub(r"<[^>]+>", "", m.group(2)).strip(), m.group(1))
      for m in re.finditer(r"<h2 id='([^']*)'>(.*?)</h2>", s, re.S)] + [(len(s), None, None)]
SVG = re.compile(r"<svg.*?</svg>", re.S)
CODEOPEN = re.compile(r'<pre class="md-fences[^"]*"[^>]*>')


def prose_only(seg):
    seg = re.sub(r"<style.*?</style>", " ", seg, flags=re.S)
    seg = re.sub(r'<p class="md-math-block".*?</p>', " ", seg, flags=re.S)
    seg = SVG.sub(lambda m: re.sub(r"<[^>]+>", " ", m.group(0)), seg)
    seg = re.sub(r"<[^>]+>", " ", seg).replace("&nbsp;", " ")
    return html.unescape(seg)


def text_of(seg, is_original):
    """散文去标签 + 代码原文，拼成一条可比对的文本。"""
    if is_original:
        parts, pos = [], 0
        for b in e["blocks_safe"](seg):
            parts.append(prose_only(seg[pos:b["start"]]))
            parts.append(b["code"])
            pos = b["end"]
        parts.append(prose_only(seg[pos:]))
    else:
        parts, pos = [], 0
        for m in CODEOPEN.finditer(seg):
            parts.append(prose_only(seg[pos:m.start()]))
            end = seg.find("</pre>", m.end())
            parts.append(html.unescape(seg[m.end():end].replace("&nbsp;", " ")))
            pos = end + 6
        parts.append(prose_only(seg[pos:]))
    return re.sub(r"[\s\u3000]+", "", "".join(parts))


bad, miss = [], []
for i in range(len(hs) - 1):
    if not hs[i][1]:
        continue
    front = g["FRONT_SECTIONS"].get(hs[i][2])
    key = front[0] if front else hs[i][1].split(" ")[0]
    end = g["section_end"](s, hs[i][0], hs[i + 1][0])
    seg = s[hs[i][0]:end]
    if front:
        candidates = (os.path.join("md", *front[1]),)
    else:
        candidates = (os.path.join("md", key.split(".")[0], key + ".md"),
                      os.path.join("md", key + ".md"))
    fn = next((c for c in candidates if os.path.exists(c)), None)
    if not fn:
        miss.append(key); continue
    md = open(fn, encoding="utf-8").read()
    A, B = text_of(seg, True), text_of(g["md_to_html"](md), False)
    if A != B:
        j = next((k for k in range(min(len(A), len(B))) if A[k] != B[k]), min(len(A), len(B)))
        bad.append((key, len(A), len(B), j, A[max(0, j - 46):j + 46], B[max(0, j - 46):j + 46]))

first_start = s.find("<h1 id='第一篇人工智能基础篇'>")
first_h2 = re.compile(r"<h2\b").search(s, first_start) if first_start >= 0 else None
first_end = first_h2.start() if first_h2 else -1
first_path = os.path.join("md", "目录", "第一篇导读.md")
if first_start < 0 or first_end < 0 or not os.path.exists(first_path):
    print("第一篇导读边界或 Markdown 文件缺失")
    sys.exit(1)
first_a = text_of(s[s.find("</h1>", first_start) + 5:first_end], True)
first_b = text_of(g["md_to_html"](open(first_path, encoding="utf-8").read()), False)
if first_a != first_b:
    print("第一篇导读与 Markdown 不一致")
    sys.exit(1)

if len(sys.argv) > 1 and sys.argv[1] == "--list":
    print("不一致节号：", " ".join(r[0] for r in bad))
elif len(sys.argv) > 1:
    hit = [r for r in bad if r[0] == sys.argv[1]]
    if not hit:
        print("%s 一致 ✅" % sys.argv[1])
    for k, la, lb, j, ta, tb in hit:
        print("%s 原%d 回%d 差异@%d\n  原:%s\n  回:%s" % (k, la, lb, j, ta, tb))
else:
    print("全书 %d 节｜一致 %d｜不一致 %d｜缺文件 %d" % (
        len(hs) - 1, len(hs) - 1 - len(bad) - len(miss), len(bad), len(miss)))
    if miss:
        print("缺文件：", miss[:12])
    for k, la, lb, j, ta, tb in bad[:12]:
        print("\n%s 原%d 回%d 差%+d @%d\n  原:%s\n  回:%s" % (k, la, lb, lb - la, j, ta, tb))

sys.exit(1 if bad or miss else 0)
