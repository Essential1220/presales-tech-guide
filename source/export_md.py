"""全书导出成 md：一节一个文件，放在 md/ 下；同时出一张保真度报告。
安全的取文本方式：CodeMirror 行里只剥掉 span 这一种包裹标签，其他 <xxx> 一律当正文文字保留
（旧版把 <knowledge> 这种提示词标签当 HTML 吃了，丢了 4000 多字）。
用法：python export_md.py
"""
import os, re, sys, html

BOOK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "index.html")
OUT = "md"
src = open("sec_md.py", encoding="utf-8").read().replace("main()\n", "", 1)
g = {}
exec(src, g)

WRAP = re.compile(r"</?span[^>]*>", re.I)          # 只剥 span：CM 的包裹层就是 span


def cm_lines(inner):
    out = []
    for l in re.findall(r'<pre class="\s*CodeMirror-line\s*"[^>]*>(.*?)</pre>', inner, re.S):
        t = WRAP.sub("", l)
        t = t.replace("&nbsp;", " ")
        out.append(html.unescape(t))
    return out


def blocks_safe(s):
    """逻辑块：{start,end,lang,code,kind}，code 用不丢文字的方式取。"""
    toks = [(m.start(), m.end(), 1) for m in re.finditer(r'<pre(?: class="[^"]*")?[^>]*>', s)]
    toks += [(m.start(), m.end(), -1) for m in re.finditer(r"</pre>", s)]
    toks.sort()
    res, stack = [], []
    for st, en, d in toks:
        if d > 0:
            stack.append((st, en))
        else:
            if not stack:
                continue
            ost, oen = stack.pop()
            if stack:
                continue
            otag = s[ost:oen]
            lang = (re.search(r'lang="([^"]*)"', otag) or [None, ""])[1]
            inner = s[oen:st]
            ls = cm_lines(inner)
            if ls:
                code = "\n".join(ls)
                kind = "codemirror"
            else:
                code = html.unescape(inner.replace("&nbsp;", " "))
                kind = "fence"
            res.append({"start": ost, "end": en, "lang": lang or "(未标)",
                        "code": code, "kind": kind})
    return res


def html_to_md_fixed(seg):
    """用安全取码方式重做一次导出：先把 CM 块换成等价 fence，再交给 sec_md 的导出。"""
    return g["html_to_md"](seg)


def main():
    s = open(BOOK, encoding="utf-8").read()
    hs = [(m.start(), re.sub(r"<[^>]+>", "", m.group(2)).strip())
          for m in re.finditer(r"<h2 id='([^']*)'>(.*?)</h2>", s, re.S)] + [(len(s), None)]
    os.makedirs(OUT, exist_ok=True)
    rows, total_md, total_html = [], 0, 0
    for i in range(len(hs) - 1):
        if not hs[i][1]:
            continue
        if hs[i][1].startswith("怎么读这本书："):
            key = "导读"
        elif hs[i][1].startswith("面试冲刺速记卡"):
            key = "速记"
        elif hs[i][1].startswith("面试"):
            key = "冲刺"
        elif hs[i][1].startswith("阅读工具与术语速查"):
            key = "工具"
        elif hs[i][1].startswith("内容来源与边界"):
            key = "来源"
        else:
            key = hs[i][1].split(" ")[0]
        end = hs[i + 1][0]
        appendix = s.find("<h1 id='附录高频题索引'>", hs[i][0], end)
        if appendix >= 0:
            end = appendix
        tail = s.find("<script type='text/javascript'>", hs[i][0], end)
        if tail >= 0:
            end = tail
        if key == "来源":
            first_chapter = s.find("<h1 id='第一篇人工智能基础篇'>", hs[i][0], end)
            if first_chapter >= 0:
                end = first_chapter
        seg = s[hs[i][0]:end]
        # 把 CM 块就地换成等价 fence（只用于导出，不写回书）
        def swap(mseg):
            out, pos = [], 0
            for b in blocks_safe(mseg):
                a, e = b["start"], b["end"]
                out.append(mseg[pos:a])
                esc = b["code"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                out.append('<pre class="md-fences md-end-block" spellcheck="false" lang="%s">%s</pre>'
                           % (b["lang"] if b["lang"] != "(未标)" else "text", esc.rstrip("\n")))
                pos = e
            out.append(mseg[pos:])
            return "".join(out)
        seg2 = swap(seg)
        md = html_to_md_fixed(seg2)
        if key == "来源":
            fn = os.path.join(OUT, "目录", "来源与边界.md")
        elif key == "冲刺":
            fn = os.path.join(OUT, "目录", "面试冲刺.md")
        elif key == "速记":
            fn = os.path.join(OUT, "目录", "面试冲刺-速记卡.md")
        elif key == "工具":
            fn = os.path.join(OUT, "目录", "阅读工具.md")
        elif key == "导读":
            fn = os.path.join(OUT, "目录", "导读.md")
        else:
            d = os.path.join(OUT, key.split(".")[0])
            fn = os.path.join(d, key + ".md")
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        open(fn, "w", encoding="utf-8").write(md)
        total_md += len(md); total_html += len(seg)
        rows.append((key, len(seg), len(md), seg.count("<svg"), blocks_count(seg)))
    first_start = s.find("<h1 id='第一篇人工智能基础篇'>")
    first_end = s.find("<h2 id='11-人工智能的发展历程'>", first_start)
    if first_start < 0 or first_end < 0:
        sys.exit("未找到第一篇导读边界")
    first_path = os.path.join(OUT, "目录", "第一篇导读.md")
    os.makedirs(os.path.dirname(first_path), exist_ok=True)
    open(first_path, "w", encoding="utf-8").write(html_to_md_fixed(s[first_start:first_end]))
    print("导出 %d 节到 %s/（按篇分目录）" % (len(rows), OUT))
    print("HTML 合计 %d 字 → md 合计 %d 字（省 %d%%）" % (
        total_html, total_md, 100 - round(100 * total_md / total_html)))
    with open(os.path.join(OUT, "INDEX.md"), "w", encoding="utf-8") as f:
        f.write("# 全书 md 导出清单\n\n")
        f.write("| 节 | HTML 字 | md 字 | 图 | 代码块 |\n| --- | --- | --- | --- | --- |\n")
        for k, h, m, sv, nb in rows:
            f.write("| %s | %d | %d | %d | %d |\n" % (k, h, m, sv, nb))


def blocks_count(seg):
    return len([b for b in blocks_safe(seg) if b["lang"] not in ("txt", "text")])


main()
