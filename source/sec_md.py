"""节级 html <-> markdown 双向转换（只覆盖本书实际用到的标记）。
导出：python sec_md.py dump 1.9      → 打印该节的 md（供阅读/改写）
回写：python sec_md.py write 1.9 x.md → 把 md 转成 HTML 片段（打印，不写书）
往返自检：python sec_md.py check 1.6 1.7 1.8   → 导出的 md 再转回来，与原节比对
"""
import os, re, sys, html

BOOK = os.path.abspath(os.path.join("..", "index.html"))
FRONT_SECTIONS = {
    "d0-guide": ("导读", ("目录", "导读.md")),
    "d0-sprint": ("冲刺", ("目录", "面试冲刺.md")),
    "d0-search-planning": ("基础一", ("篇首", "00_经典AI基础.md")),
    "d0-knowledge-reasoning": ("基础二", ("篇首", "00_知识推理基础.md")),
    "d0-tools": ("工具", ("目录", "阅读工具.md")),
}

def section_end(s, start, end):
    """Keep chapter headings and the book footer outside an h2 section."""
    boundary = re.search(r"<h1[ >]|<script\b|<p>&nbsp;</p>", s[start:end])
    return start + boundary.start() if boundary else end


def sections(s):
    hs = [(m.start(), re.sub(r"<[^>]+>", "", m.group(2)).strip(), m.group(1))
          for m in re.finditer(r"<h2 id='([^']*)'>(.*?)</h2>", s, re.S)] + [(len(s), None, None)]
    out = {}
    for i in range(len(hs) - 1):
        if hs[i][1]:
            front = FRONT_SECTIONS.get(hs[i][2])
            key = front[0] if front else hs[i][1].split(" ")[0]
            out[key] = (hs[i][0], section_end(s, hs[i][0], hs[i + 1][0]))
    return out

# ───────────────────────── HTML → MD ─────────────────────────
def inline_h2m(t):
    if t.strip().startswith("$$") and t.strip().endswith("$$"):
        return html.unescape(t).strip()
    t = re.sub(r"<strong>\s*<span>(.*?)</span>\s*</strong>", r"**\1**", t, flags=re.S)
    t = re.sub(r"<strong>(.*?)</strong>", r"**\1**", t, flags=re.S)
    t = re.sub(r"<code>(.*?)</code>", lambda m: "`" + html.unescape(m.group(1)) + "`", t, flags=re.S)
    t = re.sub(r"<br\s*/>", " <br /> ", t)
    t = re.sub(r"</?span>", "", t)
    t = re.sub(r"<a href=\"([^\"]*)\"[^>]*>(.*?)</a>", r"[\2](\1)", t, flags=re.S)
    return t.strip()

def table_h2m(seg):
    head = [inline_h2m(re.sub(r"<[^>]+>", "", th)) for th in re.findall(r"<th>(.*?)</th>", seg, re.S)]
    rows = []
    for tr in re.findall(r"<tr>(.*?)</tr>", re.search(r"<tbody>(.*?)</tbody>", seg, re.S).group(1), re.S):
        rows.append([inline_h2m(td) for td in re.findall(r"<td>(.*?)</td>", tr, re.S)])
    if not head:
        head = [""] * len(rows[0])
    # 单元格里的 | 会撑坏表格，转成 &#124;（回转时再变回 |）
    def cell(c):
        return c.replace("|", "&#124;").replace("\n", " ")
    out = ["| " + " | ".join(cell(c) for c in head) + " |",
           "| " + " | ".join("---" for _ in head) + " |"]
    for r in rows:
        out.append("| " + " | ".join(cell(c) for c in r) + " |")
    return "\n".join(out)

def html_to_md(seg):
    # 块级标签后面补换行：导出工具产出的 HTML 常常两个标题挤在同一行（2.2 就是这样）
    seg = re.sub(r"(</h[234]>|</p>|</li>|</ul>|</ol>|</figure>|</blockquote>|<hr />)", r"\1\n", seg)
    seg = re.sub(r"<h2 id='([^']*)'>(.*?)</h2>",
                 lambda m: "## %s {#%s}\n" % (inline_h2m(m.group(2)), m.group(1)), seg, count=1)
    # Nested lists stay as HTML because the Markdown list renderer is flat.
    if re.search(r"<(?:ul|ol)>(?:(?!</?(?:ul|ol)>).)*<(?:ul|ol)>", seg, re.S):
        return seg.strip() + "\n"
    parts, buf = [], []
    # 先把 pre / figure(svg) / figure(table) / blockquote 切出来当整块处理
    token = re.compile(r"(<pre.*?</pre>|<figure>\s*<svg.*?</svg>\s*</figure>|<figure>\s*<table.*?</table>\s*</figure>|<blockquote[^>]*>.*?</blockquote>|<hr />)", re.S)
    pos = 0
    for m in token.finditer(seg):
        buf.append(seg[pos:m.start()]); parts.append(("txt", "".join(buf))); buf = []
        k = m.group(1)
        if k.startswith("<pre"):
            if "cm-" in k:      # 旧导出带的语法高亮：整块原样透传，转回来不丢颜色
                parts.append(("raw", k))
            else:
                lm = re.search(r'lang="([^"]+)"', k)
                lang = lm.group(1) if lm else "text"
                inner = k[k.index(">") + 1:k.rindex("</pre>")]
                if "<span" in inner or "<div" in inner:
                    parts.append(("raw", k))   # pre 里混进了标记：整块原样透传，别剥标签
                else:
                    # 代码块里不能剥标签：正文代码的 < > 都是转义过的，剥标签会吃掉 "<= 0:" 这类行
                    parts.append(("pre", "```%s\n%s\n```" % (lang, html.unescape(inner).rstrip())))
        elif "<svg" in k:
            parts.append(("raw", k))
        elif "<table" in k:
            parts.append(("md", table_h2m(k)))
        elif k.startswith("<blockquote"):
            # class 只能从开标签取：引用块里嵌着 <pre class="md-fences"> 时，
            # 整段搜 class 会把 pre 的 class 当成引用块类型，导出成 :::md-fences md-end-block 这种坏容器
            cls = re.search(r'class="bq-([^"]+)"', k[:k.index(">") + 1])
            # 只剥真正的 <p>/</p>：原来的 </?p[^>]*> 连 </pre> 一起吃掉，
            # 结果引用块里的代码块既认不出来、又把 pre 的 class 当成引用块类型 → 坏容器
            raw = re.sub(r"</?p(?![a-zA-Z])[^>]*>", " ", k[k.index(">") + 1:k.rindex("</blockquote>")])
            pre_in = re.findall(r"<pre.*?</pre>", raw, re.S)
            raw = re.sub(r"<pre.*?</pre>", "", raw, flags=re.S)
            inner = inline_h2m(raw).strip()
            if inner:
                parts.append(("md", ":::%s\n%s\n:::" % (cls.group(1) if cls else "", inner)))
            for pre in pre_in:            # 代码块属于引用块外面的正文，拆出来单独成围栏
                lm = re.search(r'lang="([^"]+)"', pre)
                inner_code = pre[pre.index(">") + 1:pre.rindex("</pre>")]
                if "<span" in inner_code or "<div" in inner_code or "cm-" in pre:
                    parts.append(("raw", pre))   # 语法高亮块原样透传
                    continue
                body = html.unescape(inner_code).rstrip()
                parts.append(("pre", "```%s\n%s\n```" % (lm.group(1) if lm else "text", body)))
        else:
            parts.append(("md", "---"))
        pos = m.end()
    buf.append(seg[pos:]); parts.append(("txt", "".join(buf)))

    out = []
    for kind, chunk in parts:
        if kind in ("pre", "raw"):
            out.append(chunk); continue
        if kind == "md":
            out.append(chunk); continue
        # 普通文本：标题、列表、段落
        hashes = lambda n: "#" * int(n)
        chunk = re.sub(r"<h([2-6]) id='([^']*)'>(.*?)</h\1>",
                       lambda m: "%s %s {#%s}" % (hashes(m.group(1)),
                                                  inline_h2m(m.group(3)), m.group(2)), chunk, flags=re.S)
        chunk = re.sub(r"<h([2-6])>(.*?)</h\1>",
                       lambda m: "%s %s" % (hashes(m.group(1)), inline_h2m(m.group(2))),
                       chunk, flags=re.S)
        for tag, mark in (("ul", "- "), ("ol", "1. ")):
            for lst in re.findall(r"<%s>(.*?)</%s>" % (tag, tag), chunk, re.S):
                items = [mark + inline_h2m(li) for li in re.findall(r"<li>(.*?)</li>", lst, re.S)]
                chunk = chunk.replace("<%s>%s</%s>" % (tag, lst, tag), "\n".join(items), 1)
        for p in re.findall(r"<p(?![a-zA-Z])[^>]*>(.*?)</p>", chunk, re.S):
            chunk = chunk.replace("<p>%s</p>" % p, inline_h2m(p), 1) if "<p>%s</p>" % p in chunk else chunk
        chunk = re.sub(r"<p(?![a-zA-Z])[^>]*>(.*?)</p>", lambda m: inline_h2m(m.group(1)), chunk, flags=re.S)
        chunk = re.sub(r"\n{3,}", "\n\n", chunk).strip()
        if chunk:
            out.append(chunk)
    return "\n\n".join(out).rstrip() + "\n"

# ───────────────────────── MD → HTML ─────────────────────────
def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def inline_m2h(t):
    # 先把行内代码整段取出保管，否则代码里的 **2、*args、a_b_c 会被当成加粗/斜体吃掉
    stash = []

    def hold(m):
        stash.append(m.group(1))
        return "\x00%d\x00" % (len(stash) - 1)

    t = re.sub(r"`([^`]+)`", hold, t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t, flags=re.S)
    def link(match):
        href = esc(match.group(2).strip().strip("<>"))
        return '<a href="%s">%s</a>' % (href, match.group(1))
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, t)
    t = re.sub(r"\x00(\d+)\x00", lambda m: "<code>" + esc(stash[int(m.group(1))]) + "</code>", t)
    return t

def expand_stars(h):
    """HTML 岛（书里遗留的 <ol>/<li> 等）透传时，把 **粗体** 还原成 <strong>。
    只处理标签外的文本，跳过 <pre>/<code>，免得把代码里的幂运算 ** 也吃掉。"""
    if "**" not in h:
        return h
    parts = re.split(r"(<pre.*?</pre>|<code>.*?</code>)", h, flags=re.S)
    for i, seg in enumerate(parts):
        if i % 2 or not seg:
            continue
        parts[i] = re.sub(r"\*\*([^*\n]+?)\*\*", r"<strong>\1</strong>", seg)
    return "".join(parts)


def md_to_html(md):
    out, lines, i = [], md.split("\n"), 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            lang = ln[3:].strip() or "text"
            lang = {"text": "txt", "py": "python", "sh": "bash"}.get(lang, lang)
            j = i + 1
            while lines[j] != "```":
                j += 1
            body = esc("\n".join(lines[i + 1:j]))
            out.append('<pre class="md-fences md-end-block" spellcheck="false" lang="%s">%s</pre>' % (lang, body))
            i = j + 1; continue
        if ln.strip() == "$$":
            j = i + 1
            while j < len(lines) and lines[j].strip() != "$$":
                j += 1
            if j == len(lines):
                raise ValueError("未闭合的块公式")
            body = esc("\n".join(lines[i + 1:j]))
            out.append('<p class="md-math-block">$$\n%s\n$$</p>' % body)
            i = j + 1
            continue
        if ln.startswith(":::"):
            kind = ln[3:].strip()
            if kind not in ("why", "core"):
                kind = ""          # 只认书里真有的两种；坏容器（:::md-fences …）降级成普通引用块
            j = i + 1
            fence = None
            while j < len(lines) and lines[j] != ":::":
                if lines[j].startswith("```"):
                    fence = j
                    break
                j += 1
            if fence is not None:
                # 引用块里夹着围栏（导出遗留）：先把围栏前的文字发成引用块，代码单独成 pre，
                # 围栏后面那个多余的 ::: 当作旧闭标记直接吃掉
                k = fence + 1
                while lines[k] != "```":
                    k += 1
                lang = lines[fence][3:].strip() or "text"
                lang = {"text": "txt", "py": "python", "sh": "bash"}.get(lang, lang)
                body = esc("\n".join(lines[fence + 1:k]))
                inner = inline_m2h(" ".join(l for l in lines[i + 1:fence] if l.strip()).strip())
                cls = ' class="bq-%s"' % kind if kind else ""
                if inner:
                    out.append("<blockquote%s><p>%s</p></blockquote>" % (cls, inner))
                out.append('<pre class="md-fences md-end-block" spellcheck="false" lang="%s">%s</pre>' % (lang, body))
                i = k + 1
                if i < len(lines) and lines[i].strip() == ":::":
                    i += 1
                continue
            while lines[j] != ":::":
                j += 1
            inner = inline_m2h(" ".join(l for l in lines[i + 1:j] if l.strip()).strip())
            cls = ' class="bq-%s"' % kind if kind else ""
            if inner:                       # 空容器不发电平块，免得书面多一个空引用框
                out.append("<blockquote%s><p>%s</p></blockquote>" % (cls, inner))
            i = j + 1; continue
        if ln.startswith("<") and ("svg" in ln or ln.startswith("<figure") or ln.startswith("<pre class=")):
            j = i
            while not re.search(r"(</figure>|</pre>)\s*$", lines[j]):
                j += 1
            out.append("\n".join(lines[i:j + 1])); i = j + 1; continue
        if (ln.startswith("| ") and i + 1 < len(lines)
                and all(re.fullmatch(r":?-{3,}:?", cell.strip())
                        for cell in lines[i + 1].strip().strip("|").split("|"))):
            head = [c.strip() for c in ln.strip().strip("|").split("|")]
            rows = []
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")]); j += 1
            un = lambda c: c.replace("&#124;", "|")
            th = "".join("<th>%s</th>" % inline_m2h(un(h)) for h in head)
            trs = "".join("<tr>%s</tr>" % "".join("<td>%s</td>" % inline_m2h(un(c)) for c in r) for r in rows)
            out.append("<figure><table><thead><tr>%s</tr></thead><tbody>%s</tbody></table></figure>" % (th, trs))
            i = j; continue
        if ln.lstrip().startswith(">"):
            quoted = []
            while i < len(lines) and lines[i].lstrip().startswith(">"):
                quoted.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            inner = inline_m2h(" ".join(line for line in quoted if line.strip()).strip())
            if inner:
                out.append("<blockquote><p>%s</p></blockquote>" % inner)
            continue
        m = re.match(r"(#{2,6}) (.*?)(?:\s*\{#([^}]+)\})?$", ln)
        if m:
            lvl = len(m.group(1)); txt = m.group(2)
            hid = m.group(3)
            if hid is None:
                mm = re.match(r"(.*?)(?:\s*\{#([^}]+)\})?$", txt)
                txt, hid = mm.group(1), mm.group(2)
            tag = {2: "h2", 3: "h3", 4: "h4", 5: "h5", 6: "h6"}[lvl]
            out.append("<%s%s>%s</%s>" % (tag, " id='%s'" % hid if hid else "", inline_m2h(txt), tag))
            i += 1; continue
        if ln.strip() == "---":
            out.append("<hr />"); i += 1; continue
        if re.match(r"^\s*-\s+", ln):
            items = []
            while i < len(lines) and re.match(r"^\s*-\s+", lines[i]):
                items.append("<li>%s</li>" % inline_m2h(re.sub(r"^\s*-\s+", "", lines[i]))); i += 1
            out.append("<ul>%s</ul>" % "".join(items)); continue
        if re.match(r"^\s*\d+\.\s+", ln):
            items = []
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                items.append("<li>%s</li>" % inline_m2h(re.sub(r"^\s*\d+\.\s+", "", lines[i]))); i += 1
            out.append("<ol>%s</ol>" % "".join(items)); continue
        if ln.strip().startswith("<"):
            out.append(expand_stars(ln.strip()))   # 已是 HTML 的行透传，但把 **粗体** 还原成 <strong>
        elif ln.strip():
            out.append("<p>%s</p>" % inline_m2h(ln.strip()))
        i += 1
    return "\n".join(out).rstrip() + "\n"

def norm(h):
    """比对用：抹掉 span 嵌套、空白差异、th/td 内层 span。"""
    h = re.sub(r"</?span>", "", h)
    h = re.sub(r"\s+", "", h)
    return h.strip()

def main():
    cmd = sys.argv[1]
    s = open(BOOK, encoding="utf-8").read()
    sec = sections(s)
    if cmd == "dump":
        k = sys.argv[2]
        a, b = sec[k]
        print(html_to_md(s[a:b]))
    elif cmd == "write":
        k, path = sys.argv[2], sys.argv[3]
        print(md_to_html(open(path, encoding="utf-8").read()), end="")
    elif cmd == "check":
        for k in sys.argv[2:]:
            a, b = sec[k]
            orig = s[a:b]
            if "<svg" in orig or re.search(r'class="cm-', orig):
                print("%s 含 SVG/代码高亮，往返按整块 passthrough 处理" % k)
            md = html_to_md(orig)
            back = md_to_html(md)
            if norm(orig) == norm(back):
                print("%s 往返一致 ✅（md %d 字 vs html %d 字，省 %d%%）" % (
                    k, len(md), len(orig), 100 - round(100 * len(md) / len(orig))))
            else:
                import difflib
                d = [x for x in difflib.unified_diff(norm(orig).split(". "), norm(back).split(". "), lineterm="")][:14]
                print("%s 有差异 ❌\n   %s" % (k, "\n   ".join(d)))

main()
