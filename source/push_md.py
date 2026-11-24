"""把改好的 md 推回书里：md → 该节 HTML → 在 h2..h2 区间内整节替换。
用法：python push_md.py 2.6 [2.13 ...]
默认 dry-run 只报字数变化；加 --write 才写文件。版本回退使用 Git，不额外生成整书备份。
"""
import os, re, sys, html

BOOK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "index.html")
src = open("sec_md.py", encoding="utf-8").read().replace("main()\n", "", 1)
g = {}
exec(src, g)

WRITE = "--write" in sys.argv
keys = [a for a in sys.argv[1:] if not a.startswith("--")]
if not keys:
    sys.exit("用法：python push_md.py 2.6 [2.13 ...] [--write]")


def find_md(key):
    if key == "导读":
        return os.path.join("md", "目录", "导读.md")
    if key == "冲刺":
        return os.path.join("md", "目录", "面试冲刺.md")
    if key == "速记":
        return os.path.join("md", "目录", "面试冲刺-速记卡.md")
    if key == "工具":
        return os.path.join("md", "目录", "阅读工具.md")
    if key == "第一篇":
        return os.path.join("md", "目录", "第一篇导读.md")
    if key == "来源":
        return os.path.join("md", "目录", "来源与边界.md")
    for cand in (os.path.join("md", key.split(".")[0], key + ".md"), os.path.join("md", key + ".md")):
        if os.path.exists(cand):
            return cand
    sys.exit("找不到 md/%s.md" % key)


def preserve_embedded_assets(old, new):
    old_imgs = re.findall(r"<img\b[^>]*>", old, re.S)
    new_imgs = re.findall(r"<img\b[^>]*>", new, re.S)
    if len(old_imgs) != len(new_imgs):
        sys.exit("图片数量 %d→%d，停止推送" % (len(old_imgs), len(new_imgs)))
    kept_images = 0
    image_index = iter(old_imgs)

    def image_replacement(match):
        nonlocal kept_images
        previous = next(image_index)
        current = match.group(0)
        old_alt = re.search(r'alt="([^"]*)"', previous)
        new_alt = re.search(r'alt="([^"]*)"', current)
        if 'src="data:image/' in previous and 'src="images/' in current:
            if (old_alt.group(1) if old_alt else "") != (new_alt.group(1) if new_alt else ""):
                sys.exit("图片 alt 不一致，停止推送")
            kept_images += 1
            return previous
        return current

    new = re.sub(r"<img\b[^>]*>", image_replacement, new, flags=re.S)
    old_pres = re.findall(r"<pre\b[^>]*>.*?</pre>", old, re.S)
    new_pres = re.findall(r"<pre\b[^>]*>.*?</pre>", new, re.S)
    kept_code = 0
    if len(old_pres) == len(new_pres):
        pre_index = iter(old_pres)

        def code_replacement(match):
            nonlocal kept_code
            previous = next(pre_index)
            current = match.group(0)
            visible = lambda block: re.sub(r"\s+", "", html.unescape(re.sub(r"<[^>]+>", "", block)))
            if visible(previous) == visible(current):
                kept_code += 1
                return previous
            return current

        new = re.sub(r"<pre\b[^>]*>.*?</pre>", code_replacement, new, flags=re.S)
    return new, kept_images, kept_code


s = open(BOOK, encoding="utf-8").read()
for key in keys:
    if key == "第一篇":
        a = s.find("<h1 id='第一篇人工智能基础篇'>")
        b = s.find("<h2 id='11-人工智能的发展历程'>", a)
        if a < 0 or b < 0:
            sys.exit("未找到第一篇导读边界")
        old = s[a:b]
        new = g["md_to_html"](open(find_md(key), encoding="utf-8").read())
        if WRITE:
            s = s[:a] + new + s[b:]
        print("第一篇导读：%d 字 → %d 字" % (len(old), len(new)))
        continue
    if key == "附录":
        a = s.find("<h1 id='附录高频题索引'>")
        b = s.find("<p>&nbsp;</p>", a)
        if a < 0 or b < 0:
            sys.exit("未找到附录或书尾留白边界，停止推送")
        groups = ("机器学习基础", "深度学习", "大模型原理", "提示词与推理模型",
                  "RAG", "微调与对齐", "Agent", "多模态", "评估与上线")
        paths = [os.path.join("md", "目录", "附录导读.md")]
        paths += [os.path.join("md", group, group + ".md") for group in groups]
        if not all(os.path.isfile(path) for path in paths):
            sys.exit("附录 Markdown 文件不齐，停止推送")
        new = "\n".join(g["md_to_html"](open(path, encoding="utf-8").read()).rstrip()
                        for path in paths) + "\n"
        ids = re.findall(r"<h2 id='(idx-[1-9])'", new)
        if ids != ["idx-%d" % n for n in range(1, 10)]:
            sys.exit("附录题组编号不连续，停止推送")
        print("附录：%d 字 → %d 字（题组 %d→%d）" %
              (b - a, len(new), len(re.findall(r"<h2 id='idx-", s[a:b])), len(ids)))
        if WRITE:
            s = s[:a] + new + s[b:]
        continue
    hs = [(m.start(), re.sub(r"<[^>]+>", "", m.group(2)).strip())
          for m in re.finditer(r"<h2 id='([^']*)'>(.*?)</h2>", s, re.S)] + [(len(s), None)]
    hit = [i for i, (p, t) in enumerate(hs) if t and
           (t == key or t.startswith(key + " ") or
            (key == "导读" and t.startswith("怎么读这本书：")) or
            (key == "冲刺" and t.startswith("面试冲刺：")) or
            (key == "速记" and t.startswith("面试冲刺速记卡")) or
            (key == "工具" and t.startswith("阅读工具与术语速查")) or
            (key == "来源" and t.startswith("内容来源与边界")))]
    if key == "导读" and hit:
        hit = hit[:1]
    if len(hit) != 1:
        sys.exit("%s 在书里定位到 %d 个 h2" % (key, len(hit)))
    i = hit[0]
    a, b = hs[i][0], hs[i + 1][0]
    if key == "导读":
        next_section = s.find("<h2 id='d0-sprint'>", a)
        if next_section < 0:
            sys.exit("未找到面试路线标题，停止推送导读")
        b = next_section
    if key == "工具":
        appendix = s.find("<h1 id='附录高频题索引'>", a, b)
        if appendix < 0:
            sys.exit("未找到附录边界，停止推送阅读工具")
        b = appendix
    if key == "来源":
        first_chapter = s.find("<h1 id='第一篇人工智能基础篇'>", a, b)
        if first_chapter < 0:
            sys.exit("未找到第一篇边界，停止推送来源说明")
        b = first_chapter
    old = s[a:b]
    md = open(find_md(key), encoding="utf-8").read()
    new = g["md_to_html"](md)
    new, kept_images, kept_code = preserve_embedded_assets(old, new)
    if len(new) < len(old) / 2:
        sys.exit("%s 转换后体积不足原节一半，停止推送，请先核对资源和代码块" % key)
    if not new.rstrip().endswith("<hr />"):
        new = new.rstrip("\n") + "\n<hr />\n"
    # 结构自检：新片段的成对标签必须balanced
    for tag in ("p", "pre", "ul", "ol", "li", "figure", "table", "blockquote", "h2", "h3", "h4", "span", "code", "strong"):
        o = len(re.findall(r"<%s[ >]" % tag, new))
        c = new.count("</%s>" % tag)
        if o != c and tag not in ("pre",):
            sys.exit("%s 的 <%s> 不配对：开 %d 闭 %d，先修 md 再推" % (key, tag, o, c))
    print("%s：%d 字 → %d 字（h3 %d→%d，代码块 %d→%d，图 %d→%d）" % (
        key, len(old), len(new), old.count("<h3"), new.count("<h3"),
        old.count("<pre"), new.count("<pre"), old.count("<svg"), new.count("<svg")))
    if kept_images or kept_code:
        print("  保留内嵌图片 %d 张、原代码标记 %d 块" % (kept_images, kept_code))
    if WRITE:
        s = s[:a] + new + s[b:]

if WRITE:
    open(BOOK, "w", encoding="utf-8").write(s)
    print("已写入；版本回退使用 Git")
else:
    print("（dry-run，加 --write 才落盘）")
