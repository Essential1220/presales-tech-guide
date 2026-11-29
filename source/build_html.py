# -*- coding: utf-8 -*-
"""build_html.py —— md 正本 → 整书 HTML（模板驱动）

用法：
    python build_html.py                # 产出 build.html，图片保留 images/ 外链（默认）
    python build_html.py --embed        # 图片内嵌 base64（单文件分发用，约 20MB）
    python build_html.py --write        # 同时更新仓库 index.html，回退由 Git 管理

结构：
    shell/head.html  书面开头 .. <div id='write' ...>
    content          书名 h1 + 目录 + 导读 + 十一篇（独立篇首 + md/1..11）+ 阅读工具
    shell/tail.html  阅读进度/徽标/read-enhance 脚本 .. </body></html>

规矩：改 UI 只改 shell/head.html 与 shell/tail.html；书面是产物，不要直接改。
"""
import os, re, sys, base64, shutil, html as html_module, hashlib

ROOT = os.path.dirname(os.path.abspath(__file__))
BOOK = os.path.abspath(os.path.join(ROOT, "..", "index.html"))
OUT = os.path.join(ROOT, "售前技术指南.build.html")
HEAD = os.path.join(ROOT, "shell", "head.html")
TAIL = os.path.join(ROOT, "shell", "tail.html")
WRITE = "--write" in sys.argv
EMBED = "--embed" in sys.argv


def browser_executable():
    override = os.environ.get("PLAYWRIGHT_BROWSER_EXECUTABLE")
    if override:
        return override
    if os.name == "nt":
        candidates = [
            os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
            os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
            os.path.expandvars(r"%LocalAppData%\Microsoft\Edge\Application\msedge.exe"),
        ]
        for candidate in candidates:
            if os.path.isfile(candidate):
                return candidate
    for name in ("chromium", "chromium-browser", "google-chrome", "microsoft-edge", "msedge"):
        executable = shutil.which(name)
        if executable:
            return executable
    return None


src = open("sec_md.py", encoding="utf-8").read().replace("main()\n", "", 1)
g = {}
exec(src, g)
md_to_html = g["md_to_html"]


def sec_files():
    """按篇、节号排序的全部小节 md。"""
    out = []
    for d in sorted(os.listdir(os.path.join(ROOT, "md"))):
        p = os.path.join(ROOT, "md", d)
        if not os.path.isdir(p) or not d.isdigit():
            continue
        for f in os.listdir(p):
            m = re.match(r"(\d+\.\d+)\.md$", f)
            if m:
                out.append((int(d), int(m.group(1).split(".")[1]), os.path.join(p, f)))
    out.sort()
    return [f for _, _, f in out]


def prerender_math(content):
    """Build formulas offline with local Edge; output static SVG, no runtime."""
    matches = list(re.finditer(r'<p class="md-math-block">(.*?)</p>', content, re.S))
    if not matches:
        return content
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        sys.exit("缺少 Playwright，无法预渲染离线公式")
    executable = browser_executable()
    launch_options = {"headless": True}
    if executable:
        launch_options["executable_path"] = executable
    mathjax = open(os.path.join(ROOT, "shell", "mathjax-3.2.2-tex-svg-full.js"), encoding="utf-8").read()
    license_text = open(os.path.join(ROOT, "shell", "mathjax-LICENSE.txt"), encoding="utf-8").read()
    formulas = [html_module.unescape(match.group(1)).strip() for match in matches]
    page_html = ("<!doctype html><html><head><meta charset='utf-8'><script>window.MathJax="
                 "{tex:{packages:['base','ams','newcommand','noundefined'],displayMath:[['$$','$$']],"
                 "processEscapes:true},options:{enableMenu:false},svg:{fontCache:'local'}};</script></head><body>"
                 + "".join('<p class="md-math-block">' + html_module.escape(tex) + '</p>' for tex in formulas)
                 + "<script>" + mathjax + "</script></body></html>")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(**launch_options)
        try:
            page = browser.new_page()
            page.set_content(page_html, wait_until="load")
            page.evaluate("MathJax.startup.promise")
            rendered = page.locator(".md-math-block svg").evaluate_all("nodes => nodes.map(node => node.outerHTML)")
        finally:
            browser.close()
    if len(rendered) != len(formulas):
        sys.exit("公式预渲染数量不一致")
    output = []
    cursor = 0
    license_comment = "<!-- MathJax 3.2.2\n" + license_text.replace("--", "- -") + "\n-->\n"
    formula_dirs = [os.path.join(ROOT, "images", "formulas"), os.path.join(os.path.dirname(ROOT), "images", "formulas")]
    for directory in formula_dirs:
        os.makedirs(directory, exist_ok=True)
    for index, (match, markup) in enumerate(zip(matches, rendered)):
        output.append(content[cursor:match.start()])
        if index == 0:
            output.append(license_comment)
        tex = html_module.escape(formulas[index], quote=True)
        digest = hashlib.sha1(markup.encode('utf-8')).hexdigest()[:12]
        relative = "images/formulas/formula-" + digest + ".svg"
        for directory in formula_dirs:
            with open(os.path.join(directory, os.path.basename(relative)), "w", encoding="utf-8", newline="\n") as handle:
                handle.write(markup)
        box = re.search(r'viewBox="([^"]+)"', markup)
        size = re.search(r'<svg[^>]*width="([^"]+)"[^>]*height="([^"]+)"', markup)
        dimensions = ''
        if box and size:
            values = [float(value) for value in box.group(1).split()]
            dimensions = ' style="width:%s;aspect-ratio:%s / %s"' % (size.group(1), values[2], values[3])
        output.append('<p class="md-math-block" data-tex="' + tex + '" role="math" aria-label="' + tex + '">'
                      '<img class="md-math-img" src="' + relative + '" decoding="async"' + dimensions + ' alt="' + tex + '"></p>')
        cursor = match.end()
    output.append(content[cursor:])
    return "".join(output)


def embed_images(html):
    def rep(m):
        rel = m.group(1).replace("/", os.sep)
        path = os.path.join(ROOT, rel)
        if not os.path.exists(path):
            sys.exit("缺图，停止生成单文件版: %s" % m.group(1))
        b64 = base64.b64encode(open(path, "rb").read()).decode()
        mime = {'png': 'image/png', 'gif': 'image/gif', 'svg': 'image/svg+xml'}[path.rsplit('.', 1)[1].lower()]
        return 'src="data:%s;base64,%s"' % (mime, b64)

    return re.sub(r'src="(images/[^"]+\.(?:png|gif|svg))"', rep, html)


def read_template(path, needle):
    if not os.path.isfile(path):
        sys.exit("模板缺失: " + path)
    t = open(path, encoding="utf-8").read()
    if needle not in t:
        sys.exit("模板内容不对（找不到 %s）: %s" % (needle, path))
    return t


def drift_note(tpl_path, tpl, book_part):
    if book_part != tpl:
        print("  ! 提醒: 书面里的这段与模板不一致（%s），本次以模板为准" % os.path.basename(tpl_path))


def main():
    head = read_template(HEAD, "id='write'")
    tail = read_template(TAIL, "presales_guide_reading")

    # 书面（若是旧产物）与模板漂移时提示，但不阻塞
    if os.path.isfile(BOOK):
        s = open(BOOK, encoding="utf-8").read()
        i = s.find("<div id='write'")
        if i > 0:
            drift_note(HEAD, head, s[: s.find(">", i) + 1])
        m = re.search(r"<script type='text/javascript'>[^<]*var KEY = 'presales_guide_reading", s)
        if m:
            drift_note(TAIL, tail, s[m.start():])

    order = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    intro_dir = os.path.join(ROOT, "md", "篇首")
    intros = {
        int(name.split("_", 1)[0]): os.path.join(intro_dir, name)
        for name in os.listdir(intro_dir)
        if name.endswith(".md") and name.split("_", 1)[0].isdigit()
    }
    sections = sec_files()
    toc = ["## 目录 {#目录}", "", "<ul>"]

    def toc_entry(path, level):
        rendered = md_to_html(open(path, encoding="utf-8").read())
        match = re.search(r"<h%d id='([^']+)'>(.*?)</h%d>" % (level, level), rendered, re.S)
        if not match:
            sys.exit("目录标题缺失: " + path)
        anchor, label = match.groups()
        label = html_module.escape(html_module.unescape(re.sub(r"<[^>]+>", "", label)))
        return "<li><a href='#%s'>%s</a>" % (anchor, label)

    for relative in ("目录/导读.md", "目录/面试冲刺.md", "篇首/00_经典AI基础.md", "篇首/00_知识推理基础.md"):
        toc.append(toc_entry(os.path.join(ROOT, "md", relative), 2) + "</li>")
    for part in order:
        toc.append(toc_entry(intros[part], 1) + "<ul>")
        for path in sections:
            if os.path.basename(os.path.dirname(path)) == str(part):
                toc.append(toc_entry(path, 2) + "</li>")
        toc.append("</ul></li>")
    toc.extend([toc_entry(os.path.join(ROOT, "md", "目录", "阅读工具.md"), 2) + "</li>", "</ul>", "---", ""])
    toc_text = "\n".join(toc)
    open(os.path.join(ROOT, "md", "目录", "目录.md"), "w", encoding="utf-8", newline="\n").write(toc_text)
    parts = ["\n<h1 id='ai-技术与原理宝典'><span>大模型与 Agent：原理与实现</span></h1><hr />"]
    parts.append(md_to_html(toc_text))
    parts.append(md_to_html(open(os.path.join(ROOT, "md", "目录", "导读.md"), encoding="utf-8").read()))
    parts.append(md_to_html(open(os.path.join(ROOT, "md", "目录", "面试冲刺.md"), encoding="utf-8").read()))
    for filename in ("00_经典AI基础.md", "00_知识推理基础.md"):
        foundations_path = os.path.join(ROOT, "md", "篇首", filename)
        if not os.path.isfile(foundations_path):
            sys.exit("学习前的基础文件缺失：" + filename)
        parts.append(md_to_html(open(foundations_path, encoding="utf-8").read()))
    for part in order:
        parts.append(md_to_html(open(intros[part], encoding="utf-8").read()))
        if part == 1:
            parts.append(md_to_html(open(os.path.join(ROOT, "md", "目录", "第一篇导读.md"), encoding="utf-8").read()))
        for f in sections:
            if os.path.basename(os.path.dirname(f)) == str(part):
                parts.append(md_to_html(open(f, encoding="utf-8").read()))
    parts.append(md_to_html(open(os.path.join(ROOT, "md", "目录", "阅读工具.md"), encoding="utf-8").read()))
    content = "\n".join(parts)
    content = prerender_math(content)

    if EMBED:
        content = embed_images(content)

    html = head + "\n" + content.strip("\n") + "\n<hr />\n<p>&nbsp;</p></div></div>\n" + tail
    open(OUT, "w", encoding="utf-8", newline="\n").write(html)
    print("产出 %s（%d 字符，图片%s）" % (OUT, len(html), "内嵌" if EMBED else "外链 images/"))

    if WRITE:
        shutil.copyfile(OUT, BOOK)
        print("已更新仓库 index.html；回退由 Git 管理")


if __name__ == "__main__":
    main()
