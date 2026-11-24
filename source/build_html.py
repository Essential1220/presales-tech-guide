# -*- coding: utf-8 -*-
"""build_html.py —— md 正本 → 整书 HTML（模板驱动）

用法：
    python build_html.py                # 产出 build.html，图片保留 images/ 外链（默认）
    python build_html.py --embed        # 图片内嵌 base64（单文件分发用，约 20MB）
    python build_html.py --write        # 接管书面（先备份 .bak-legacy）

结构：
    shell/head.html  书面开头 .. <div id='write' ...>
    content          书名 h1 + 目录 + 导读 + md/1..19 + 附录（导读 + 9 组）
    shell/tail.html  阅读进度/徽标/read-enhance 脚本 .. </body></html>

规矩：改 UI 只改 shell/head.html 与 shell/tail.html；书面是产物，不要直接改。
"""
import os, re, sys, base64, shutil

ROOT = os.path.dirname(os.path.abspath(__file__))
BOOK = r"C:\Users\Administrator\Desktop\售前技术指南.html"
OUT = os.path.join(ROOT, "售前技术指南.build.html")
HEAD = os.path.join(ROOT, "shell", "head.html")
TAIL = os.path.join(ROOT, "shell", "tail.html")
WRITE = "--write" in sys.argv
EMBED = "--embed" in sys.argv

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


def embed_images(html):
    def rep(m):
        rel = m.group(1).replace("/", os.sep)
        path = os.path.join(ROOT, rel)
        if not os.path.exists(path):
            sys.exit("缺图，停止生成单文件版: %s" % m.group(1))
        b64 = base64.b64encode(open(path, "rb").read()).decode()
        return 'src="data:image/png;base64,%s"' % b64

    return re.sub(r'src="(images/[^"]+\.png)"', rep, html)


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

    parts = ["\n<h1 id='ai-技术与原理宝典'><span>AI 技术与原理宝典</span></h1><hr />"]
    parts.append(md_to_html(open(os.path.join(ROOT, "md", "目录", "目录.md"), encoding="utf-8").read()))
    parts.append(md_to_html(open(os.path.join(ROOT, "md", "目录", "导读.md"), encoding="utf-8").read()))
    parts.append(md_to_html(open(os.path.join(ROOT, "md", "目录", "面试冲刺.md"), encoding="utf-8").read()))
    parts.append(md_to_html(open(os.path.join(ROOT, "md", "目录", "面试冲刺-速记卡.md"), encoding="utf-8").read()))
    parts.append(md_to_html(open(os.path.join(ROOT, "md", "目录", "来源与边界.md"), encoding="utf-8").read()))
    parts.append(md_to_html(open(os.path.join(ROOT, "md", "目录", "第一篇导读.md"), encoding="utf-8").read()))
    for f in sec_files():
        parts.append(md_to_html(open(f, encoding="utf-8").read()))
    parts.append(md_to_html(open(os.path.join(ROOT, "md", "目录", "阅读工具.md"), encoding="utf-8").read()))
    # 附录：h1+引言在 目录/附录导读.md，9 个题组按 idx-1..9 顺序
    groups = ["机器学习基础", "深度学习", "大模型原理", "提示词与推理模型",
              "RAG", "微调与对齐", "Agent", "多模态", "评估与上线"]
    app_paths = [os.path.join(ROOT, "md", "目录", "附录导读.md")]
    app_paths += [os.path.join(ROOT, "md", g, g + ".md") for g in groups]
    for p in app_paths:
        if not os.path.isfile(p):
            sys.exit("附录文件缺失: " + p)
        t = open(p, encoding="utf-8").read()
        t = re.sub(r"<script[^>]*>.*?</script>\s*", "", t, flags=re.S)
        parts.append(md_to_html(t))
    content = "\n".join(parts)

    if EMBED:
        content = embed_images(content)

    html = head + "\n" + content.strip("\n") + "\n<hr />\n<p>&nbsp;</p></div></div>\n" + tail
    open(OUT, "w", encoding="utf-8", newline="\n").write(html)
    print("产出 %s（%d 字符，图片%s）" % (OUT, len(html), "内嵌" if EMBED else "外链 images/"))

    if WRITE:
        shutil.copyfile(BOOK, BOOK + ".bak-legacy")
        shutil.copyfile(OUT, BOOK)
        print("已接管书面（原书面备份 .bak-legacy）")


if __name__ == "__main__":
    main()
