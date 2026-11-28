# -*- coding: utf-8 -*-
"""check_svg.py —— P2 图规范自检（对 md 正本）

检查：① 图注存在且编号按篇连续唯一；② SVG 文字估宽不出界、同基线不重叠；③ viewBox 齐全。
估宽规则：CJK/全角 = 字号 × 1.0，ASCII ≈ 字号 × 0.62，空格 × 0.5。
用法：python check_svg.py [文件...]   # 缺省仅查十一篇主书及前置单元
"""
import os, re, sys, glob, unicodedata
import xml.etree.ElementTree as ET   # 只体检本地 md 正本里的图，不解析外部来源

ROOT = os.path.dirname(os.path.abspath(__file__))
WIDE = lambda ch: unicodedata.east_asian_width(ch) in ("W", "F")


def text_w(s, fs):
    return sum(fs * (1.0 if WIDE(c) else (0.5 if c == " " else 0.62)) for c in s)


def check_file(path, problems):
    text = open(path, encoding="utf-8").read()
    name = os.path.basename(path)
    # 0) 先数开闭标签：闭合标签坏掉时下面 <svg.*?</svg> 整块匹配不上，会把三个检查全跳过去
    n_open, n_close = len(re.findall(r"<svg[ >]", text)), text.count("</svg>")
    if n_open != n_close:
        problems.append("%s SVG 开闭标签不配对：<svg> %d 个 / </svg> %d 个（下面的检查会漏掉这些图）"
                        % (name, n_open, n_close))
    # 1) 结构体检：每个 <svg>…</svg> 必须是合法 XML，且标签属性只能用 ASCII 引号
    for m in re.finditer(r"<svg.*?</svg>", text, re.S):
        block = m.group(0)
        for tm in re.finditer(r"<[a-zA-Z][^>]*>", block):
            if "”" in tm.group(0) or "“" in tm.group(0):
                problems.append("%s SVG 标签里出现全角引号（浏览器无法解析，图必然不渲染）: %s"
                                % (name, tm.group(0)[:60]))
                break
        try:
            ET.fromstring(block)
        except ET.ParseError as e:
            problems.append("%s SVG 不是合法 XML: %s" % (name, str(e)[:70]))
    # 2) SVG 几何。viewBox 要从 <svg> 标签里按属性提取，不假设它排在第一位——
    #    属性顺序一变，旧写法的正则就匹配不上，几何检查会被整段跳过（而且不报错）。
    for m in re.finditer(r"<svg\b([^>]*)>(.*?)</svg>", text, re.S):
        attrs, body = m.group(1), m.group(2)
        vb = re.search(r'viewBox\s*=\s*"0 0 (\d+) (\d+)"', attrs)
        if not vb:
            problems.append("%s SVG 缺 viewBox=\"0 0 W H\"（浏览器按默认尺寸渲染，多半变形）: %s"
                            % (name, re.sub(r"\s+", " ", attrs)[:50]))
            continue
        W, H = int(vb.group(1)), int(vb.group(2))
        rows = {}
        for t in re.finditer(r'<text x="([\d.-]+)" y="([\d.-]+)" font-size="(\d+)"([^>]*)>(.*?)</text>', body, re.S):
            x, y, fs, attrs = float(t.group(1)), float(t.group(2)), float(t.group(3)), t.group(4)
            s = re.sub(r"<[^>]+>", "", t.group(5))
            w = text_w(s, fs)
            if 'text-anchor="middle"' in attrs:
                x0, x1 = x - w / 2, x + w / 2
            elif 'text-anchor="end"' in attrs:
                x0, x1 = x - w, x
            else:
                x0, x1 = x, x + w
            if x1 > W - 4:
                problems.append("%s SVG 出界: '%s…' 右缘 %.0f > %d" % (os.path.basename(path), s[:16], x1, W))
            if x0 < 0:
                problems.append("%s SVG 左缘越界: %s" % (os.path.basename(path), s[:16]))
            rows.setdefault(round(y), []).append((x0, x1, s))
        for y, items in rows.items():
            items.sort()
            for a, b in zip(items, items[1:]):
                if a[1] > b[0] + 1:
                    problems.append("%s SVG 同行重叠 y=%s: '%s' × '%s'" % (os.path.basename(path), y, a[2][:12], b[2][:12]))


def fkey(f):
    b = os.path.basename(f)
    m = re.match(r"(\d+)\.(\d+)\.md$", b)
    d = re.search(r"md[\\/](\d+)[\\/]", f)
    return (int(d.group(1)) if d else 99,
            int(m.group(1)) if m else 99, int(m.group(2)) if m else 0)


def main():
    # md/*/*.md 而不是 md/[0-9]*/*.md：后者会漏掉 md/目录/目录.md 里的图 0-1
    files = sys.argv[1:] or sorted(
        [path for part in range(1, 12) for path in glob.glob(os.path.join(ROOT, "md", str(part), "*.md"))]
        + [os.path.join(ROOT, "md", "目录", name) for name in ("导读.md", "面试冲刺.md", "第一篇导读.md", "阅读工具.md")]
        + [path for path in glob.glob(os.path.join(ROOT, "md", "篇首", "*.md"))
           if os.path.basename(path).split("_", 1)[0].isdigit()
           and int(os.path.basename(path).split("_", 1)[0]) <= 11], key=fkey)
    problems = []
    n_svg = n_cap = 0
    for f in files:
        t = open(f, encoding="utf-8").read()
        n_svg += t.count("<svg")
        n_cap += len(re.findall(r"<em>图 \d+-\d+：", t))
        check_file(f, problems)
    # 编号按篇聚合（跨文件连续）
    import collections
    per_ch = collections.defaultdict(list)
    for f in files:
        for a, b in re.findall(r"<em>图 (\d+)-(\d+)：", open(f, encoding="utf-8").read()):
            per_ch[int(a)].append(int(b))
    for ch, nums in sorted(per_ch.items()):
        if nums != sorted(set(nums)) or nums != list(range(1, len(nums) + 1)):
            problems.append("第 %d 篇图注编号不连续: %s" % (ch, nums))
    print("SVG %d 个，图注 %d 条" % (n_svg, n_cap))
    if problems:
        print("问题 %d:" % len(problems))
        for p in problems[:30]:
            print("  -", p)
        sys.exit(1)
    print("图规范自检通过")


if __name__ == "__main__":
    main()
