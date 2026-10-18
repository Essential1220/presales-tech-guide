"""把书拆成"可重建的三件套"，为"md 当正本、HTML 只生成"铺路：
  shell/head.html      第一个 <h2> 之前的一切（<head>、CSS、主题、侧栏脚本、书名 h1、目录）
  shell/conn/<下一节>.html   上一节结束到这一节 h2 之间的连接内容（每篇的 <h1>、篇导语、<hr />）
  shell/tail.html      最后一个 <hr /> 之后的脚本与收尾
  shell/MANIFEST.md    篇→节的顺序表（重建时按这个顺序拼）
正文本身仍在 md/<篇>/<节>.md，不动。
用法：python split_shell.py
"""
import os, re, shutil

BOOK = r"C:\Users\Administrator\Desktop\售前技术指南.html"
SHELL = "shell"
s = open(BOOK, encoding="utf-8").read()
shutil.rmtree(SHELL, ignore_errors=True)
os.makedirs(os.path.join(SHELL, "conn"), exist_ok=True)

h2 = [(m.start(), re.sub(r"<[^>]+>", "", m.group(2)).strip())
      for m in re.finditer(r"<h2 id='([^']*)'>(.*?)</h2>", s, re.S)]
first = h2[0][0]
last_start = h2[-1][0]
# 最后一节的结束 = 最后一个 <hr /> 之后
tail_pos = s.rfind("<hr />") + len("<hr />")

open(os.path.join(SHELL, "head.html"), "w", encoding="utf-8").write(s[:first])
open(os.path.join(SHELL, "tail.html"), "w", encoding="utf-8").write(s[tail_pos:])

# 连接内容：本节正文（含结尾 <hr />）之后 → 下一节 h2 之前。这里放着每篇的 <h1> 和篇导语。
bounds = [p for p, _ in h2] + [tail_pos]
rows = []
for i in range(len(h2) - 1):
    a_end = h2[i + 1][0]
    # 本节正文里已经含 <hr />，所以连接内容取"本节最后 </x> 之后到下一节 h2 之前"的原始片段
    seg = s[h2[i][0]:h2[i + 1][0]]
    m = re.search(r"<hr />\s*$", seg)
    cut = h2[i][0] + (m.end() if m else len(seg))
    conn = s[cut:a_end]
    nxt = h2[i + 1][1].split(" ")[0]
    if conn.strip():
        open(os.path.join(SHELL, "conn", nxt + ".html"), "w", encoding="utf-8").write(conn)
    rows.append((nxt, len(conn)))
# 最后一节之后的连接（指向 tail）
seg = s[h2[-1][0]:tail_pos]
m = re.search(r"<hr />\s*$", seg)
tailconn = s[h2[-1][0] + (m.end() if m else len(seg)):tail_pos]
if tailconn.strip():
    open(os.path.join(SHELL, "conn", "_tail.html"), "w", encoding="utf-8").write(tailconn)

with open(os.path.join(SHELL, "MANIFEST.md"), "w", encoding="utf-8") as f:
    f.write("节顺序（重建按此顺序拼接）\n\n")
    for _, t in h2:
        f.write(t + "\n")
    f.write("\n共 %d 节\n" % len(h2))

head = os.path.getsize(os.path.join(SHELL, "head.html"))
tail = os.path.getsize(os.path.join(SHELL, "tail.html"))
conns = os.listdir(os.path.join(SHELL, "conn"))
cb = sum(os.path.getsize(os.path.join(SHELL, "conn", c)) for c in conns)
print("head %d 字节｜tail %d 字节｜连接 %d 段共 %d 字节" % (head, tail, len(conns), cb))
print("有实内容的连接：", [c[:-5] for c in conns][:25])
