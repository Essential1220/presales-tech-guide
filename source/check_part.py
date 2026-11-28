import glob
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = os.path.dirname(os.path.abspath(__file__))
MD = os.path.join(ROOT, "md")
REPO = os.path.dirname(ROOT)
FORBIDDEN = ["面试真题", "p-exam", "售前最值钱", "客户追问", "一句话总结", "客户会议室",
             "三视角", "客户最关心", "拿下订单", "赢得客户", "降本增效话术",
             "读完可以试着回答", "合上书答两问", "自测与追问", "学完本章自检"]
ID_RE = re.compile(r"\{#([^}\s]+)\}|\bid=['\"]([^'\"]+)['\"]")


def ids_in(text):
    return {a or b for a, b in ID_RE.findall(text)}


def part_files(part, start=None, end=None):
    files = glob.glob(os.path.join(MD, str(part), f"{part}.*.md"))
    files = [f for f in files if (start is None or int(os.path.basename(f).split(".")[1]) >= start)
             and (end is None or int(os.path.basename(f).split(".")[1]) <= end)]
    return sorted(files, key=lambda f: int(os.path.basename(f).split(".")[1]))


def all_ids():
    out = set()
    for f in glob.glob(os.path.join(MD, "**", "*.md"), recursive=True):
        out |= ids_in(Path(f).read_text(encoding="utf-8"))
    return out


def baseline_path(part, start=None, end=None):
    suffix = f"_{start}_{end}" if start is not None else ""
    return os.path.join(tempfile.gettempdir(), f"presales_ids_part{part}{suffix}.txt")


def main():
    part = sys.argv[1]
    start = int(sys.argv[2]) if len(sys.argv) > 2 else None
    end = int(sys.argv[3]) if len(sys.argv) > 3 else None
    files = part_files(part, start, end)
    if not files:
        print(f"第 {part} 篇未找到指定范围的小节，检查失败")
        sys.exit(1)
    problems = []
    numbers = [int(os.path.basename(f).split(".")[1]) for f in files]
    expected = list(range(start if start is not None else 1,
                          (end if end is not None else max(numbers)) + 1))
    if numbers != expected:
        problems.append(f"小节编号缺失或不连续：实际 {numbers}，应为 {expected}")
    base = baseline_path(part, start, end)
    current = set()
    texts = {}
    id_files = {}
    for f in files:
        texts[f] = Path(f).read_text(encoding="utf-8")
        for left, right in ID_RE.findall(texts[f]):
            identifier = left or right
            if identifier in id_files:
                problems.append(f"锚点重复 #{identifier}：{id_files[identifier]} 与 {os.path.basename(f)}")
            else:
                id_files[identifier] = os.path.basename(f)
        current |= ids_in(texts[f])
    if not os.path.exists(base):
        Path(base).write_text("\n".join(sorted(current)), encoding="utf-8")
        print(f"已记录第 {part} 篇锚点基线 {len(current)} 个：{base}")
    known = all_ids()
    for f in files:
        name = os.path.basename(f)
        number = int(name.split(".")[1])
        t = texts[f]
        first = t.splitlines()[0] if t else ""
        if not first.startswith(f"## {part}.{number} "):
            problems.append(f"{name}: 首行应以 '## {part}.{number} ' 开头")
        if not re.search(r"\{#[^}]+\}\s*$", first):
            problems.append(f"{name}: 首行缺少锚点")
        if t.startswith("\ufeff"):
            problems.append(f"{name}: 含 UTF-8 BOM")
        if "\ufffd" in t:
            problems.append(f"{name}: 含替换字符 U+FFFD（乱码）{t.count(chr(0xfffd))} 处")
        source_notes = [line for line in t.splitlines()[:12]
                        if line.startswith((">", "**资料", "**来源"))]
        worklog_phrases = ("本地未找到", "本地课程资料目录", "三个外部工作目录",
                           "三个工作资料目录", "backups/md/", "原稿称参考《售前技术宝典》")
        for phrase in worklog_phrases:
            if any(phrase in line for line in source_notes):
                problems.append(f"{name}: 来源说明含编辑过程记录「{phrase}」，应改为可追溯资料与适用范围")
        for w in FORBIDDEN:
            if w in t:
                problems.append(f"{name}: 含禁用词「{w}」")
        if not t.rstrip().endswith("---"):
            problems.append(f"{name}: 结尾应为 ---")
        for href in re.findall(r"\]\((source/[^)\s]+)\)", t):
            if not os.path.exists(os.path.join(REPO, href.split("#")[0])):
                problems.append(f"{name}: 代码链接不存在 {href}")
        for anchor in re.findall(r"\]\(#([^)\s]+)\)|href=['\"]#([^'\"]+)['\"]", t):
            a = anchor[0] or anchor[1]
            if a not in known:
                problems.append(f"{name}: 站内锚点 #{a} 在全书中不存在")
    saved = set(Path(base).read_text(encoding="utf-8").split())
    lost = sorted(saved - current)
    if lost:
        problems.append(f"丢失原有锚点：{lost}")
    print(f"第 {part} 篇：{len(files)} 节，锚点 {len(current)} 个（基线 {len(saved)} 个）")
    if problems:
        print("发现问题：")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("检查通过")


if __name__ == "__main__":
    main()
