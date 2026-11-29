"""Regression tests: run all writes against temporary copies, never the live book."""
import html
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from urllib.parse import unquote, urlsplit

import build_html

SOURCE = Path(__file__).resolve().parent
TOOLS = ("sec_md.py", "export_md.py", "check_md2.py", "push_md.py")
GROUPS = ("机器学习基础", "深度学习", "大模型原理", "提示词与推理模型",
          "RAG", "微调与对齐", "Agent", "多模态", "评估与上线")


def visible(text):
    text = re.sub(r"<(script|style)\b.*?</\1>", "", text, flags=re.S)
    return re.sub(r"\s+", "", html.unescape(re.sub(r"<[^>]+>", "", text)))


def fixture():
    parts = ["<html><body><div>", "<h1 id='book'>书名</h1>"]
    for hid, title in (("d0-guide", "怎么读这本书：路线"),
                       ("d0-sprint", "面试冲刺：路线")):
        parts.append(f"<h2 id='{hid}'>{title}</h2><p>正文内容。</p><hr />")
    parts.append("<h3 id='d0-sprint-cards'>概念与选型速查</h3><p>合并后的速查内容。</p>")
    parts.append("<h2 id='d0-search-planning'>学习前的基础（一）：搜索与规划</h2><p>搜索规划基础。</p><hr />")
    parts.append("<h2 id='d0-knowledge-reasoning'>学习前的基础（二）：知识推理</h2><p>知识推理基础。</p><hr />")
    parts += ["<h1 id='第一篇人工智能基础篇'>第一篇</h1><p>篇首导读。</p>",
              "<h2 id='12-人工智能机器学习深度学习的关系'>1.1 AI、机器学习、深度学习：嵌套关系与选型分界</h2><p>第一节。</p><hr />",
              "<h1 id='independent'>独立篇章标题</h1><p>独立篇章说明。</p>",
              "<h2 id='21-test'>2.1 测试</h2><p>第二节。</p><hr />",
              "<h2 id='d0-tools'>阅读工具</h2><p>工具说明。</p><hr />",
              "<h1 id='附录高频题索引'>附录：高频题索引</h1><p>附录导读说明。</p>"]
    for n, group in enumerate(GROUPS, 1):
        parts.append(f"<h2 id='idx-{n}'>{group}</h2><p>题组正文 {n}。</p><hr />")
    parts += ["<p>&nbsp;</p>\n<p>&nbsp;</p></div></body>",
              "<script type='text/javascript'>const sentinel = 'tail';</script></html>"]
    return "\n".join(parts)


class BookNumbering(unittest.TestCase):
    def test_front_matter_has_two_pages_and_preserves_legacy_links(self):
        book = (SOURCE.parent / "index.html").read_text(encoding="utf-8")
        preface = book[book.index("<h2 id='d0-guide'>"):book.index("<h1 id='第一篇人工智能基础篇'>")]
        self.assertEqual(re.findall(r"<h2 id='([^']+)'", preface),
                         ["d0-guide", "d0-sprint", "d0-search-planning", "d0-knowledge-reasoning"])
        anchors = ("d0-route-a", "d0-rule", "d0-sprint-cards")
        for anchor in anchors:
            self.assertEqual(len(re.findall(rf"\bid=['\"]{anchor}['\"]", preface)), 1, anchor)
        for filename in ("导读.md", "面试冲刺.md"):
            md = (SOURCE / "md" / "目录" / filename).read_text(encoding="utf-8")
            title = md.splitlines()[0].split(" {#")[0][3:]
            self.assertIn(title, preface)
            self.assertNotRegex(md, r"自测|追问")
        self.assertFalse((SOURCE / "md" / "目录" / "面试冲刺-速记卡.md").exists())

    def test_narrow_sidebar_closes_with_left_position(self):
        shell = (SOURCE / "shell/head.html").read_text(encoding="utf-8")
        self.assertIn("body.ui-narrow #ui-side { left: calc(-1 * var(--side));", shell)
        self.assertIn("body.ui-narrow #ui-side.ui-open { left: 0;", shell)
        self.assertNotIn("body.ui-narrow #ui-side { transform: translateX(-100%);", shell)

    def test_source_part_and_section_numbers_are_continuous(self):
        numerals = "一 二 三 四 五 六 七 八 九 十 十一 十二 十三 十四 十五 十六 十七 十八 十九 二十 二十一 二十二".split()
        for part, numeral in enumerate(numerals, 1):
            intros = list((SOURCE / "md" / "篇首").glob(f"{part:02d}_*.md"))
            self.assertEqual(len(intros), 1)
            self.assertIn(f">第{numeral}篇：", intros[0].read_text(encoding="utf-8"))
            paths = sorted((SOURCE / "md" / str(part)).glob("*.md"),
                           key=lambda path: int(path.stem.split(".")[1]))
            self.assertTrue(paths)
            for section, path in enumerate(paths, 1):
                self.assertEqual(path.stem, f"{part}.{section}")
                self.assertRegex(path.read_text(encoding="utf-8"),
                                 rf"\A## {part}\.{section} ")

    def test_rendered_parts_and_sections_follow_source_numbers(self):
        book = (SOURCE.parent / "index.html").read_text(encoding="utf-8")
        numerals = "一 二 三 四 五 六 七 八 九 十 十一 十二 十三 十四 十五 十六 十七 十八 十九 二十 二十一 二十二".split()
        labels = [visible(raw) for raw in re.findall(r"<h1\b[^>]*>(.*?)</h1>", book, re.S)][1:]
        self.assertEqual(len(labels), 11)
        order = list(range(1, 12))
        for part, label in zip(order, labels):
            self.assertTrue(label.startswith(f"第{numerals[part - 1]}篇："), label)
        numbers = re.findall(r"<h2\b[^>]*>(\d+\.\d+) ", book)
        expected = [path.stem for part in order
                    for path in sorted((SOURCE / "md" / str(part)).glob("*.md"),
                                       key=lambda path: int(path.stem.split(".")[1]))]
        self.assertEqual(numbers, expected)
        markup = re.sub(r'<(?:script|style)\b[^>]*>.*?</(?:script|style)>', '', book, flags=re.S)
        ids = re.findall(r'\bid=[\"\x27]([^\"\x27]+)[\"\x27]', markup)
        self.assertEqual(len(ids), len(set(ids)))


class TerminologyFirstUse(unittest.TestCase):
    def test_first_use_has_a_local_chinese_explanation(self):
        examples = [('2/2.2.md', 'logits', '原始分数'), ('3/3.2.md', 'CUDA', '并行计算平台'),
                    ('3/3.3.md', 'GELU', '高斯误差线性单元'), ('3/3.3.md', 'SiLU', '线性单元'),
                    ('3/3.13.md', 'GQA', '分组查询注意力'), ('3/3.13.md', 'MQA', '多查询注意力'),
                    ('4/4.4.md', 'TTFT', '首词元延迟'), ('4/4.4.md', 'P95', '百分位数'),
                    ('4/4.12.md', 'ORM', '结果奖励模型'), ('4/4.12.md', 'PRM', '过程奖励模型'),
                    ('4/4.12.md', 'RLVR', '可验证奖励'), ('10/10.5.md', 'logprob', '对数概率'),
                    ('11/11.4.md', 'reducer', '状态归并函数'),
                    ('4/4.10.md', 'Schema', '结构约束'), ('10/10.2.md', 'actor', '策略模型'),
                    ('10/10.2.md', 'critic', '价值模型'), ('2/2.17.md', 'token', '词元')]
        for relative, term, meaning in examples:
            with self.subTest(section=relative, term=term):
                text = (SOURCE / 'md' / relative).read_text(encoding='utf-8')
                text = re.sub(r'<figure>.*?</figure>|```.*?```', '', text, flags=re.S)
                text = re.sub(r'^#{1,6} .*$', '', text, flags=re.M)
                first = re.search(r'(?<![A-Za-z0-9_])' + re.escape(term) + r'(?![A-Za-z0-9_])', text)
                self.assertIsNotNone(first)
                self.assertIn(meaning, text[max(0, first.start() - 80):first.end() + 180])


class CompanionCodeLinks(unittest.TestCase):
    def test_source_code_links_resolve_from_book_root(self):
        root = SOURCE.parent
        count = 0
        for path in (SOURCE / "md").rglob("*.md"):
            if path.name in {"INDEX.md", "README.md"}:
                continue
            for href in re.findall(r"\]\(([^)\s]+)\)", path.read_text(encoding="utf-8")):
                url = urlsplit(href)
                if url.scheme or url.netloc or not url.path.endswith(".py"):
                    continue
                count += 1
                with self.subTest(source=str(path.relative_to(SOURCE)), href=href):
                    target = (root / unquote(url.path)).resolve()
                    self.assertTrue(target.is_relative_to(root.resolve()), href)
                    self.assertTrue(target.is_file(), href)
        self.assertGreater(count, 0)

    def test_rendered_code_links_resolve_from_book_root(self):
        root = SOURCE.parent
        book = (root / "index.html").read_text(encoding="utf-8")
        count = 0
        for href in re.findall(r'''href=["']([^"']+)["']''', book):
            url = urlsplit(html.unescape(href))
            if url.scheme or url.netloc or not url.path.endswith(".py"):
                continue
            count += 1
            with self.subTest(href=href):
                target = (root / unquote(url.path)).resolve()
                self.assertTrue(target.is_relative_to(root.resolve()), href)
                self.assertTrue(target.is_file(), href)
        self.assertGreater(count, 0)


class BrowserEnvironment(unittest.TestCase):
    def test_environment_override_wins(self):
        with mock.patch.dict(os.environ, {"PLAYWRIGHT_BROWSER_EXECUTABLE": "/custom/chromium"}, clear=True):
            self.assertEqual(build_html.browser_executable(), "/custom/chromium")

    def test_windows_edge_candidate_is_used(self):
        candidate = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
        with mock.patch.dict(os.environ, {"ProgramFiles(x86)": r"C:\Program Files (x86)"}, clear=True), \
                mock.patch("build_html.os.name", "nt"), \
                mock.patch("build_html.os.path.isfile", side_effect=lambda path: path == candidate), \
                mock.patch("build_html.shutil.which", return_value=None):
            self.assertEqual(build_html.browser_executable(), candidate)

    def test_path_browser_is_used_on_linux(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch("build_html.os.name", "posix"), \
                mock.patch("build_html.shutil.which", side_effect=lambda name: "/usr/bin/chromium" if name == "chromium" else None):
            self.assertEqual(build_html.browser_executable(), "/usr/bin/chromium")

    def test_missing_browser_uses_playwright_bundle(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch("build_html.os.name", "posix"), \
                mock.patch("build_html.shutil.which", return_value=None):
            self.assertIsNone(build_html.browser_executable())


class MarkdownBoundaries(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.book = self.root / "index.html"
        self.original = fixture()
        self.book.write_text(self.original, encoding="utf-8")
        for name in TOOLS:
            code = (SOURCE / name).read_text(encoding="utf-8")
            if name == "sec_md.py":
                code = re.sub(r"^BOOK = .*", lambda _: "BOOK = " + repr(str(self.book)), code,
                              count=1, flags=re.M)
            (self.source / name).write_text(code, encoding="utf-8")

    def run_tool(self, name, *args):
        result = subprocess.run([sys.executable, str(self.source / name), *args],
                                cwd=self.source, capture_output=True, text=True,
                                encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_aligned_markdown_table_renders_as_a_table(self):
        md = self.source / "aligned.md"
        md.write_text("| Name | Value |\n| :--- | ---: |\n| sample | 2 |\n", encoding="utf-8")
        rendered = self.run_tool("sec_md.py", "write", "1.1", str(md))
        self.assertIn("<table>", rendered)
        self.assertIn("<td>2</td>", rendered)
        self.assertNotIn("---:", rendered)

    def test_display_math_is_one_block_and_round_trips(self):
        md = self.source / "math.md"
        md.write_text("## 1.1 Math {#12-人工智能机器学习深度学习的关系}\n\n$$\nx_1 < x_2 \\\\ y = \\frac{a}{b}\n$$\n\n---\n", encoding="utf-8")
        rendered = self.run_tool("sec_md.py", "write", "1.1", str(md))
        self.assertIn("<p class=\"md-math-block\">$$", rendered)
        self.assertIn("x_1 &lt; x_2", rendered)
        self.assertIn(r"\frac{a}{b}", rendered)
        self.assertNotIn("<p>$$</p>", rendered)
        self.book.write_text(rendered, encoding="utf-8")
        dumped = self.run_tool("sec_md.py", "dump", "1.1")
        self.assertIn("$$\nx_1 < x_2", dumped)
        self.assertIn(r"\frac{a}{b}", dumped)

    def test_validator_ignores_script_strings_but_rejects_real_untyped_code(self):
        for body, expected in (("<pre lang='python'>pass</pre><script>const fragment = '<pre>';</script>", 0),
                               ("<pre>pass</pre>", 1)):
            with self.subTest(body=body):
                self.book.write_text("<h2 id='demo'>Demo</h2>" + body, encoding="utf-8")
                result = subprocess.run([sys.executable, "-B", str(SOURCE / "validate_book.py"), str(self.book)],
                    cwd=SOURCE, capture_output=True, text=True, encoding="utf-8",
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

    def test_nested_list_export_preserves_links_and_visible_text(self):
        section = ("<h2 id='nested'>1.1 Nested</h2><ul><li><a href='#a'>Part A</a>"
                   "<ul><li><a href='#b'>Section B</a></li></ul></li>"
                   "<li><a href='#c'>Part C</a><ul><li>Section D</li></ul></li></ul>")
        self.book.write_text(section, encoding="utf-8")
        dumped = self.run_tool("sec_md.py", "dump", "1.1")
        md = self.source / "nested.md"
        md.write_text(dumped, encoding="utf-8")
        rendered = self.run_tool("sec_md.py", "write", "1.1", str(md))
        self.assertEqual(visible(rendered), visible(section))
        self.assertEqual(rendered.count("<ul>"), 3)
        self.assertEqual(rendered.count("<a href="), 3)

    def test_sec_dump_stops_before_independent_h1(self):
        dumped = self.run_tool("sec_md.py", "dump", "1.1")
        self.assertNotIn("独立篇章", dumped)
        self.assertNotIn("2.1", dumped)

    def test_preface_tools_and_independent_h1_round_trip(self):
        self.run_tool("export_md.py")
        self.run_tool("check_md2.py")
        self.assertTrue((self.source / "md" / "篇首" / "00_经典AI基础.md").is_file())
        self.assertTrue((self.source / "md" / "篇首" / "00_知识推理基础.md").is_file())
        self.run_tool("push_md.py", "导读", "冲刺", "基础一", "基础二", "第一篇", "1.1", "2.1", "工具", "--write")
        actual = self.book.read_text(encoding="utf-8")
        self.assertEqual(visible(actual), visible(self.original))
        independent = "<h1 id='independent'>独立篇章标题</h1><p>独立篇章说明。</p>"
        self.assertIn(independent, actual)
        self.assertEqual(actual[actual.index("<h1 id='附录"):],
                         self.original[self.original.index("<h1 id='附录"):])
        self.run_tool("check_md2.py")

    def test_preface_renaming_uses_anchors_not_title_prefixes(self):
        for old, new in (("怎么读这本书：路线", "全新标题 学习"),
                         ("面试冲刺：路线", "全新标题 准备")):
            self.original = self.original.replace(old, new)
        self.book.write_text(self.original, encoding="utf-8")
        self.run_tool("export_md.py")
        self.run_tool("check_md2.py")
        for key, filename in (("导读", "导读.md"), ("冲刺", "面试冲刺.md")):
            with self.subTest(key=key):
                md = (self.source / "md" / "目录" / filename).read_text(encoding="utf-8")
                self.assertEqual(self.run_tool("sec_md.py", "dump", key).strip(), md.strip())
        self.assertFalse((self.source / "md" / "目录" / "面试冲刺-速记卡.md").exists())
        self.run_tool("push_md.py", "导读", "冲刺", "--write")
        actual = self.book.read_text(encoding="utf-8")
        self.assertEqual(visible(actual), visible(self.original))
        self.assertIn("<h3 id='d0-sprint-cards'>", actual)
        self.run_tool("check_md2.py")

    def test_index_paths_survive_preface_renaming(self):
        script = (
            "import runpy, sys; from pathlib import Path; "
            "ns = runpy.run_path(sys.argv[1]); "
            "cases = [('d0-guide', '目录', '导读.md'), ('d0-sprint', '目录', '面试冲刺.md'), "
            "('d0-search-planning', '篇首', '00_经典AI基础.md'), "
            "('d0-knowledge-reasoning', '篇首', '00_知识推理基础.md')]; "
            "actual = [ns['md_path']('任意新标题', anchor)[0].relative_to(ns['REPO']) "
            "for anchor, _, _ in cases]; "
            "assert actual == [Path('source/md') / directory / name for _, directory, name in cases], actual"
        )
        result = subprocess.run([sys.executable, "-B", "-c", script,
                                 str(SOURCE.parent.parent / "generate_index.py")],
                                capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_appendix_export_push_preserves_intro_groups_and_tail(self):
        self.run_tool("export_md.py")
        intro = self.source / "md" / "目录" / "附录导读.md"
        self.assertTrue(intro.is_file(), "export must supply the appendix intro required by push")
        last = self.source / "md" / GROUPS[-1] / (GROUPS[-1] + ".md")
        self.assertNotIn("</div>", last.read_text(encoding="utf-8"))
        self.run_tool("push_md.py", "附录", "--write")
        actual = self.book.read_text(encoding="utf-8")
        self.assertEqual(visible(actual), visible(self.original))
        self.assertEqual(re.findall(r"<h[12] id='([^']+)'", actual),
                         re.findall(r"<h[12] id='([^']+)'", self.original))
        self.assertEqual(actual[actual.index("<p>&nbsp;</p>"):],
                         self.original[self.original.index("<p>&nbsp;</p>"):])
        self.run_tool("check_md2.py")

    def test_last_section_push_preserves_script_tail(self):
        text = self.original[:self.original.index("<h2 id='d0-tools")]
        text += "<script type='text/javascript'>const sentinel = 'tail';</script>"
        self.book.write_text(text, encoding="utf-8")
        self.run_tool("export_md.py")
        self.run_tool("push_md.py", "2.1", "--write")
        actual = self.book.read_text(encoding="utf-8")
        self.assertEqual(visible(actual), visible(text))
        self.assertTrue(actual.endswith("<script type='text/javascript'>const sentinel = 'tail';</script>"))


if __name__ == "__main__":
    unittest.main()
