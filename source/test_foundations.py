"""学习前经典 AI 基础章节的结构、数字与入口回归测试。"""

import ast
import re
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parent
TEXT_PATH = SOURCE / "md" / "篇首" / "00_经典AI基础.md"


class FoundationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = TEXT_PATH.read_text(encoding="utf-8") + "\n" + (
            SOURCE / "md" / "篇首" / "00_知识推理基础.md").read_text(encoding="utf-8")

    def test_two_sections_preserve_ids_and_endings(self):
        self.assertEqual(re.findall(r"^## .*?\{#([^}]+)\}", self.text, re.MULTILINE),
                         ["d0-search-planning", "d0-knowledge-reasoning"])
        self.assertEqual(self.text.count("### 本节回顾"), 2)
        self.assertTrue(self.text.rstrip().endswith("---"))
        self.assertNotIn("\ufffd", self.text)

    def test_route_costs_are_correct(self):
        self.assertEqual(1 + 4, 5)
        self.assertEqual(1 + 1 + 5, 7)
        self.assertIn("A → C → D，共 5 分钟", self.text)
        self.assertIn("C → B → D 的 `1 + 1 + 5 = 7` 分钟", self.text)

    def test_no_selftest_or_calculus_preface(self):
        for phrase in ("读完可以试着回答", "合上书", "微积分", "线性代数"):
            with self.subTest(phrase=phrase):
                self.assertNotIn(phrase, self.text)

    def test_course_reference_and_toc_links_exist(self):
        self.assertIn("https://stanford-cs221.github.io/spring2026/", self.text)
        toc = (SOURCE / "md" / "目录" / "目录.md").read_text(encoding="utf-8")
        self.assertIn("href='#d0-search-planning'", toc)
        self.assertIn("href='#d0-knowledge-reasoning'", toc)

    def test_build_includes_foundations_before_parts(self):
        build = (SOURCE / "build_html.py").read_text(encoding="utf-8")
        marker = 'parts.append(md_to_html(open(foundations_path, encoding="utf-8").read()))'
        self.assertIn('("00_经典AI基础.md", "00_知识推理基础.md")', build)
        self.assertIn(marker, build)
        self.assertLess(build.index(marker), build.index("    for part in order:", build.index(marker)))

    def test_llm_path_precedes_cloud_in_build_and_toc(self):
        build = (SOURCE / "build_html.py").read_text(encoding="utf-8")
        tree = ast.parse(build)
        orders = [ast.literal_eval(node.value) for node in ast.walk(tree)
                  if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == "order"
                          for target in node.targets)]
        self.assertEqual(orders, [list(range(1, 12))])
        toc = (SOURCE / "md" / "目录" / "目录.md").read_text(encoding="utf-8")
        self.assertNotIn("href='#第十九篇售前实战篇'", toc)
        self.assertNotIn("href='#第十一篇云计算篇'", toc)
        self.assertIn("href='#第二十二篇agent动手篇'", toc)
        self.assertIn("h` 不高估真实最低剩余代价", self.text)


if __name__ == "__main__":
    unittest.main()
