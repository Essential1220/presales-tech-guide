"""逐篇结构检查的失败检测回归测试。"""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import check_part


class PartCheckerTests(unittest.TestCase):
    def run_check(self, documents, baseline=None, arguments=("99",)):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            md = root / "md"
            part = md / "99"
            part.mkdir(parents=True)
            for name, text in documents.items():
                (part / name).write_text(text, encoding="utf-8")
            baseline_file = root / "baseline.txt"
            if baseline is not None:
                baseline_file.write_text(baseline, encoding="utf-8")
            output = io.StringIO()
            code = 0
            with patch.object(check_part, "MD", str(md)), \
                    patch.object(check_part, "REPO", str(root)), \
                    patch.object(check_part, "baseline_path", return_value=str(baseline_file)), \
                    patch.object(sys, "argv", ["check_part.py", *arguments]), \
                    contextlib.redirect_stdout(output):
                try:
                    check_part.main()
                except SystemExit as error:
                    code = error.code
            return code, output.getvalue(), baseline_file.exists()

    def test_valid_part_preserves_baseline_and_links(self):
        code, output, baseline_exists = self.run_check({
            "99.1.md": "## 99.1 一 {#first}\n\n[二](#second)\n\n---\n",
            "99.2.md": "## 99.2 二 {#second}\n\n---\n",
        }, "first\nsecond")
        self.assertEqual(code, 0, output)
        self.assertTrue(baseline_exists)

    def test_empty_part_does_not_create_successful_empty_baseline(self):
        code, output, baseline_exists = self.run_check({})
        self.assertNotEqual(code, 0, output)
        self.assertFalse(baseline_exists)

    def test_duplicate_ids_fail(self):
        code, output, _ = self.run_check({
            "99.1.md": "## 99.1 一 {#same}\n\n---\n",
            "99.2.md": "## 99.2 二 {#same}\n\n---\n",
        })
        self.assertNotEqual(code, 0, output)

    def test_missing_middle_section_fails(self):
        code, output, _ = self.run_check({
            "99.1.md": "## 99.1 一 {#one}\n\n---\n",
            "99.3.md": "## 99.3 三 {#three}\n\n---\n",
        })
        self.assertNotEqual(code, 0, output)

    def test_selftest_frames_fail(self):
        for phrase in ("读完可以试着回答", "合上书答两问", "自测与追问", "学完本章自检"):
            with self.subTest(phrase=phrase):
                code, output, _ = self.run_check({
                    "99.1.md": f"## 99.1 一 {{#one}}\n\n{phrase}\n\n---\n",
                })
                self.assertNotEqual(code, 0, output)

    def test_source_worklog_is_not_textbook_reference(self):
        code, output, _ = self.run_check({
            "99.1.md": "## 99.1 一 {#one}\n\n> 资料依据：本地未找到教材。\n\n---\n",
        })
        self.assertNotEqual(code, 0, output)

    def test_utf8_bom_fails(self):
        code, output, _ = self.run_check({"99.1.md": "\ufeff## 99.1 一 {#one}\n\n---\n"})
        self.assertNotEqual(code, 0, output)

    def test_lost_anchor_fails(self):
        code, output, _ = self.run_check({"99.1.md": "## 99.1 一 {#one}\n\n---\n"},
                                        "one\noriginal")
        self.assertNotEqual(code, 0, output)

    def test_valid_section_range_does_not_require_first_section(self):
        code, output, _ = self.run_check({
            "99.2.md": "## 99.2 二 {#two}\n\n---\n",
            "99.3.md": "## 99.3 三 {#three}\n\n---\n",
        }, arguments=("99", "2", "3"))
        self.assertEqual(code, 0, output)


if __name__ == "__main__":
    unittest.main()
