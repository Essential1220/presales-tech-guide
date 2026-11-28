"""Regression tests for the character-pair BPE teaching example (not byte-level)."""

import importlib.util
import io
import subprocess
from contextlib import redirect_stdout
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve().parent / "code" / "c42_bpe.py"
IMPORT_CODE = (
    "import importlib.util, sys\n"
    f"spec = importlib.util.spec_from_file_location('bpe_example', {str(SCRIPT)!r})\n"
    "module = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(module)\n"
)


def run_python(*args):
    return subprocess.run(
        [sys.executable, "-B", "-X", "utf8", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )


class ImportTests(unittest.TestCase):
    def test_import_is_silent(self):
        result = run_python("-c", IMPORT_CODE)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "")

    def test_import_does_not_replace_stdout(self):
        result = run_python(
            "-c",
            "import sys\noriginal = sys.stdout\n" + IMPORT_CODE
            + "assert sys.stdout is original, 'import replaced stdout'\n",
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_import_supports_redirected_text_stdout(self):
        result = run_python(
            "-c",
            "import io, sys\nsys.stdout = io.StringIO()\noriginal = sys.stdout\n"
            + IMPORT_CODE
            + "assert sys.stdout is original\nassert original.getvalue() == ''\n",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "")


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("bpe_example", SCRIPT)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_body_three_merges_reduce_17_to_9(self):
        words = [list(w) for w in ["我喜欢", "我喜欢", "我喜欢学习", "苹果", "香蕉", "学习"]]
        self.assertEqual(sum(map(len, words)), 17)
        result = self.module.train_bpe(words, 3, show=False)
        self.assertEqual(result, [["我喜欢"], ["我喜欢"], ["我喜欢", "学习"],
                                  ["苹", "果"], ["香", "蕉"], ["学习"]])
        self.assertEqual(sum(map(len, result)), 9)

    def test_body_five_merges_reduce_17_to_7(self):
        words = [list(w) for w in ["我喜欢", "我喜欢", "我喜欢学习", "苹果", "香蕉", "学习"]]
        result = self.module.train_bpe(words, 5, show=False)
        self.assertEqual(result, [["我喜欢"], ["我喜欢"], ["我喜欢学习"],
                                  ["苹果"], ["香", "蕉"], ["学习"]])
        self.assertEqual(sum(map(len, result)), 7)

    def test_empty_input_and_single_tokens_stop_without_logging(self):
        for words in ([], [[]], [[], ["中"], ["😀"]]):
            with self.subTest(words=words):
                output = io.StringIO()
                with redirect_stdout(output):
                    result = self.module.train_bpe(words, 100)
                self.assertEqual(result, words)
                self.assertEqual(output.getvalue(), "")

    def test_zero_merges_keeps_original_tokens(self):
        words = [list("我喜欢"), list("aaaaa")]
        self.assertEqual(self.module.train_bpe(words, 0, show=False), words)

    def test_repeated_overlapping_pair_counts_all_but_merges_nonoverlapping(self):
        output = io.StringIO()
        with redirect_stdout(output):
            result = self.module.train_bpe([list("aaaaa")], 1)
        self.assertEqual(result, [["aa", "aa", "a"]])
        self.assertEqual(output.getvalue(), "第 1 次合并: (a, a) 频次=4 → 新 token「aa」\n")
        self.assertEqual(self.module.train_bpe([list("aaaaa")], 2, show=False),
                         [["aaaa", "a"]])

    def test_tied_pair_uses_first_encountered_pair(self):
        self.assertEqual(self.module.train_bpe([list("ababa")], 1, show=False),
                         [["ab", "ab", "a"]])

    def test_merges_never_cross_word_boundaries(self):
        self.assertEqual(self.module.train_bpe([["a"], ["b"]], 100, show=False),
                         [["a"], ["b"]])

    def test_excess_rounds_stop_after_available_pairs(self):
        output = io.StringIO()
        with redirect_stdout(output):
            result = self.module.train_bpe([list("abc")], 100)
        self.assertEqual(result, [["abc"]])
        self.assertEqual(len(output.getvalue().splitlines()), 2)

    def test_show_false_is_silent(self):
        output = io.StringIO()
        with redirect_stdout(output):
            result = self.module.train_bpe([list("abab")], 2, show=False)
        self.assertEqual(result, [["abab"]])
        self.assertEqual(output.getvalue(), "")

    def test_unicode_and_whitespace_codepoints_are_preserved_per_word(self):
        # No normalization, grapheme segmentation, whitespace stripping, or byte encoding.
        texts = ["我喜欢学习", "😀😀👩\u200d💻", "e\u0301é e\u0301", " \t\n中 😀\r\n ", "", "aaaaa"]
        for rounds in (0, 1, 2, 3, 5, 100):
            with self.subTest(rounds=rounds):
                result = self.module.train_bpe([list(s) for s in texts], rounds, show=False)
                self.assertEqual(len(result), len(texts))
                for original, tokens in zip(texts, result):
                    restored = "".join(tokens)
                    self.assertEqual(restored, original)
                    self.assertEqual(list(map(ord, restored)), list(map(ord, original)))

    def test_input_is_not_modified_or_aliased(self):
        for rounds in (0, 1, 5, 100):
            with self.subTest(rounds=rounds):
                words = [list("我喜欢"), list("aaaaa"), []]
                original = [w[:] for w in words]
                result = self.module.train_bpe(words, rounds, show=False)
                self.assertEqual(words, original)
                self.assertIsNot(result, words)
                for before, after in zip(words, result):
                    self.assertIsNot(before, after)
                result[0].append("changed")
                self.assertEqual(words, original)


# Captured from the original CLI before moving its demonstration into main().
EXPECTED_CLI = """=== 正文版：6 个词合并 3 次 ===
初始（按字切）: ['我|喜|欢', '我|喜|欢', '我|喜|欢|学|习', '苹|果', '香|蕉', '学|习'] 共 17 个 token
第 1 次合并: (我, 喜) 频次=3 → 新 token「我喜」
第 2 次合并: (我喜, 欢) 频次=3 → 新 token「我喜欢」
第 3 次合并: (学, 习) 频次=2 → 新 token「学习」
3 次合并后: ['我喜欢', '我喜欢', '我喜欢|学习', '苹|果', '香|蕉', '学习'] 共 9 个 token

=== 改哪会坏：合并次数 3 → 5 ===
初始（按字切）: ['我|喜|欢', '我|喜|欢', '我|喜|欢|学|习', '苹|果', '香|蕉', '学|习'] 共 17 个 token
第 1 次合并: (我, 喜) 频次=3 → 新 token「我喜」
第 2 次合并: (我喜, 欢) 频次=3 → 新 token「我喜欢」
第 3 次合并: (学, 习) 频次=2 → 新 token「学习」
第 4 次合并: (我喜欢, 学习) 频次=1 → 新 token「我喜欢学习」
第 5 次合并: (苹, 果) 频次=1 → 新 token「苹果」
5 次合并后: ['我喜欢', '我喜欢', '我喜欢学习', '苹果', '香|蕉', '学习'] 共 7 个 token

=== 换个数：苹果出现两次（7 个词） ===
初始（按字切）: ['我|喜|欢', '我|喜|欢', '我|喜|欢|学|习', '苹|果', '苹|果', '香|蕉', '学|习'] 共 19 个 token
第 1 次合并: (我, 喜) 频次=3 → 新 token「我喜」
第 2 次合并: (我喜, 欢) 频次=3 → 新 token「我喜欢」
第 3 次合并: (学, 习) 频次=2 → 新 token「学习」
3 次合并后: ['我喜欢', '我喜欢', '我喜欢|学习', '苹|果', '苹|果', '香|蕉', '学习'] 共 11 个 token

=== 换个数：同一句写法的频次效应（我喜欢学习 出现两次） ===
初始（按字切）: ['我|喜|欢', '我|喜|欢', '我|喜|欢|学|习', '我|喜|欢|学|习', '苹|果', '香|蕉', '学|习'] 共 22 个 token
第 1 次合并: (我, 喜) 频次=4 → 新 token「我喜」
第 2 次合并: (我喜, 欢) 频次=4 → 新 token「我喜欢」
第 3 次合并: (学, 习) 频次=3 → 新 token「学习」
3 次合并后: ['我喜欢', '我喜欢', '我喜欢|学习', '我喜欢|学习', '苹|果', '香|蕉', '学习'] 共 11 个 token

=== 换个数：英文语料 low low low lower widest newest ===
初始（按字切）: ['l|o|w| |l|o|w| |l|o|w| |l|o|w|e|r| |w|i|d|e|s|t| |n|e|w|e|s|t'] 共 31 个 token
第 1 次合并: (l, o) 频次=4 → 新 token「lo」
第 2 次合并: (lo, w) 频次=4 → 新 token「low」
第 3 次合并: (low,  ) 频次=3 → 新 token「low 」
第 4 次合并: (low , low ) 频次=2 → 新 token「low low 」
4 次合并后: ['low low |low |low|e|r| |w|i|d|e|s|t| |n|e|w|e|s|t'] 共 19 个 token

=== 改哪会坏：most_common(2) ===
第 1 轮同时合并 [('我', '喜'), ('喜', '欢')] → ['我喜|欢', '我喜|欢', '我喜|欢|学|习', '苹|果', '香|蕉', '学|习'] 共 14 个 token
第 2 轮同时合并 [('我喜', '欢'), ('学', '习')] → ['我喜欢', '我喜欢', '我喜欢|学习', '苹|果', '香|蕉', '学习'] 共 9 个 token
第 3 轮同时合并 [('我喜欢', '学习'), ('苹', '果')] → ['我喜欢', '我喜欢', '我喜欢学习', '苹果', '香|蕉', '学习'] 共 7 个 token
"""


class CliTests(unittest.TestCase):
    def test_cli_matches_original_complete_output(self):
        result = run_python(str(SCRIPT))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertEqual(result.stdout, EXPECTED_CLI)


if __name__ == "__main__":
    unittest.main()
