"""1.9 统计示例的数值、独立/配对口径与根目录 CLI 回归测试。"""
import contextlib
import io
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parent.parent
STATISTICS = ROOT / "source/code/1/1.9_statistics.py"
VARIANTS = ROOT / "source/code/1/1.9_comparison_variants.py"


def load_script(path):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        functions = runpy.run_path(str(path))
    return functions, output.getvalue()


class StatisticsCodeTests(unittest.TestCase):
    def test_book_and_readme_link_to_current_runnable_paths(self):
        chapter = (ROOT / "source/md/1/1.9.md").read_text(encoding="utf-8")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for path in (STATISTICS, VARIANTS):
            relative = path.relative_to(ROOT).as_posix()
            with self.subTest(script=path.name):
                self.assertIn(f"]({relative})", chapter)
                self.assertIn(f"python {relative}", chapter)
                self.assertIn(f"]({relative})", readme)

    def test_imports_are_silent(self):
        for path in (STATISTICS, VARIANTS):
            with self.subTest(script=path.name):
                _, output = load_script(path)
                self.assertEqual(output, "")

    def test_wald_interval_matches_single_proportion(self):
        functions, _ = load_script(STATISTICS)
        lo, hi = functions["wald_interval"](820, 1000)
        self.assertAlmostEqual(lo, 0.7961878148839717)
        self.assertAlmostEqual(hi, 0.8438121851160283)
        lo4, hi4 = functions["wald_interval"](3280, 4000)
        self.assertAlmostEqual(hi4 - lo4, (hi - lo) / 2)

    def test_sample_size_rounds_up_and_meets_half_width(self):
        functions, _ = load_script(STATISTICS)
        for half_width, expected in ((0.02, 1418), (0.01, 5671), (0.005, 22681)):
            with self.subTest(half_width=half_width):
                n = functions["required_sample_size"](0.82, half_width)
                self.assertEqual(n, expected)
                self.assertIsInstance(n, int)
                self.assertLessEqual(1.96 * math.sqrt(0.82 * 0.18 / n), half_width)
                self.assertGreater(1.96 * math.sqrt(0.82 * 0.18 / (n - 1)), half_width)

    def test_independent_ztest_uses_pooled_standard_error(self):
        functions, _ = load_script(VARIANTS)
        z, p_value = functions["ztest"](0.82, 0.80, 1000, 1000)
        self.assertAlmostEqual(z, 1.1399759467612823)
        self.assertAlmostEqual(p_value, 0.25429632221698917)
        # 不等样本量时，合并比例必须按各组样本量加权。
        z, p_value = functions["ztest"](0.82, 0.75, 1000, 2000)
        pooled = 2320 / 3000
        self.assertAlmostEqual(z, 0.07 / math.sqrt(pooled * (1 - pooled) * 0.0015))
        reverse_z, reverse_p = functions["ztest"](0.75, 0.82, 2000, 1000)
        self.assertAlmostEqual(reverse_z, -z)
        self.assertAlmostEqual(reverse_p, p_value)

    def test_extreme_tail_remains_positive(self):
        functions, _ = load_script(VARIANTS)
        # 旧版 1-CDF 在这里消成 0；erfc 应保留约 4.19e-30。
        _, p_value = functions["ztest"](0.82, 0.80, 100000, 100000)
        self.assertGreater(p_value, 0)
        self.assertTrue(math.isclose(p_value, 4.1927587229105125e-30, rel_tol=1e-8))
        _, book_p = functions["ztest"](0.82, 0.80, 40000, 40000)
        self.assertTrue(math.isclose(book_p, 5.601727260477899e-13, rel_tol=1e-8))

    def test_paired_tables_use_uncorrected_mcnemar(self):
        functions, _ = load_script(STATISTICS)
        for b, c, expected_chi2, expected_p in (
            (30, 10, 10, 0.001565402258002549),
            (210, 190, 1, 0.31731050786291415),
        ):
            with self.subTest(b=b, c=c):
                chi2, p_value = functions["mcnemar"](b, c)
                self.assertEqual(chi2, expected_chi2)
                self.assertAlmostEqual(p_value, expected_p)
                self.assertEqual(functions["mcnemar"](c, b), (chi2, p_value))
        self.assertEqual(functions["mcnemar"](0, 0), (0.0, 1.0))

    def test_multiple_comparisons_are_independent_one_sided_exceedances(self):
        functions, _ = load_script(STATISTICS)
        probability = functions["independent_exceedance_probability"]
        self.assertAlmostEqual(probability(1), 0.02275013194817922)
        self.assertAlmostEqual(probability(20), 0.3688793224190855)
        self.assertAlmostEqual(probability(100), 0.8998705002115753)
        self.assertEqual(probability(0), 0.0)

    def test_head_metrics_share_the_same_pool(self):
        functions, _ = load_script(STATISTICS)
        head_metrics = functions["head_metrics"]
        for caught, precision, recall, lift in (
            (140, 0.14, 140 / 360, 3.888888888888889),
            (50, 0.05, 50 / 360, 1.388888888888889),
            (70, 0.07, 70 / 360, 1.9444444444444444),
        ):
            with self.subTest(caught=caught):
                metrics = head_metrics(10000, 360, 1000, caught)
                self.assertEqual(metrics["base_rate"], 0.036)
                self.assertEqual(metrics["precision"], precision)
                self.assertAlmostEqual(metrics["recall"], recall)
                self.assertAlmostEqual(metrics["lift"], lift)
                self.assertNotIn("ks", metrics)

    def test_invalid_counts_and_undefined_statistics_are_rejected(self):
        functions, _ = load_script(STATISTICS)
        for name, args in (
            ("wald_interval", (1, 0)),
            ("wald_interval", (11, 10)),
            ("required_sample_size", (0.82, 0)),
            ("ztest", (0, 0, 100, 100)),
            ("ztest", (0.82, 0.80, 0, 100)),
            ("mcnemar", (-1, 10)),
            ("head_metrics", (10000, 0, 1000, 0)),
            ("head_metrics", (10000, 360, 1000, 361)),
            ("head_metrics", (100, 90, 20, 0)),
        ):
            with self.subTest(function=name, args=args):
                with self.assertRaises(ValueError):
                    functions[name](*args)

    def test_cli_supports_windows_gbk_output(self):
        for path in (STATISTICS, VARIANTS):
            with self.subTest(script=path.name):
                result = subprocess.run(
                    [sys.executable, "-S", str(path.relative_to(ROOT))],
                    cwd=ROOT, capture_output=True,
                    env={**os.environ, "PYTHONIOENCODING": "gbk", "PYTHONDONTWRITEBYTECODE": "1"},
                    timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stderr.decode("gbk"))

    def test_scripts_run_from_repository_root_without_site_packages(self):
        for path in (STATISTICS, VARIANTS):
            with self.subTest(script=path.name):
                result = subprocess.run(
                    [sys.executable, "-S", str(path.relative_to(ROOT))],
                    cwd=ROOT, capture_output=True, encoding="utf-8",
                    env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"},
                    timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("同一批", result.stdout)
                self.assertIn("3.8889", result.stdout)
                self.assertIn("1.3889", result.stdout)
                if path == VARIANTS:
                    self.assertIn("1.9444", result.stdout)
                else:
                    self.assertIn("5,671", result.stdout)
                    self.assertIn("0.0015654", result.stdout)
                    self.assertIn("0.317311", result.stdout)
                    self.assertIn("5.60173e-13", result.stdout)
                self.assertNotRegex(result.stdout, r"KS [0-9]")


if __name__ == "__main__":
    unittest.main()
