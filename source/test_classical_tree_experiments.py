"""Decision-tree and ensemble teaching experiments; CPU only, fixed synthetic data."""
import contextlib
import itertools
import math
import re
import io
from pathlib import Path
import runpy
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class TreeNumericalInvariantTests(unittest.TestCase):
    """Run just the affected small experiments, not the forest benchmarks."""

    def test_six_point_parent_gini_matches_class_frequencies(self):
        source = (ROOT / "source/code/c25_variants.py").read_text(encoding="utf-8")
        state = {"np": np}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(source[source.index("Xs = np.array"):], state)
        counts = np.bincount(state["ys"])
        expected = 1 - np.sum((counts / counts.sum()) ** 2)
        self.assertAlmostEqual(state["H0"], expected, places=14)
        self.assertEqual(expected, 0.5)

    def test_six_point_displayed_thresholds_match_actual_split_midpoints(self):
        source = (ROOT / "source/code/c25_variants.py").read_text(encoding="utf-8")
        state, output = {"np": np}, io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(source[source.index("Xs = np.array"):], state)
        displayed = [float(t) for t in re.findall(r"阈值 ([\d.]+):", output.getvalue())]
        expected = (state["Xs"][:-1, 0] + state["Xs"][1:, 0]) / 2
        np.testing.assert_allclose(displayed, expected, rtol=0, atol=1e-15)

    def test_bootstrap_theory_labels_match_exact_sample_enumeration(self):
        source = (ROOT / "source/code/c214_variants.py").read_text(encoding="utf-8")
        block = source[source.index('print("\\n== ④'):source.index('print("\\n== ⑤')]
        # Small n permits exhaustive enumeration of every equally likely draw.
        block = block.replace("(10, 100, 1000)", "(2, 3, 4, 10, 100, 1000)")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(block, {"np": np})
        rows = re.findall(r"n=\s*(\d+):.*?进袋比例均值=([\d.]+).*?袋外=([\d.]+).*?"
                          r"理论 袋外/进袋 ([\d.]+) / ([\d.]+)", output.getvalue())
        self.assertEqual(len(rows), 6)
        for n, measured_in, measured_out, theory_out, theory_in in rows:
            n = int(n)
            if n <= 4:
                samples = list(itertools.product(range(n), repeat=n))
                expected_out = sum(0 not in draw for draw in samples) / len(samples)
            else:
                expected_out = math.exp(n * math.log1p(-1 / n))
            with self.subTest(n=n):
                self.assertAlmostEqual(float(theory_out), expected_out, delta=0.00005)
                self.assertAlmostEqual(float(theory_in), 1 - expected_out, delta=0.00005)
                # Sampling uncertainty is not the tolerance for the exact theory.
                self.assertAlmostEqual(float(measured_out), expected_out, delta=0.02)
                self.assertAlmostEqual(float(measured_in), 1 - expected_out, delta=0.02)


class TreeExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outputs = {}
        for name in ("c25_book.py", "c25_variants.py", "c26_variants.py", "c27_variants.py", "c214_variants.py", "c23_variants.py"):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                runpy.run_path(str(ROOT / "source/code" / name))
            cls.outputs[name] = output.getvalue()

    def test_depth_and_scaling_reproduce_documented_values(self):
        out = self.outputs["c25_book.py"]
        for depth, accuracy in ((1, "0.807"), (2, "0.877"), (4, "0.988"), (8, "1.000")):
            self.assertIn(f"树深度 {depth}: 训练准确率 {accuracy}", out)
        self.assertIn("原始 特征1 阈值 0.4370 | 缩放后 特征1 阈值 437.03", out)
        self.assertIn("400 个样本预测完全一致: True", out)
        out = self.outputs["c25_variants.py"]
        self.assertIn("两列分别放大后：根切分 特征1 阈值437.03", out)
        self.assertIn("只放大第 1 列 → 根切分 特征1 阈值43.70", out)
        self.assertIn("depth= 6  训练=1.000", out)
        self.assertIn("depth= 6  训练=0.923  测试=0.867  差=+0.056", out)
        self.assertIn("sklearn=0.988 手写=0.988", out)
        self.assertIn("阈值 0.20: 左1个", out)
        self.assertIn("阈值 0.85: 左5个", out)
        self.assertNotIn("阈值 0.10: 左1个", out)

    def test_pruning_and_noise_tables_match_actual_runs(self):
        out = self.outputs["c26_variants.py"]
        self.assertRegex(out, r"不限深\s+100\.00%\s+79\.75%\s+10\s+7")
        self.assertIn("6    95.83%    75.25%     9       6", out)
        self.assertIn("flip=8 深度100: 训练=100.00% 测试= 68.75% 叶数=12", out)
        self.assertIn("训练 200 条：不限深 训练=100.00% 测试= 98.25% 叶数=10", out)
        self.assertIn("α=0.05 : 叶数=  2 深度= 1 训练= 83.33% 测试= 96.75%", out)
        self.assertIn("临界 α = Δ误差/Δ叶数 = 3/7 = 0.4286", out)

    def test_independent_average_variance_and_correlated_floor(self):
        out = self.outputs["c27_variants.py"]
        self.assertIn("平均袋外样本数 = 3.51 / 10", out)
        self.assertIn("单模型方差 = 1.004", out)
        self.assertIn("     1    0.99662    1.00000", out)
        self.assertIn("  1000    0.00100    0.00100", out)
        self.assertIn("等相关且等方差", out)
        self.assertIn("共同项标准差 √ρ", out)
        self.assertIn("单棵深树         子集  60 条：平均抖动 sd=0.2374", out)
        self.assertIn("随机森林300      子集  60 条：平均抖动 sd=0.1085", out)
        self.assertIn("GBDT 200×浅   子集  60 条：平均抖动 sd=0.1735", out)
        self.assertIn("但投票后的残差²均值 = 7.690", out)

    def test_correlation_generator_has_unit_variance_and_requested_covariance(self):
        for rho in (0.0, 0.2, 0.5, 0.8, 0.95):
            with self.subTest(rho=rho):
                rng = np.random.default_rng(123)
                common = rng.normal(0, np.sqrt(rho), size=(20000, 1))
                noise = rng.normal(0, 1, size=(20000, 8))
                predictions = common + np.sqrt(1 - rho) * noise
                np.testing.assert_allclose(predictions.var(axis=0), 1.0, atol=0.03)
                covariance = np.cov(predictions, rowvar=False)
                off_diagonal = covariance[~np.eye(8, dtype=bool)]
                np.testing.assert_allclose(np.diag(covariance), 1.0, atol=0.03)
                np.testing.assert_allclose(off_diagonal, rho, atol=0.03)

    def test_correlation_generator_matches_equal_variance_formula(self):
        import re

        out = self.outputs["c27_variants.py"]
        for rho in (0.0, 0.2, 0.5, 0.8, 0.95):
            with self.subTest(rho=rho):
                match = re.search(
                    rf"^\s*{re.escape(str(rho))}\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$",
                    out, re.MULTILINE,
                )
                self.assertIsNotNone(match)
                values = [float(value) for value in match.groups()]
                self.assertLess(abs(values[3] - values[4]), 0.05)
        for rho, measured in ((0.2, 0.2068), (0.5, 0.4884), (0.95, 0.9894)):
            self.assertIn(f"{rho:>6.1f}", out)
            self.assertIn(f"{measured:.4f}", out)

    def test_tree_ensemble_extrapolation_and_handwritten_boosting(self):
        out = self.outputs["c214_variants.py"]
        self.assertIn("1 轮：手写 MSE=1.1497  sklearn MSE=1.1497", out)
        self.assertIn("5 轮：手写 MSE=0.0250  sklearn MSE=0.0250", out)
        self.assertIn("分层 80 条训练、70 条留出", out)
        self.assertIn("留出准确率=1.000", out)
        self.assertNotIn("前 80 条训练", out)
        self.assertIn("对无噪声条件均值的偏差²", out)
        self.assertIn("有限 25 批的预测方差", out)
        self.assertIn("有限 n 理论 袋外/进袋 0.3487 / 0.6513", out)
        self.assertIn("真值 y=2x：x=3 → 6.0", out)

    def test_optimizer_reproduces_steps_and_calls_convergence_not_stagnation(self):
        out = self.outputs["c23_variants.py"]
        self.assertIn("AdaGrad   lr=2        第 5616 步到位", out)
        self.assertIn("RMSProp   lr=0.002    第 26109 步到位", out)
        self.assertIn("Adam      lr=0.1      第 3497 步到位", out)
        self.assertIn("GD        lr=0.1      第 19 步到位", out)
        self.assertIn("理论比值 (1-β1)/sqrt(1-β2) = 3.1623", out)
        self.assertIn("合成放大=6.5279", out)
        self.assertIn("第100000步 AdaGrad 步幅=0.003162  RMSProp 步幅=1.000000", out)
        self.assertIn("接近最小二乘解，不是缺陷", out)
        self.assertIn("闭式解 W = [ 2.3621 -8.1339 67.1555]  loss = 187.11", out)
        self.assertNotIn("证明后期停滞", out)

    def test_rope_uses_vector_rotation_not_coordinate_axis_rotation(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            state = runpy.run_path(str(ROOT / "source/code/c314_rope.py"))
        rot = state["rot"]
        q = np.array([1.0, 0.5])
        k = np.array([-0.3, 1.2])
        theta = 10000 ** (-4 / 16)
        rotated_q = rot(q, 3 * theta)
        rotated_k = rot(k, theta)
        shifted_q = rot(q, 30 * theta)
        shifted_k = rot(k, 28 * theta)
        self.assertAlmostEqual(float(np.linalg.norm(rotated_q)), float(np.linalg.norm(q)))
        self.assertAlmostEqual(float(rotated_q @ rotated_k), float(shifted_q @ shifted_k))
        self.assertAlmostEqual(float(rot(q, 0.3)[0]), 0.8075763857949362)
        self.assertEqual(output.getvalue().count("0.562224"), 3)


if __name__ == "__main__":
    unittest.main()
