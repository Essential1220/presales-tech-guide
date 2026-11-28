"""Forward teaching variants: CNN, scaling, embeddings, attention and context toys."""
import contextlib
import io
from pathlib import Path
import runpy
import subprocess
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class ForwardExampleVariantTests(unittest.TestCase):
    def run_script(self, relative):
        result = subprocess.run(
            [sys.executable, "-B", f"source/code/{relative}"],
            cwd=ROOT, capture_output=True, encoding="utf-8", timeout=60,
            env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_cnn_removed_residual_also_removes_shortcut_parameters(self):
        out = self.run_script("c37_variants.py")
        self.assertIn("标准（有残差）        参数 14,528", out)
        self.assertIn("删掉残差相加         参数 13,952", out)
        self.assertIn("bias=True      参数 14,624", out)
        self.assertIn("padding=0: 特征图 (1, 32, 6, 6)", out)

    def test_self_supervised_variant_prints_four_pairs(self):
        out = self.run_script("c314_variants.py")
        self.assertIn("正文口径复跑（4 行输出）", out)
        self.assertIn("白送 4 道训练题", out)
        self.assertNotIn("7 行输出", out)

    def test_scaling_variants_match_continuous_optimum_formula(self):
        out = self.run_script("c411_variants.py")
        self.assertIn("最优 L=1.8235", out)
        self.assertIn("理论 (B/A)^(1/α)=  0.0170", out)
        self.assertIn("权重和=1.10", out)
        self.assertIn("ZeroDivisionError", out)

    def test_embedding_uses_local_windows_and_reports_dimension_effect(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            state = runpy.run_path(str(ROOT / "source/code/c42_embed.py"))
        self.assertEqual(len(state["vocab"]), 88)
        self.assertTrue(np.allclose(state["co"], state["co"].T))
        self.assertIn("悟空 vs 行者   : 0.733", output.getvalue())
        self.assertIn("[C 窗口±1]", output.getvalue())
        self.assertIn("[C 窗口±3]", output.getvalue())

    def test_attention_rows_are_normalized_and_outputs_weighted(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            state = runpy.run_path(str(ROOT / "source/code/c45_attn.py"))
        np.testing.assert_allclose(state["weights"].sum(axis=1), 1.0)
        np.testing.assert_allclose(state["out"], state["weights"] @ state["V"])
        self.assertIn("[0.33 0.31 0.17 0.19]", output.getvalue())

    def test_model_selection_variants_keep_fixed_score_boundary(self):
        out = self.run_script("c410_variants.py")
        self.assertIn("固定次数模拟评估", out)
        self.assertIn("真实-group", out)
        self.assertIn("不是真实模型调用", out)

    def test_context_variants_separate_weight_from_cost(self):
        out = self.run_script("c413_variants.py")
        self.assertIn("配对数仅是 dense 全序列量级", out)
        self.assertIn("低估 99.20%", out)
        self.assertIn("偏差 +391.8%", out)


if __name__ == "__main__":
    unittest.main()
