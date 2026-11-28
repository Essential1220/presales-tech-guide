"""Cross-validation, preprocessing, clustering and PCA teaching examples."""
import ast
import contextlib
import io
from pathlib import Path
import runpy
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class ClusteringPcaInvariantTests(unittest.TestCase):
    def test_center_display_preserves_complete_rows_sorted_by_first_coordinate(self):
        source = (ROOT / "source/code/c212_variants.py").read_text(encoding="utf-8")
        display = next(node for node in ast.parse(source).body
                       if isinstance(node, ast.Expr) and "手写 centers" in ast.get_source_segment(source, node))
        # Opposite coordinate orders expose the fictitious rows of axis=0 sorting.
        centers = np.array([[9.0, 2.3], [1.2, 1.5], [7.3, 9.0]])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile(ast.Module(body=[display], type_ignores=[]), "center_display", "exec"),
                 {"np": np, "centers": centers})
        actual = ast.literal_eval(output.getvalue().split("=", 1)[1].strip())
        np.testing.assert_array_equal(actual, [[1.2, 1.5], [7.3, 9.0], [9.0, 2.3]])

    def test_noisy_collinear_ols_is_full_rank_and_unique_but_ill_conditioned(self):
        from sklearn.decomposition import PCA
        source = (ROOT / "source/code/c213_variants.py").read_text(encoding="utf-8")
        block = source[source.index('print("\\n== 高度共线'):]
        output = io.StringIO()
        state = {"np": np, "PCA": PCA}
        with contextlib.redirect_stdout(output):
            exec(block, state)
        design = np.column_stack([state["Xc2"], np.ones(300)])
        self.assertEqual(np.linalg.matrix_rank(design), 3)
        self.assertGreater(np.linalg.eigvalsh(design.T @ design).min(), 0)
        self.assertGreater(np.linalg.cond(design), 100)
        self.assertNotIn("加入噪声后系数不唯一", output.getvalue())
        self.assertIn("满列秩", output.getvalue())
        self.assertIn("唯一", output.getvalue())
        self.assertIn("不稳定", output.getvalue())


class ValidationPreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outputs = {}
        for name in ("c210_variants.py", "c211_variants.py", "c212_variants.py", "c213_variants.py", "c216.py"):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                runpy.run_path(str(ROOT / "source/code" / name))
            cls.outputs[name] = output.getvalue()

    def test_cross_validation_matches_handwritten_folds_and_rmse(self):
        out = self.outputs["c210_variants.py"]
        self.assertIn("训练 RMSE 均值 1.4757 | 测试 RMSE 均值 1.4752", out)
        self.assertIn("线性回归：训练 RMSE=1.4757 测试 RMSE=1.4752", out)
        self.assertIn("StratifiedKFold 每折正例 = [1, 1, 1, 1, 0]", out)
        self.assertIn("4 个正例分到 5 折", out)

    def test_preprocessing_comparison_uses_the_same_test_transform(self):
        out = self.outputs["c210_variants.py"]
        self.assertIn("同一测试变换", out)
        self.assertIn("线性回归加截距时，正仿射缩放不改变预测", out)
        self.assertNotIn("错误做法（先对全部数据标准化）测试 R²", out)

    def test_sklearn_scalers_use_the_four_person_matrix(self):
        out = self.outputs["c211_variants.py"]
        self.assertIn("z-score：手写 vs sklearn 最大差", out)
        self.assertIn("min-max：手写 vs sklearn 最大差", out)
        self.assertIn("总体标准差(ddof=0)", out)
        self.assertNotIn(" operands could not be broadcast", out)

    def test_one_hot_prints_one_prediction_per_category(self):
        out = self.outputs["c211_variants.py"]
        self.assertIn("独热三列 → 预测 [0.87 9.05 5.01]", out)
        self.assertNotIn("第一行示例", out)

    def test_linear_svm_reports_decision_distance_and_support_vectors(self):
        out = self.outputs["c216.py"]
        self.assertIn("C=    0.1: 分界点=-1.0000 2/||w||=4.0000", out)
        self.assertIn("C= 1000.0: 分界点=-0.1000 2/||w||=1.8000", out)
        self.assertIn("n_support=[2, 2]", out)
        self.assertIn("linear: 训练准确率=0.50", out)
        self.assertIn("poly2: 训练准确率=1.00", out)
        self.assertIn("到决策面的距离", out)
        self.assertNotIn("到分界带边界的距离", out)

    def test_clustering_and_pca_examples_complete(self):
        out = self.outputs["c212_variants.py"]
        self.assertIn("K=8: SSE=", out)
        self.assertIn("K=9: SSE=", out)
        self.assertIn("ARI=", out)
        self.assertIn("DBSCAN 的 SSE 不含噪声点", out)
        self.assertIn("不是 K-Medoids", out)
        self.assertIn("离群点拉偏质心", out)
        out = self.outputs["c213_variants.py"]
        self.assertIn("72.96", out)
        self.assertIn("22.85", out)
        self.assertIn("k=3:", out)
        self.assertIn("折内 PCA 2 维", out)
        self.assertIn("n−1 口径", out)
        self.assertIn("完全共线时", out)
        self.assertIn("满列秩，OLS 解唯一", out)
        self.assertIn("不稳定", out)
        self.assertNotIn("加入噪声后系数不唯一", out)


if __name__ == "__main__":
    unittest.main()
