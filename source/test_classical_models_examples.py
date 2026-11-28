"""Naive Bayes, KNN, AdaBoost and hyperparameter-search teaching examples."""
import contextlib
import re
import io
from pathlib import Path
import runpy
import unittest


ROOT = Path(__file__).resolve().parents[1]


class SearchBudgetInvariantTests(unittest.TestCase):
    def test_grid_growth_header_agrees_with_enumerated_counts(self):
        source = (ROOT / "source/code/c219a_grid_random.py").read_text(encoding="utf-8")
        block = source[source.index('print("\\n── ①'):source.index('print("\\n── ②')]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(block, {})
        text = output.getvalue()
        header = re.search(r"(\d+) 倍", text)
        rows = re.findall(r"(\d+) 个超参 × 每个 (\d+) 个取值 = (\d+)\^(\d+) = (\d+) 次评估", text)
        self.assertIsNotNone(header)
        self.assertEqual(len(rows), 6)
        previous = 1
        for dims, choices, base, exponent, count in rows:
            dims, choices, base, exponent, count = map(int, (dims, choices, base, exponent, count))
            self.assertEqual(dims, exponent)
            self.assertEqual(choices, base)
            self.assertEqual(count, choices ** dims)
            self.assertEqual(count // previous, int(header.group(1)))
            previous = count


class ClassicalModelExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outputs = {}
        for name in ("c217a_nb_hand.py", "c217b_nb_scale.py", "c217c_variants.py",
                     "c218a_knn.py", "c218b_boost.py", "c218c_variants.py",
                     "c219a_grid_random.py", "c219b_bayes.py"):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                runpy.run_path(str(ROOT / "source/code" / name))
            cls.outputs[name] = output.getvalue()

    def test_multinomial_matches_sklearn_and_reports_same_metrics(self):
        out = self.outputs["c217b_nb_scale.py"]
        self.assertIn("最大差 = 4.44e-15", out)
        self.assertIn("准确率 0.975｜精确率 0.959｜召回率 0.967｜F1 0.963｜AUC 0.997", out)
        self.assertIn("训练   60 条｜α≈0（数值epsilon）  AUC 0.933", out)
        self.assertIn("训练   60 条｜α=1  AUC 0.995", out)
        self.assertIn("不是严格 α=0", out)

    def test_bernoulli_trains_only_on_training_counts(self):
        source = (ROOT / "source/code/c217c_variants.py").read_text(encoding="utf-8")
        self.assertIn("BernoulliNB(alpha=1.0).fit(Ctr.toarray(), ytr)", source)
        self.assertNotIn("BernoulliNB(alpha=1.0).fit(Cte", source)
        self.assertIn("训练集", self.outputs["c217c_variants.py"])

    def test_knn_scan_is_exploratory_not_a_universal_rule(self):
        out = self.outputs["c218a_knn.py"]
        self.assertIn("不标准化（k=15）：测试准确率 0.438", out)
        self.assertIn("标准化后（k=15）：测试准确率 0.963", out)
        self.assertIn("k=5:0.993", out)
        self.assertIn("探索", out)
        self.assertNotIn("测试必然更差", out)

    def test_adaboost_narrative_matches_actual_training_scores(self):
        out = self.outputs["c218b_boost.py"]
        self.assertIn("1 棵        0.869        0.713", out)
        self.assertIn("300 棵        1.000        0.771", out)
        self.assertIn("60轮 0.906/0.875", out)
        self.assertIn("500轮 0.925/0.858", out)
        self.assertNotIn("一棵树把噪声原样背下来（训练满分", out)
        self.assertNotIn("那些点怎么学都不对", out)

    def test_search_reports_grid_best_and_fixed_evaluation_folds(self):
        out = self.outputs["c219a_grid_random.py"]
        self.assertIn("网格内最好 0.9473", out)
        self.assertIn("随机赢过网格的轮数：18/20", out)
        source = (ROOT / "source/code/c219b_bayes.py").read_text(encoding="utf-8")
        self.assertIn("random_state=0", source)
        self.assertNotIn("random_state=n_calls", source)
        self.assertNotIn('warnings.filterwarnings("ignore")', source)
        self.assertIn("固定 3 折", self.outputs["c219b_bayes.py"])


if __name__ == "__main__":
    unittest.main()
