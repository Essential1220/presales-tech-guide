"""第1篇专项：算例独立复算、代码入口、旧锚点和图片保护；不构建全书。"""
import contextlib
import hashlib
import io
import math
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MD = ROOT / "source/md/1"
CODE = ROOT / "source/code/1"


def load(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(CODE / name))


class Part1Numbers(unittest.TestCase):
    def test_spam_scores_thresholds_and_error_cost(self):
        example = load("1.3_classification_regression.py")
        scores, trials = example["spam_thresholds"]()
        np.testing.assert_allclose(scores, [1.4, 2.3])
        self.assertEqual(trials, [(0.5, 2, 10), (0.8, 1, 5),
                                  (1.0, 2, 6), (1.35, 1, 1)])

    def test_softmax_shift_order_and_age_boundaries(self):
        example = load("1.3_classification_regression.py")
        softmax = example["softmax"]
        p = softmax([4.2, 0.8, 0.5])
        np.testing.assert_allclose(p, softmax([1004.2, 1000.8, 1000.5]))
        self.assertAlmostEqual(float(p.sum()), 1)
        self.assertAlmostEqual(p[0] / p[1], math.exp(3.4))
        self.assertEqual(example["age_band"](18), "成年")
        self.assertEqual(example["age_band"](60), "老年")
        for invalid in ([], [[1, 2]], [np.inf], [np.nan]):
            with self.assertRaises(ValueError):
                softmax(invalid)

    def test_kmeans_objective_and_reward_updates(self):
        points = np.array([1, 1.2, 1.4, 3, 3.2, 3.4])
        initial = np.array([1., 3.4])
        labels = np.argmin(abs(points[:, None] - initial), axis=1)
        centers = np.array([points[labels == i].mean() for i in range(2)])
        np.testing.assert_allclose(centers, [1.2, 3.2])
        self.assertAlmostEqual(float(((points - initial[labels]) ** 2).sum()), .4)
        self.assertAlmostEqual(float(((points - centers[labels]) ** 2).sum()), .16)
        q = 0
        for _ in range(22):
            q += .1 * (1 - q)
        self.assertGreater(q, .9)
        self.assertLess(1 - .9 ** 21, .9)
        self.assertGreater(0 + .9 * 3, 2)
        self.assertLess(0 + .5 * 3, 2)

    def test_polynomial_table_against_independent_polyfit(self):
        example = load("1.4_fitting_regularization.py")
        x, y = example["sample"]()
        for degree, expected in ((1, (.0170, .0144)), (2, (.0152, .0144)),
                                 (4, (.0122, .0169)), (10, (.0038, .0330))):
            weights = example["fit_polynomial"](x, y, degree)
            np.testing.assert_allclose(np.polyval(weights, x),
                                       np.polyval(np.polyfit(x, y, degree), x), atol=1e-8)
            self.assertEqual(tuple(round(v, 4) for v in example["errors"](x, y, weights)), expected)
        summary = example["repeated_fits"]()
        np.testing.assert_allclose(summary[1], [2.8960608364, .0750725712, .0033170358], atol=1e-9)
        np.testing.assert_allclose(summary[10], [2.8949392916, .6894581836, .0860371642], atol=1e-7)

    def test_ridge_and_lasso_use_same_sum_loss(self):
        example = load("1.4_fitting_regularization.py")
        x, y = example["sample"]()
        design = np.vander(x, 11)
        for penalty, expected in ((0, (230063.3, .0038, .0330)),
                                  (.001, (2.5, .0124, .0168)), (.1, (1.8, .0159, .0168))):
            weights = example["fit_polynomial"](x, y, 10, penalty)
            self.assertEqual(round(float(np.linalg.norm(weights)), 1), expected[0])
            self.assertEqual(tuple(round(v, 4) for v in example["errors"](x, y, weights)), expected[1:])
        for penalty, count in ((.01, 3), (.1, 4)):
            w = example["lasso_weights"](x, y, penalty)
            self.assertEqual(np.count_nonzero(abs(w) > .001), count)
            # 独立检查最优性：非零坐标梯度应等于 -lambda*sign(w)，零坐标不超过 lambda。
            gradient = 2 * design.T @ (design @ w - y)
            active = abs(w) > 1e-8
            np.testing.assert_allclose(gradient[active], -penalty * np.sign(w[active]), atol=1e-7)
            self.assertTrue(np.all(abs(gradient[~active]) <= penalty + 1e-7))

    def test_single_weight_l1_l2_and_bias_variance(self):
        grid = np.linspace(-3, 3, 60001)
        for a in (-2, -.5, -.2, 0, .2, .5, .6, 2):
            l2 = a / 2
            l1 = math.copysign(max(abs(a) - .5, 0), a)
            self.assertAlmostEqual(float(grid[np.argmin(.5 * (grid-a)**2 + .5*grid**2)]), l2, places=4)
            self.assertAlmostEqual(float(grid[np.argmin(.5 * (grid-a)**2 + .5*abs(grid))]), l1, places=4)
        predictions = np.array([2.6, 2.9, 3.2])
        noisy_targets = np.array([2.9 - .15, 2.9 + .15])
        self.assertAlmostEqual(float(np.mean((predictions[:, None] - noisy_targets)**2)), .0825)
        self.assertAlmostEqual(float(np.var(predictions)), .06)

    def test_mean_prediction_is_not_event_probability(self):
        outcomes = np.array([0., 100.])
        probabilities = np.array([.9, .1])
        mean = float(outcomes @ probabilities)
        event_probability = float((outcomes >= 5) @ probabilities)
        self.assertEqual(mean, 10)
        self.assertTrue(mean >= 5)
        self.assertLess(event_probability, .5)

    def test_classification_scores_against_sklearn_and_ties(self):
        from sklearn.metrics import (average_precision_score, auc, brier_score_loss,
                                     log_loss, precision_recall_curve, roc_auc_score)
        example = load("1.6_classification_metrics.py")
        labels, scores = example["five_labels"], example["five_scores"]
        for values in (scores, scores ** 2):
            self.assertAlmostEqual(example["pairwise_auc"](labels, values), roc_auc_score(labels, values))
            loss, brier = example["probability_scores"](labels, values)
            self.assertAlmostEqual(loss, log_loss(labels, values))
            self.assertAlmostEqual(brier, brier_score_loss(labels, values))
        precision, recall, _ = precision_recall_curve(labels, scores)
        self.assertAlmostEqual(average_precision_score(labels, scores), 29/36)
        self.assertAlmostEqual(auc(recall, precision), 55/72)
        self.assertEqual(example["pairwise_auc"]([0, 1], [.5, .5]), .5)
        self.assertEqual(example["pairwise_auc"]([0, 1], [-2, -1]), 1)
        self.assertEqual(example["pairwise_auc"]([0, 1], [4, 1]), 0)
        with self.assertRaises(ValueError):
            example["pairwise_auc"]([1], [.5])
        self.assertTrue(math.isinf(example["probability_scores"]([1], [0])[0]))
        self.assertEqual(example["probability_scores"]([0, 1], [0, 1]), (0, 0))

    def test_fraud_counts_costs_and_calibration_counterexample(self):
        example = load("1.6_classification_metrics.py")
        y, score = example["y"], example["score"]
        for threshold, expected in ((.5, (32, 89, 8, 1871)), (.35, (36, 489, 4, 1471))):
            prediction = score >= threshold
            counts = tuple(int(np.sum(condition)) for condition in
                           ((y == 1) & prediction, (y == 0) & prediction,
                            (y == 1) & ~prediction, (y == 0) & ~prediction))
            self.assertEqual(counts, expected)
        self.assertEqual(8*1000 + 89*5, 8445)
        self.assertEqual(4*1000 + 489*5, 6445)
        self.assertEqual(8*1000 + 89*20, 9780)
        self.assertEqual(4*1000 + 489*20, 13780)
        self.assertEqual((36 + 1471) / 2000, .7535)
        labels = example["calibration_labels"]
        for probabilities, expected in ((np.full(100, .5), .25),
                                         (np.repeat([.7, .3], 50), .17),
                                         (np.repeat([.8, .2], 50), .16)):
            self.assertAlmostEqual(example["probability_scores"](labels, probabilities)[1], expected)

    def test_regression_metrics_and_synthetic_baseline(self):
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        example = load("1.7_regression_metrics.py")
        true, pred = example["y_true"], example["y_pred"]
        self.assertAlmostEqual(mean_absolute_error(true, pred), 2.74)
        self.assertAlmostEqual(mean_squared_error(true, pred), 33.826)
        self.assertAlmostEqual(r2_score(true, pred), 1 - 169.13/233.8)
        self.assertAlmostEqual(example["mape"], 15.885714285714286)
        self.assertEqual(int(np.sum(example["y"][example["te"]] == 5)), 47)
        self.assertLess(example["mae_b"], example["mae_n"])
        self.assertEqual(r2_score([0, 2], [1, 3]), 0)
        self.assertEqual(r2_score([0, 2], [2, 4]), -3)
        self.assertLess(8, 164)

    def test_binary_and_graded_ranking_boundaries(self):
        example = load("1.8_ranking_metrics.py")
        ranked = example["ranking_metrics"]
        hits, dcg, ideal = ranked(list("BADCE"), {"A", "C"}, 4)
        self.assertEqual(hits, [0, 1, 0, 1])
        self.assertAlmostEqual(dcg, 1/math.log2(3) + 1/math.log2(5))
        self.assertAlmostEqual(dcg / ideal, .6509209298071326)
        self.assertEqual(ranked(list("ACBDE"), {"A", "C"}, 1)[1:], (1, 1))
        self.assertEqual(ranked(list("AB"), set(), 4)[1:], (0, 0))
        for n in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                ranked(list("AB"), {"A"}, n)
        with self.assertRaises(ValueError):
            ranked(list("AA"), {"A"}, 2)
        for exponential, expected in ((False, .939), (True, .956)):
            score = example["dcg_score"]
            self.assertEqual(round(score([3, 0, 2], exponential) / score([3, 2, 0], exponential), 3), expected)

    def test_statistics_power_and_existing_comparisons(self):
        example = load("1.9_statistics.py")
        self.assertEqual(example["approximate_ab_sample_size"](.82, .80), 6033)
        self.assertEqual(example["approximate_ab_sample_size"](.80, .82), 6033)
        for p1, p2 in ((.8, .8), (0, .8), (1, .8)):
            with self.assertRaises(ValueError):
                example["approximate_ab_sample_size"](p1, p2)
        z, p = example["ztest"](.82, .80, 1000, 1000)
        self.assertAlmostEqual(z, 1.13997594676)
        self.assertAlmostEqual(p, .254296322217)
        self.assertAlmostEqual(example["mcnemar"](30, 10)[1], .001565402258)
        self.assertAlmostEqual(example["head_metrics"](10000, 360, 1000, 140)["lift"], 35/9)


class Part1Structure(unittest.TestCase):
    def test_all_ten_sections_have_utf8_titles_endings_and_no_selftest(self):
        files = list(MD.glob("*.md"))
        self.assertEqual(len(files), 10)
        for i in range(1, 11):
            text = (MD / f"1.{i}.md").read_text(encoding="utf-8")
            self.assertTrue(text.startswith(f"## 1.{i} "))
            self.assertTrue(text.rstrip().endswith("---"))
            for forbidden in ("\ufffd", "合上书答", "自测题", "微积分新章节", "线性代数新章节"):
                self.assertNotIn(forbidden, text)
            for relative in re.findall(r"\]\((source/[^)\s]+)\)", text):
                self.assertTrue((ROOT / relative).is_file(), relative)
        self.assertIn('<span id="d114-close"></span>', (MD / "1.10.md").read_text(encoding="utf-8"))

    def test_all_starting_anchors_and_restored_history_ids_survive(self):
        original = {
            1: "12-人工智能机器学习深度学习的关系 d12-rings d12-spam d12-learn d12-terms d12-history d12-branches d12-deep d13-line d13-table d13-decide recap-12",
            2: "14-监督学习无监督学习半监督学习强化学习的区别 d14-signal d14-sup d14-unsup d14-semi d14-rl d14-selfsup d14-selfsup-code d14-table d14-code recap-13",
            3: "15-分类和回归的区别 d15-rule d15-reg d15-cls d15-sub d15-lr d15-table d16-r2c d16-c2r d16-code recap-14",
            4: "17-过拟合与欠拟合的定义原因及解决方法 d17-generalize d17-split d17-define d17-code d15-std60 d17-why-poly d17-cause d17-fix d18-compare d18-quick d18-epoch d18-size d18-baseline d17-table recap-15",
            5: "19-正则化有什么作用常见类型有哪些 d19-role d19-formula d19-l2 d19-l1 d19-why d19-apply d19-code d19-l1l2code d19-honest recap-16",
            6: "110-分类场景的模型评估指标有哪些 d110-acc d110-cm d110-pr d110-f1 d110-code d110-scale d111-threshold d110-multi d111-choose d111-roc d111-auc d111-logloss d111-pr d111-honest recap-17",
            7: "112-回归场景的模型评估指标有哪些 d112-err d112-mae d112-mse d112-baseline d112-r2 d112-mape d112-code d112-scale d112-resid d112-choose d112-honest recap-18",
            8: "113-排序场景的模型评估指标有哪些 d113-why d113-topn d113-dcg d113-log60 d113-ndcg d113-code d113-mrr d113-hr recap-19",
            9: "n-110-评估的统计基础 d110-q d110-ci d110-normal60 n-110-code d110-which d110-ab d110-honest recap-110",
            10: "114-人工智能次重点要学 d114-table d114-close n-111-symbols",
        }
        history = set("d11-first d11-paradigm d11-paths d11-second d11-symbolic d11-third d11-thread d11-timeline d11-transformer d11-why2012 recap-11".split())
        all_ids = []
        pattern = re.compile(r"\{#([^}\s]+)\}|\bid=['\"]([^'\"]+)['\"]")
        for i, expected in original.items():
            text = (MD / f"1.{i}.md").read_text(encoding="utf-8")
            ids = [a or b for a, b in pattern.findall(text)]
            self.assertTrue(set(expected.split()).issubset(ids), f"1.{i}")
            if i == 1:
                self.assertTrue(history.issubset(ids))
            all_ids.extend(ids)
        self.assertEqual(len(all_ids), len(set(all_ids)), "本篇不应产生重复ID")
        self.assertEqual(len(all_ids), 124)

    def test_numeric_tables_match_runnable_examples(self):
        fitting = load("1.4_fitting_regularization.py")
        x, y = fitting["sample"]()
        text4 = (MD / "1.4.md").read_text(encoding="utf-8")
        for degree in (1, 2, 4, 10):
            train, clean = fitting["errors"](x, y, fitting["fit_polynomial"](x, y, degree))
            self.assertIn(f"| {degree} | {train:.4f} | {clean:.4f} |", text4)
        for degree, (mean, std, clean) in fitting["repeated_fits"]().items():
            label = "1 次（直线）" if degree == 1 else "10 次"
            self.assertIn(f"| {label} | {mean:.3f} | {std:.3f} | {clean:.4f} |", text4)
        text5 = (MD / "1.5.md").read_text(encoding="utf-8")
        for penalty in (0, .001, .1):
            w = fitting["fit_polynomial"](x, y, 10, penalty)
            train, clean = fitting["errors"](x, y, w)
            self.assertIn(f"| {penalty:g} | {np.linalg.norm(w):.1f} | {train:.4f} | {clean:.4f} |", text5)
        self.assertIn("6,033 条/组", (MD / "1.9.md").read_text(encoding="utf-8"))
        self.assertIn("0.7535", (MD / "1.6.md").read_text(encoding="utf-8"))

    def test_original_figures_unchanged_byte_for_byte(self):
        digests = (
            "10dba3df6cb62c889ecca9fa37b2e8058cc75ac74329658152c9b087b9dc17be",
            "9615dfcebcb6a00b535e3aebab3148684cd36de0bfca3ce53f2380ba3a3cf871",
            "70567dc20a8504eb741af824eace8ecf0fdc49013feefb43d1e6e6546ff2e62f",
            "96699da32492714bac2550a9bddb38ec6fc677c02c33590f6de49673d043b4cb",
            "21178e24ac51b587771f41d0f7ca95f33866d64b9efe638e7ea42aed2a6c15e6",
            "42cfea2924b26dbefb6e709680a1d03ddac7efa72390d5fa85abc6e982470fcb",
            "986a85d208483c845a6ae1b66ab3015ab9d791a042bc5a9ff25545dde3a86891",
            "0ca71c1322270c6ef75ee0276c2e63556a8e700a7b0347afa6ff6e40b4957bf4",
            "49297075150c1d29d72486c0e1f41c68fb0017df479bd6a0564a5df848368f84",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        )
        for i, digest in enumerate(digests, 1):
            text = (MD / f"1.{i}.md").read_text(encoding="utf-8")
            figures = "".join(re.findall(r"<figure>.*?</figure>", text, re.S))
            self.assertEqual(hashlib.sha256(figures.encode("utf-8")).hexdigest(), digest, f"1.{i}")

    def test_every_current_script_runs_from_repository_root(self):
        for path in sorted(CODE.glob("*.py")):
            with self.subTest(script=path.name):
                result = subprocess.run([sys.executable, "-B", str(path)], cwd=ROOT,
                                        capture_output=True, encoding="utf-8", timeout=30,
                                        env={**os.environ, "PYTHONIOENCODING": "utf-8",
                                             "PYTHONDONTWRITEBYTECODE": "1"})
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(result.stdout.strip())
                self.assertEqual(result.stderr, "")


if __name__ == "__main__":
    unittest.main()
