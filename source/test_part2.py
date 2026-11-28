"""第二篇：独立算术、修订脚本与原有锚点/图片的回归检查。

仓库根目录运行：python -B source/test_part2.py
不联网、不下载数据、不运行森林或优化器的长循环。
"""
import contextlib
import hashlib
import io
import math
from pathlib import Path
import re
import runpy
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import expit
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

SOURCE = Path(__file__).resolve().parent


def load_script(relative):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        state = runpy.run_path(str(SOURCE / "code" / relative))
    return state, output.getvalue()


class PreservationTests(unittest.TestCase):
    def test_all_19_sections_are_utf8_and_end_in_separator(self):
        for number in range(1, 20):
            with self.subTest(section=number):
                text = (SOURCE / "md/2" / f"2.{number}.md").read_text(encoding="utf-8")
                self.assertTrue(text.startswith(f"## 2.{number} "))
                self.assertTrue(text.rstrip().endswith("---"))
                self.assertNotIn("\ufffd", text)

    def test_preexisting_192_anchors_and_six_images_are_unchanged(self):
        texts = [f.read_text(encoding="utf-8") for f in sorted((SOURCE / "md/2").glob("*.md"))]
        ids = sorted(a or b for text in texts for a, b in re.findall(
            r"\{#([^}\s]+)\}|\bid=[\"']([^\"']+)[\"']", text))
        images = [s for text in texts for s in re.findall(
            r"<svg\b.*?</svg>|<img\b[^>]*>|!\[[^\]]*\]\([^)]*\)", text, re.S)]
        self.assertEqual(len(ids), 192)
        self.assertEqual(hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                         "7918a73d11d8d25cfc2b63839603af86049c1ebf1274a29b875802a707e3579b")
        self.assertEqual(len(images), 6)
        self.assertEqual(hashlib.sha256("\n".join(images).encode()).hexdigest(),
                         "311d94b42bcb665c13ea347a5bba84c391fbecaac606e30e3ea609906d9832a7")


class IndependentArithmeticTests(unittest.TestCase):
    def test_least_squares_four_points_and_two_variants(self):
        state, _ = load_script("c21_fit.py")
        for x, y, expected in (
            ([1, 2, 3, 4], [3, 5, 7, 9], [2, 1, 13]),
            ([1, 2, 3, 4], [3, 5, 7, 100], [29.3, -44.5, 131.3]),
            ([1, 2, 3, 4, 5], [3, 5, 7, 9, 11.5], [2.1, .8, 13.4]),
        ):
            design = np.column_stack([x, np.ones(len(x))])
            w, b = np.linalg.lstsq(design, y, rcond=None)[0]
            assert_allclose(state["fit"](x, y, 6), [w, b, 6*w+b], atol=1e-12)
            assert_allclose([w, b, 6*w+b], expected, atol=1e-12)

    def test_short_training_reports_area_coefficient_in_correct_units(self):
        rng = np.random.RandomState(0)
        area = rng.uniform(90, 150, 100)
        y = 2.5 * area + 30 + rng.randn(100) * 15
        x = area / 100
        w = b = 0.0
        for _ in range(1000):
            error = w * x + b - y
            w -= .01 * 2 * (error @ x) / len(x)
            b -= .01 * 2 * error.mean()
        self.assertAlmostEqual(w / 100, 1.822, places=3)
        self.assertAlmostEqual(np.mean((w * x + b - y) ** 2), 355.65, places=2)
        text = (SOURCE / "md/2/2.2.md").read_text(encoding="utf-8")
        self.assertIn("折算回每平方米的面积系数约为 1.822", text)

    def test_sigmoid_ce_and_squared_probability_gradients(self):
        z = math.log(.01 / .99)
        def ce(t):
            return np.logaddexp(0, t) - t
        def squared(t):
            return (expit(t) - 1)**2
        step = 1e-5
        self.assertAlmostEqual((ce(z+step)-ce(z-step))/(2*step), -.99, places=8)
        self.assertAlmostEqual((squared(z+step)-squared(z-step))/(2*step), -.019602, places=8)
        # 同样的重复列可产生相同打分；凸性不等于参数唯一。
        x = np.array([[1., 1.], [2., 2.]])
        assert_allclose(x @ [1., 2.], x @ [2., 1.])

    def test_quadratic_gd_and_adam_first_step(self):
        for eta_a, expected in ((.5, [.5, .25, .125]),
                                (1.5, [-.5, .25, -.125]),
                                (2.25, [-1.25, 1.5625, -1.953125])):
            assert_allclose((1-eta_a)**np.arange(1, 4), expected)
        self.assertAlmostEqual(.1/math.sqrt(.001), 3.1622776601683795)
        for g in (.1, 1., 10.):
            m, v = .1*g, .001*g*g
            self.assertAlmostEqual((m/.1)/math.sqrt(v/.001), 1.)

    def test_entropy_gini_and_candidate_threshold_table(self):
        state, _ = load_script("c24_all.py")
        def entropy(labels):
            counts = np.bincount(labels, minlength=2)
            probabilities = counts[counts > 0] / len(labels)
            return -sum(p*math.log2(p) for p in probabilities)
        self.assertAlmostEqual(state["info_gain"](0), .2954618442383217)
        self.assertAlmostEqual(state["info_gain"](1), .12451124978365313)
        x, y = state["wallet"], state["wl"]
        thresholds = (np.unique(x)[:-1] + np.unique(x)[1:])/2
        gains = []
        for t in thresholds:
            left, right = y[x <= t], y[x > t]
            gains.append(entropy(y)-(len(left)*entropy(left)+len(right)*entropy(right))/len(y))
        self.assertEqual(thresholds[np.argmax(gains)], 23.5)
        self.assertAlmostEqual(max(gains), .4199730940219749)
        self.assertEqual(1-(.5**2+.5**2), .5)
        self.assertEqual(-sum(.25*math.log2(.25) for _ in range(4)), 2.)

    def test_ccp_bootstrap_and_average_variance(self):
        self.assertEqual((3-2)/(10-6), .25)
        self.assertAlmostEqual((1-1/10)**10, .3486784401)
        self.assertAlmostEqual(1/1000+(1-1/1000)*.2, .2008)
        self.assertAlmostEqual(1/1000+(1-1/1000)*.95, .95005)

    def test_imbalance_cost_threshold_and_weighted_posterior(self):
        tp, fp, fn, tn = 8, 20, 2, 970
        self.assertAlmostEqual((tp+tn)/(tp+fp+fn+tn), .978)
        self.assertAlmostEqual(2*tp/(2*tp+fp+fn), .42105263157894735)
        self.assertAlmostEqual(200/(200+50000), .00398406374501992)
        p, a, b = .01, 99, 1
        q = a*p/(a*p+b*(1-p))
        self.assertEqual(q, .5)
        self.assertAlmostEqual(b*q/(a*(1-q)+b*q), p)

    def test_kmeans_full_four_point_trace_and_dbscan_roles(self):
        from sklearn.cluster import DBSCAN
        x = np.array([[1., 2.], [1., 1.], [5., 6.], [6., 5.]])
        centers = x[:2].copy()
        trace = []
        for _ in range(2):
            squared = ((x[:, None]-centers)**2).sum(axis=2)
            labels = squared.argmin(axis=1)
            trace.append(squared[np.arange(4), labels].sum())
            centers = np.array([x[labels == k].mean(axis=0) for k in range(2)])
            trace.append(((x-centers[labels])**2).sum())
        assert_allclose(trace, [66, 68/3, 83/9, 1.5])
        db = DBSCAN(eps=.21, min_samples=3).fit(np.array([0., .1, .2, .4, 1.])[:, None])
        assert_array_equal(db.core_sample_indices_, [0, 1, 2])
        assert_array_equal(db.labels_, [0, 0, 0, 0, -1])

    def test_xgboost_leaf_and_gain_from_quadratic_objectives(self):
        # 独立直接计算左右目标的最低点，而非照抄增益函数。
        w_left, w_right = -1/1.5, 1/1.5
        left = w_left + .5*1.5*w_left*w_left
        right = -w_right + .5*1.5*w_right*w_right
        self.assertAlmostEqual(-(left+right)-.1, .5666666666666667)
        self.assertAlmostEqual(-(left+right)-.7, -.033333333333333326)
        self.assertAlmostEqual(expit(.3*w_right), .549833997312478)

    def test_multinomial_posteriors_against_direct_products(self):
        spam = np.array([11, 9, 2, 2, 2])/26
        ham = np.array([2, 1, 7, 11, 9])/30
        for mail, expected in (([2, 0, 1, 1, 0], .735827),
                               ([1, 2, 1, 1, 0], .979310),
                               ([0, 0, 1, 2, 2], .000953),
                               ([1, 1, 1, 1, 1], .538893)):
            s, h = np.prod(spam**mail), np.prod(ham**mail)
            self.assertAlmostEqual(s/(s+h), expected, places=6)
        self.assertAlmostEqual(spam.sum(), 1.)
        self.assertAlmostEqual(ham.sum(), 1.)

    def test_adaboost_three_rounds_using_exact_weight_ratios(self):
        from fractions import Fraction as F
        y = np.array([-1]*3 + [1]*4 + [-1]*3)
        weights = [F(1, 10)]*10
        stumps = [np.array([-1]*3+[1]*7), np.array([1]*7+[-1]*3), -np.ones(10)]
        total = np.zeros(10)
        for prediction, err_expected in zip(stumps, [F(3, 10), F(3, 14), F(2, 11)]):
            wrong = prediction != y
            err = sum(w for w, bad in zip(weights, wrong) if bad)
            self.assertEqual(err, err_expected)
            alpha = .5*math.log((1-err)/err)
            total += alpha*prediction
            weights = [w/(2*err if bad else 2*(1-err)) for w, bad in zip(weights, wrong)]
            self.assertEqual(sum(weights), 1)
            self.assertEqual(sum(w for w, bad in zip(weights, wrong) if bad), F(1, 2))
        assert_allclose([float(weights[i]) for i in (0, 3, 7)], [11/108, 1/8, 7/108])
        assert_array_equal(np.where(total > 0, 1, -1), y)


class AdditionalMechanismTests(unittest.TestCase):
    def test_kernel_identity_and_soft_margin_four_point_solution(self):
        from sklearn.svm import SVC
        points = np.array([[1., 2.], [3., 4.], [2., 1.], [1., 3.]])
        phi = np.column_stack([points[:, 0]**2,
                               np.sqrt(2)*points[:, 0]*points[:, 1], points[:, 1]**2])
        assert_allclose(phi @ phi.T, (points @ points.T)**2, atol=1e-12)
        self.assertEqual((points[0] @ points[1])**2, 121.)
        x, y = np.array([-3., -1., 1., 3.])[:, None], np.array([-1, -1, 1, 1])
        for c, expected_w, support in ((1., 1., 2), (.1, 1/3, 4)):
            model = SVC(kernel="linear", C=c, tol=1e-9).fit(x, y)
            self.assertAlmostEqual(model.coef_[0, 0], expected_w, places=6)
            self.assertEqual(model.n_support_.sum(), support)
            self.assertAlmostEqual(model.intercept_[0], 0., places=6)

    def test_hierarchical_linkage_numbers_refer_to_distinct_objectives(self):
        a, b = np.array([0., 2.]), np.array([3., 9.])
        distances = np.abs(a[:, None]-b)
        self.assertEqual(distances.min(), 1.)
        self.assertEqual(distances.max(), 9.)
        self.assertEqual(distances.mean(), 5.)
        def sse(values):
            return ((values-values.mean())**2).sum()
        self.assertEqual(sse(np.r_[a, b])-sse(a)-sse(b), 25.)

    def test_target_encoder_crossfit_differs_from_resubstitution(self):
        from sklearn.preprocessing import TargetEncoder
        x = np.array([[f"customer_{i}"] for i in range(6)])
        y = np.array([0, 0, 0, 1, 1, 1])
        encoder = TargetEncoder(smooth=0, cv=3)
        out_of_fold = encoder.fit_transform(x, y).ravel()
        assert_allclose(out_of_fold, .5)
        # 同一批行的普通 transform 会使用全训练集的类别均值，包括各行自己的标签。
        assert_array_equal(encoder.transform(x).ravel(), y)


class PcaRevisionTests(unittest.TestCase):
    def test_reused_pca_script_matches_values_without_invented_axis_names(self):
        state, output = load_script("2/c213_variants.py")
        # 用 SVD 的奇异值平方独立复核协方差特征分解，不手抄高精度数。
        singular = np.linalg.svd(state["P"]-state["P"].mean(axis=0), compute_uv=False)
        assert_allclose(state["vals2"], singular**2/(len(state["P"])-1), atol=1e-10)
        self.assertNotIn("v2(相对胖瘦)", output)
        self.assertNotIn("不中心化协方差", output)
        self.assertNotIn("只是数字大的那一列", output)
        self.assertNotIn("能不能扔", output)
        self.assertIn("按 95% 方差阈值取 k=2", output)


class CalibrationRevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api, _ = load_script("2/c219_calibration.py")
        cls.result = cls.api["run_experiment"]()

    def test_train_calibration_test_ids_are_disjoint_and_complete(self):
        result = self.result
        ids = [set(result[k]) for k in ("train_ids", "cal_ids", "test_ids")]
        self.assertEqual([len(group) for group in ids], [1200, 600, 600])
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
        self.assertEqual(set.union(*ids), set(range(2400)))
        assert_allclose(result["base"].named_steps["standardscaler"].mean_,
                        result["X"][result["train_ids"]].mean(axis=0))
        assert_array_equal(result["coef_before"], result["base"].named_steps["linearsvc"].coef_)

    def test_reported_scores_and_bins_are_recomputed_from_test_predictions(self):
        result = self.result
        y = result["y"][result["test_ids"]]
        for name, p in result["probabilities"].items():
            report = result["reports"][name]
            self.assertAlmostEqual(report["brier"], np.mean((p-y)**2))
            self.assertAlmostEqual(report["brier"], brier_score_loss(y, p))
            self.assertAlmostEqual(report["log_loss"], log_loss(y, p))
            self.assertAlmostEqual(report["auc"], roc_auc_score(y, p))
            self.assertEqual(sum(row["count"] for row in report["bins"]), 600)
            for row in report["bins"]:
                mask = (p >= row["lo"]) & ((p < row["hi"]) | ((row["hi"] == 1) & (p == 1)))
                self.assertEqual(int(mask.sum()), row["count"])
                if mask.any():
                    self.assertAlmostEqual(row["mean"], p[mask].mean())
                    self.assertAlmostEqual(row["observed"], y[mask].mean())

    def test_published_calibration_table_matches_current_experiment(self):
        text = (SOURCE / "md/2/2.19.md").read_text(encoding="utf-8")
        for report in self.result["reports"].values():
            for metric in ("brier", "log_loss", "auc"):
                self.assertIn(f"{report[metric]:.6f}", text)
            for row in report["bins"]:
                if row["count"]:
                    self.assertIn(f"| {row['count']} | {row['mean']:.6f} | {row['observed']:.6f} |", text)

    def test_isotonic_six_point_example_and_auc_ties(self):
        from sklearn.isotonic import IsotonicRegression
        scores = np.arange(6.)
        y = np.array([0, 0, 1, 0, 1, 1])
        p = IsotonicRegression().fit_transform(scores, y)
        assert_allclose(p, [0, 0, .5, .5, 1, 1])
        self.assertNotEqual(roc_auc_score(y, scores), roc_auc_score(y, p))

    def test_uniform_bins_include_exact_endpoints_and_boundary_values(self):
        rows = self.api["reliability_bins"](np.array([0, 1, 0, 1, 1]),
                                            np.array([0., .25, .5, .75, 1.]))
        self.assertEqual([row["count"] for row in rows], [1, 1, 1, 2])
        self.assertEqual(rows[-1]["mean"], .875)
        self.assertEqual(rows[-1]["observed"], 1.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
