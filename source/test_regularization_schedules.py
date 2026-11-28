import importlib.util
import math
from pathlib import Path
import unittest

CODE = Path(__file__).resolve().parent / "code" / "3"


def load(name):
    path = CODE / name
    spec = importlib.util.spec_from_file_location(path.stem.replace(".", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RegularizationTests(unittest.TestCase):
    def setUp(self):
        self.m = load("3.7_regularization.py")

    def test_inverted_dropout_manual_mask(self):
        self.assertEqual(self.m.inverted_dropout([2, 4, 6, 8], [1, 0, 1, 0], 0.5), [4, 0, 12, 0])

    def test_seeded_dropout_rows_and_eval_identity(self):
        rows, evaluated = self.m.dropout_samples()
        self.assertEqual(rows, [[0, 0, 12, 0], [0, 0, 12, 16], [0, 8, 12, 16]])
        self.assertEqual(evaluated, [2, 4, 6, 8])

    def test_dropout_preserves_expectation(self):
        self.assertAlmostEqual(self.m.dropout_mean(), 0.998, places=3)

    def test_adamw_decay_matches_closed_form(self):
        import torch
        for wd in (0.1, 0.01, 0.001):
            got = self.m.decay_without_data_gradient(torch.optim.AdamW, wd)
            self.assertAlmostEqual(got, (1 - 0.01 * wd) ** 100, places=5)

    def test_adam_decay_ignores_lambda_scale(self):
        import torch
        values = [self.m.decay_without_data_gradient(torch.optim.Adam, wd) for wd in (0.1, 0.01, 0.001)]
        for v in values:
            self.assertAlmostEqual(v, 0.2244, places=3)


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.m = load("3.8_lr_schedules.py")

    def lrs(self, name):
        make, steps = self.m.SCHEDULES[name]
        return self.m.trace(make, steps)

    def test_step_boundaries(self):
        lrs = self.lrs("step")
        for t, v in [(0, 0.1), (29, 0.1), (30, 0.01), (59, 0.01), (60, 0.001), (90, 0.0001)]:
            self.assertAlmostEqual(lrs[t], v, places=10)

    def test_multistep_boundaries(self):
        lrs = self.lrs("multistep")
        for t, v in [(29, 0.1), (30, 0.01), (79, 0.01), (80, 0.001)]:
            self.assertAlmostEqual(lrs[t], v, places=10)

    def test_exponential_values(self):
        lrs = self.lrs("exponential")
        self.assertAlmostEqual(lrs[10], 0.1 * 0.95 ** 10, places=10)
        self.assertAlmostEqual(lrs[50], 0.1 * 0.95 ** 50, places=10)
        self.assertAlmostEqual(round(lrs[10], 4), 0.0599)
        self.assertAlmostEqual(round(lrs[50], 4), 0.0077)

    def test_cosine_matches_formula(self):
        lrs = self.lrs("cosine")
        for t in range(101):
            self.assertAlmostEqual(lrs[t], 0.05 * (1 + math.cos(math.pi * t / 100)), places=8)
        self.assertAlmostEqual(round(lrs[25], 4), 0.0854)
        self.assertAlmostEqual(round(lrs[75], 4), 0.0146)

    def test_warm_restarts_reset_points(self):
        lrs = self.lrs("restarts")
        for t in (0, 10, 30, 70):
            self.assertAlmostEqual(lrs[t], 0.1, places=10)
        self.assertAlmostEqual(lrs[5], 0.05, places=8)
        self.assertAlmostEqual(lrs[20], 0.05, places=8)
        self.assertAlmostEqual(round(lrs[9], 4), 0.0024)
        self.assertAlmostEqual(round(lrs[29], 4), 0.0006)
        self.assertAlmostEqual(round(lrs[69], 4), 0.0002)

    def test_warmup_cosine_points(self):
        f = self.m.warmup_cosine
        self.assertAlmostEqual(f(0), 0.01)
        self.assertAlmostEqual(f(4), 0.05)
        self.assertAlmostEqual(f(9), 0.1)
        self.assertAlmostEqual(f(10), 0.1)
        self.assertAlmostEqual(f(55), 0.05)
        self.assertGreater(f(99), 0)
        self.assertAlmostEqual(f(99), 3.046e-05, places=7)
        self.assertAlmostEqual(f(100), 0, places=12)


class NegativeSamplingTests(unittest.TestCase):
    def setUp(self):
        self.m = load("3.10_sgns.py")

    def test_hand_step(self):
        import numpy as np
        r = self.m.one_step(np.array([0.1, 0.2]), np.array([0.3, -0.1]), np.array([-0.2, 0.4]), lr=0.5)
        self.assertAlmostEqual(r["s_pos"], 0.01)
        self.assertAlmostEqual(r["s_neg"], 0.06)
        self.assertAlmostEqual(r["loss"], 1.4118, places=4)
        self.assertAlmostEqual(r["new_s_pos"], 0.0698, places=4)
        self.assertAlmostEqual(r["new_s_neg"], -0.0259, places=4)
        np.testing.assert_allclose(r["new_v"], [0.2261, 0.0721], atol=1e-4)

    def test_similarity_order_is_stable_across_seeds(self):
        for seed in range(5):
            _, idx, W = self.m.train(seed=seed)
            c = lambda a, b: self.m.cos(W[idx[a]], W[idx[b]])
            self.assertGreater(c("苹果", "香蕉"), 0.98)
            self.assertTrue(0.45 < c("汽车", "火车") < 0.6)
            self.assertLess(abs(c("吃", "跑")), 0.05)
            self.assertGreater(c("苹果", "香蕉"), c("汽车", "火车"))


class DelayedRecallTests(unittest.TestCase):
    def setUp(self):
        self.m = load("3.11_delayed_recall.py")

    def test_parameter_counts(self):
        counts = {k: sum(p.numel() for p in self.m.Recall(k).parameters()) for k in ("RNN", "GRU", "LSTM")}
        self.assertEqual(counts, {"RNN": 2024, "GRU": 5224, "LSTM": 6824})

    def test_initial_gradient_reaches_start_in_gated_models(self):
        for seed in range(4):
            r = {k: self.m.init_grad_ratio(k, seed=seed) for k in ("RNN", "GRU", "LSTM")}
            self.assertLess(r["RNN"], 1e-10)
            self.assertGreater(r["GRU"], 1e-8)
            self.assertGreater(r["LSTM"], 1e-5)

    def test_seed0_accuracy(self):
        acc = {k: [self.m.accuracy(self.m.train(k), L) for L in (10, 40, 80)] for k in ("RNN", "GRU", "LSTM")}
        self.assertTrue(all(a < 0.3 for a in acc["RNN"]))
        self.assertEqual(acc["GRU"], [1.0, 1.0, 1.0])
        self.assertEqual(acc["LSTM"], [1.0, 1.0, 1.0])


class CopyAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.previous_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, cls.previous_threads)
        torch.set_num_threads(6)
        cls.m = load("3.12_copy_attention.py")
        cls.plain = cls.m.train(False)
        cls.attn = cls.m.train(True)

    def test_parameter_counts(self):
        self.assertEqual(sum(p.numel() for p in self.plain.parameters()), 39309)
        self.assertEqual(sum(p.numel() for p in self.attn.parameters()), 40141)

    def test_seed0_exact_match(self):
        plain = [round(self.m.exact_match(self.plain, L), 2) for L in (4, 8, 12, 16)]
        attn = [round(self.m.exact_match(self.attn, L), 2) for L in (4, 8, 12, 16)]
        self.assertEqual(plain, [1.0, 0.68, 0.04, 0.0])
        self.assertEqual(attn, [1.0, 0.98, 0.71, 0.0])

    def test_exposure_bias_gap(self):
        forced, free = self.m.teacher_forced_vs_free(self.plain, 12)
        self.assertAlmostEqual(forced, 0.804, places=3)
        self.assertAlmostEqual(free, 0.610, places=3)
        forced, free = self.m.teacher_forced_vs_free(self.attn, 12)
        self.assertAlmostEqual(forced, 0.973, places=3)
        self.assertAlmostEqual(free, 0.898, places=3)


class CircleHeldOutTests(unittest.TestCase):
    def setUp(self):
        self.m = load("3.17_circle_test.py")

    def test_seed0_numbers(self):
        r = self.m.compare(seed=0)
        self.assertAlmostEqual(r["逻辑回归 + 原始坐标"][1], 0.8007, places=4)
        self.assertAlmostEqual(r["逻辑回归 + r²"][1], 0.9948, places=4)
        self.assertAlmostEqual(r["两层网络 + 原始坐标"][0], 1.0, places=4)
        self.assertAlmostEqual(r["两层网络 + 原始坐标"][1], 0.9852, places=4)

    def test_handcrafted_feature_generalizes_better_across_seeds(self):
        for seed in (0, 1, 2):
            r = self.m.compare(seed=seed)
            self.assertEqual(r["两层网络 + 原始坐标"][0], 1.0)
            self.assertGreater(r["逻辑回归 + r²"][1], r["两层网络 + 原始坐标"][1])
            self.assertAlmostEqual(r["逻辑回归 + 原始坐标"][1], r["多数类基线"][1], places=6)


class ResNet20Tests(unittest.TestCase):
    def setUp(self):
        self.m = load("3.9_resnet20.py")

    def test_stage_shapes(self):
        shapes = self.m.stage_shapes(self.m.resnet20())
        self.assertEqual(shapes, [(4, 16, 32, 32), (4, 16, 32, 32), (4, 32, 16, 16), (4, 64, 8, 8), (4, 10)])

    def test_parameter_count(self):
        model = self.m.resnet20()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 272474)

    def test_twenty_weighted_layers(self):
        import torch.nn as nn
        model = self.m.resnet20()
        convs3 = sum(1 for l in model.modules() if isinstance(l, nn.Conv2d) and l.kernel_size == (3, 3))
        linears = sum(1 for l in model.modules() if isinstance(l, nn.Linear))
        self.assertEqual(convs3 + linears, 20)

    def test_downsample_block_matches_text(self):
        block = self.m.BasicBlock(16, 32, stride=2)
        self.assertEqual(sum(p.numel() for p in block.parameters()), 14528)


if __name__ == "__main__":
    unittest.main()
