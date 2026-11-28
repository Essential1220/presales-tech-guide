# -*- coding: utf-8 -*-
"""数值单元测试与真实子进程输出回归；不依赖源码文本匹配。"""
import ast
import contextlib
import importlib.util
import io
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

import numpy as np

SOURCE = Path(__file__).resolve().parent
VARIANTS = SOURCE / 'code' / 'c46_48_variants.py'
WINDOW_DEMO = SOURCE / 'code' / '_run' / '4.8_1.py'


def run_script(path):
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run(
        [sys.executable, '-B', str(path)], capture_output=True,
        text=True, encoding='utf-8', env=env, timeout=60, check=True,
    )
    return result.stdout


class GenerationCLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = run_script(VARIANTS)
        cls.window_output = run_script(WINDOW_DEMO)

    def test_window_round_120_matches_whole_turn_eviction(self):
        rows = re.findall(
            r'窗口\s+(\d+)K、每轮\s+(\d+) token → 第 1 轮在第 (\d+) 轮被挤出'
            r'｜第 120 轮时最早可见第 (\d+) 轮', self.output,
        )
        actual = {(int(w), int(p)): (int(ev), int(first)) for w, p, ev, first in rows}
        self.assertEqual(actual, {
            (128, 1800): (72, 50), (32, 1800): (18, 104),
            (128, 400): (321, 1), (1000, 1800): (556, 1),
        })

    def test_random_attention_reports_scaled_weights_and_actual_top_ten(self):
        rows = re.findall(
            r'随机向量真实 softmax：最大权重 ([\d.]+)｜前 10 名合计 ([\d.]+)'
            r'｜有效参与数（1/Σw²）≈ ([\d,]+)', self.output,
        )
        self.assertEqual(len(rows), 2)
        rng = np.random.default_rng(0)
        q = rng.standard_normal(64)
        for n, row in zip((1000, 128000), rows):
            with self.subTest(n=n):
                keys = rng.standard_normal((n, 64))
                scores = keys @ q / math.sqrt(64)
                weights = np.exp(scores - scores.max())
                weights /= weights.sum()
                self.assertAlmostEqual(float(row[0]), float(weights.max()), delta=0.00000051)
                self.assertAlmostEqual(float(row[1]), float(np.sum(sorted(weights)[-10:])),
                                       delta=0.000051)
                self.assertAlmostEqual(int(row[2].replace(',', '')),
                                       1 / float(weights @ weights), delta=0.51)

    def test_near_zero_temperature_cli_is_finite_and_normalized(self):
        rows = re.findall(r'T=([\deE.+-]+)\s*→ (\[[^\]]+\])', self.output)
        tiny = [ast.literal_eval(values) for temp, values in rows if 0 < float(temp) <= 1e-6]
        self.assertTrue(tiny, 'CLI 必须展示趋近零的正温分布，而非把 0/0 当作极限')
        for values in tiny:
            self.assertTrue(np.isfinite(values).all())
            np.testing.assert_allclose(values, [1, 0, 0, 0], atol=1e-6)
            self.assertAlmostEqual(sum(values), 1)

    def test_nan_example_is_labeled_numerical_failure_not_limit(self):
        failures = [line for line in self.output.splitlines() if '[nan, nan, nan, nan]' in line]
        self.assertEqual(len(failures), 1)
        self.assertIn('数值失败', failures[0])
        self.assertNotIn('极限', failures[0])
        self.assertIn('[1, 0, 0, 0]', self.output)

    def test_count_penalty_remains_custom_toy(self):
        self.assertIn('自定义', self.output)
        self.assertIn('非通用 API', self.output)
        rows = dict(re.findall(r'^\s+penalty=\s*(None|[\d.]+): ([好的了啊]+)$',
                               self.output, re.MULTILINE))
        tokens = ['好', '的', '了', '啊']
        for pen in (None, 1.0, 1.05, 1.2, 1.5, 2.0, 3.0):
            counts = [0] * 4
            expected = []
            for _ in range(16):
                scores = [value / (pen ** count if pen else 1)
                          for value, count in zip((2.0, 1.8, 1.6, 1.2), counts)]
                index = max(range(4), key=scores.__getitem__)
                expected.append(tokens[index])
                counts[index] += 1
            self.assertEqual(rows[str(pen)], ''.join(expected))

    def test_main_window_demo_boundaries_and_recoverable_records(self):
        rows = re.findall(r'第\s+(\d+) 轮:.*?最早可见: 第 (\d+) 轮', self.window_output)
        first_by_turn = {int(t): int(first) for t, first in rows}
        self.assertEqual({t: first_by_turn[t] for t in (71, 72, 120)}, {71: 1, 72: 2, 120: 50})
        self.assertNotIn('永久失忆', self.window_output)
        self.assertIn('本次窗口已不含第1轮', self.window_output)
        self.assertIn('外部记录可重新读取', self.window_output)


class GenerationNumericTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('generation_variants', VARIANTS)
        cls.module = importlib.util.module_from_spec(spec)
        stdout, stderr = io.StringIO(), io.StringIO()
        original_stdout = sys.stdout
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            spec.loader.exec_module(cls.module)
            if sys.stdout is not stdout:
                raise AssertionError('导入不得替换 stdout')
        if sys.stdout is not original_stdout or stdout.getvalue() or stderr.getvalue():
            raise AssertionError('导入必须静默且无 stdout 副作用')

    def test_earliest_round_matches_explicit_whole_turn_simulation(self):
        for window, per in ((128000, 1800), (32000, 1800), (128000, 400),
                            (1000000, 1800), (126000, 1800), (1800, 1800)):
            history = []
            for turn in range(1, 121):
                history.append(turn)
                while len(history) * per > window:
                    history.pop(0)
                with self.subTest(window=window, per=per, turn=turn):
                    self.assertEqual(self.module.earliest_visible_round(window, per, turn), history[0])

    def test_attention_uses_sqrt_of_actual_key_dimension(self):
        for dim in (8, 64):
            q = np.ones(dim)
            keys = np.array([np.zeros(dim), np.ones(dim) / dim, -np.ones(dim) / dim])
            expected = np.exp(np.array([0, 1, -1]) / math.sqrt(dim))
            expected /= expected.sum()
            np.testing.assert_allclose(self.module.attention_weights(q, keys), expected, rtol=1e-14)

    def test_top_ten_aggregation_is_permutation_invariant(self):
        weights = np.arange(1, 21, dtype=float)
        weights /= weights.sum()
        expected = sum(sorted(weights, reverse=True)[:10])
        for values in (weights, weights[::-1], np.roll(weights, 7)):
            self.assertAlmostEqual(self.module.top_k_mass(values, 10), expected)
        self.assertAlmostEqual(self.module.top_k_mass(weights[:3], 10), sum(weights[:3]))

    def test_positive_temperatures_are_finite_normalized_and_approach_unique_max(self):
        prior = np.array([.4, .3, .2, .1])
        for temp in (1., .3, .1, .03, 1e-6, 1e-300, np.nextafter(0., 1.)):
            with self.subTest(temp=temp), np.errstate(all='raise'):
                actual = self.module.temperature_distribution(prior, temp)
                self.assertTrue(np.isfinite(actual).all())
                self.assertTrue((actual >= 0).all())
                self.assertAlmostEqual(float(actual.sum()), 1)
                if temp == 1:
                    np.testing.assert_allclose(actual, prior)
                if temp >= .03:
                    expected = prior ** (1 / temp)
                    np.testing.assert_allclose(actual, expected / expected.sum(), rtol=1e-13)
                else:
                    np.testing.assert_array_equal(actual, [1, 0, 0, 0])
        np.testing.assert_allclose(self.module.temperature_distribution([.4, .4, .2], 1e-6),
                                   [.5, .5, 0])

    def test_temperature_zero_is_not_a_positive_temperature(self):
        with self.assertRaises(ValueError):
            self.module.temperature_distribution([.4, .3, .2, .1], 0)


if __name__ == '__main__':
    unittest.main()
