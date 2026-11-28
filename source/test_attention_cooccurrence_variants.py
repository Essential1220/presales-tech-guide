# -*- coding: utf-8 -*-
"""共现窗口与注意力教学反例的数值及 CLI 回归测试。"""
import contextlib
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / 'source' / 'code'


def load_example(name):
    spec = importlib.util.spec_from_file_location(name, CODE / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def run_python(*args):
    return subprocess.run(
        [sys.executable, '-B', '-X', 'utf8', *map(str, args)],
        cwd=ROOT, capture_output=True, text=True, encoding='utf-8', timeout=30,
    )


class CooccurrenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = load_example('c38_variants')

    def test_window_counts_are_symmetric_and_do_not_cross_sentences(self):
        for half, expected in (
            (1, [[0, 1, 0], [1, 0, 1], [0, 1, 0]]),
            (2, [[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
        ):
            with self.subTest(half=half):
                vocab, idx, counts = self.example.build(['甲 乙 丙', '丁'], half)
                positions = [idx[w] for w in ['甲', '乙', '丙']]
                np.testing.assert_array_equal(counts[np.ix_(positions, positions)], expected)
                np.testing.assert_array_equal(counts, counts.T)
                self.assertEqual(counts[idx['丁']].sum(), 0)
                self.assertEqual(np.trace(counts), 0)
                self.assertEqual(len(vocab), 4)

    def test_base_similarities_for_both_windows(self):
        pairs = [('苹果', '香蕉'), ('苹果', '汽车'), ('汽车', '火车'),
                 ('吃', '跑'), ('苹果', '高速'), ('吃', '很')]
        for half, expected in ((1, [1, 0, .5, 0, 0, 1 / 3]),
                               (2, [1, .25, .5, 0, 0, 1 / 3])):
            with self.subTest(half=half):
                _, idx, counts = self.example.build(self.example.BASE, half)
                actual = [self.example.cos(counts[idx[a]], counts[idx[b]]) for a, b in pairs]
                np.testing.assert_allclose(actual, expected)

    def test_more_frequent_word_leaves_six_similarities_unchanged(self):
        base_vocab, base_idx, base = self.example.build(self.example.BASE)
        _, idx, counts = self.example.build(self.example.BASE + ['我 去 高速', '我 看 铁轨'])
        for word in ['苹果', '香蕉', '汽车', '火车', '吃', '跑', '很']:
            expected = {w: base[base_idx[word], j] for j, w in enumerate(base_vocab)
                        if base[base_idx[word], j]}
            actual = {w: counts[idx[word], j] for w, j in idx.items() if counts[idx[word], j]}
            self.assertEqual(actual, expected, word)
        # 高速行新增「去」，但与苹果仍无共享邻居；不能声称所有行都不变。
        self.assertEqual(counts[idx['高速'], idx['去']], 1)
        for a, b in [('苹果', '香蕉'), ('苹果', '汽车'), ('汽车', '火车'),
                     ('吃', '跑'), ('苹果', '高速'), ('吃', '很')]:
            self.assertAlmostEqual(
                self.example.cos(counts[idx[a]], counts[idx[b]]),
                self.example.cos(base[base_idx[a]], base[base_idx[b]]),
            )

    def test_shared_neighbor_changes_apple_car_similarity_from_zero_to_one_third(self):
        for corpus, expected in ((self.example.BASE, 0),
                                 (self.example.BASE + ['苹果 我 汽车'], 1 / 3)):
            _, idx, counts = self.example.build(corpus)
            apple, car = counts[idx['苹果']], counts[idx['汽车']]
            self.assertAlmostEqual(self.example.cos(apple, car), expected)
            if expected:
                shared = [w for w, j in idx.items() if apple[j] and car[j]]
                self.assertEqual(shared, ['我'])
                self.assertEqual(apple[idx['我']], 1)
                self.assertEqual(car[idx['我']], 1)
                self.assertEqual(apple @ car, 1)
                self.assertAlmostEqual(np.linalg.norm(apple) * np.linalg.norm(car), 3)

    def test_cosine_of_zero_row_is_zero(self):
        self.assertEqual(self.example.cos(np.zeros(2), np.ones(2)), 0)


class AttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = load_example('c310_variants')

    def test_original_teaching_values_are_preserved(self):
        m = self.example
        scores = m.H @ m.s_t
        np.testing.assert_allclose(scores, [.06, .205, .655, .16])
        weights = m.softmax(scores)
        np.testing.assert_allclose(weights, np.exp(scores) / np.exp(scores).sum())
        np.testing.assert_array_equal(np.round(weights, 3), [.197, .228, .357, .218])
        np.testing.assert_array_equal(np.round(weights @ m.H, 3), [.177, .26, .366, .232])
        np.testing.assert_allclose(m.H @ m.s_t2, [.05, .055, .175, .73])
        np.testing.assert_array_equal(np.round(m.softmax(m.H @ m.s_t2), 3), [.196, .197, .222, .386])
        self.assertLess((m.H @ np.array([-.3, .1, .4, .2]))[0], 0)
        maxima = [m.softmax(scores * k).max() for k in (1, 3, 10, 30)]
        self.assertTrue(all(a < b for a, b in zip(maxima, maxima[1:])))

    def test_stable_softmax_handles_large_positive_and_negative_scores(self):
        for scores in ([1000., 1001., 1002.], [-1000., -999., -998.],
                       self.example.H @ (self.example.s_t * 3000)):
            with self.subTest(scores=scores), np.errstate(over='raise', invalid='raise', divide='raise'):
                weights = self.example.softmax(np.asarray(scores))
                self.assertTrue(np.isfinite(weights).all())
                self.assertAlmostEqual(weights.sum(), 1)
                self.assertTrue((weights >= 0).all())
                np.testing.assert_allclose(weights, self.example.softmax(np.asarray(scores) - max(scores)))

    def test_unsafe_softmax_deliberately_overflows_but_matches_small_scores(self):
        m = self.example
        np.testing.assert_allclose(m.softmax_unsafe(m.H @ m.s_t), m.softmax(m.H @ m.s_t))
        with np.errstate(over='ignore', invalid='ignore'):
            weights = m.softmax_unsafe(m.H @ (m.s_t * 3000))
        self.assertTrue(np.isnan(weights).any())

    def test_different_key_lengths_reverse_dot_product_and_distance_rankings(self):
        m = self.example
        np.testing.assert_array_equal(m.q, [1, 0])
        np.testing.assert_array_equal(m.keys, [[1, 0], [2, 1]])
        scores = m.keys @ m.q
        distances = np.linalg.norm(m.keys - m.q, axis=1)
        np.testing.assert_allclose(scores, [1, 2])
        np.testing.assert_allclose(distances, [0, np.sqrt(2)])
        self.assertEqual(np.argmax(scores), 1)
        self.assertEqual(np.argmin(distances), 0)
        self.assertNotEqual(*np.linalg.norm(m.keys, axis=1))


class ProcessTests(unittest.TestCase):
    def test_imports_are_silent_and_leave_stdout_untouched(self):
        for name in ('c38_variants', 'c310_variants'):
            with self.subTest(name=name):
                result = run_python('-c', (
                    'import sys; original = sys.stdout; '
                    f'sys.path.insert(0, {str(CODE)!r}); import {name}; '
                    'assert sys.stdout is original, "stdout was replaced"'
                ))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, '')
                self.assertEqual(result.stderr, '')

    def test_cooccurrence_cli_explains_unchanged_counts_and_shared_neighbor(self):
        result = run_python(CODE / 'c38_variants.py')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, '')
        self.assertIn('六项相似度不变', result.stdout)
        self.assertIn('共享邻居「我」', result.stdout)
        self.assertIn('1/3', result.stdout)
        self.assertIn('KeyError', result.stdout)
        self.assertIn('IndexError', result.stdout)
        self.assertNotIn('高频词污染', result.stdout)

    def test_attention_cli_labels_unsafe_and_prints_stable_comparison(self):
        result = run_python(CODE / 'c310_variants.py')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, '')
        self.assertIn('unsafe', result.stdout)
        self.assertIn('stable', result.stdout)
        self.assertIn('nan', result.stdout)
        self.assertIn('候选长度不同', result.stdout)
        self.assertIn('点积最大 = 2', result.stdout)
        self.assertIn('距离最近 = 1', result.stdout)


if __name__ == '__main__':
    unittest.main(verbosity=2)
