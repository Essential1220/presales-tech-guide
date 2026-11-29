# -*- coding: utf-8 -*-
"""离线词频教学示例：数值、边界、导入与真实 CLI 回归。"""
import ast
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

import numpy as np

SOURCE = Path(__file__).resolve().parent
SIMPLE = SOURCE / 'code' / '_run' / '6.2_1.py'
FUSION = SOURCE / 'code' / '_run' / '6.3_1.py'
VARIANTS = SOURCE / 'code' / 'c62_63_variants.py'
ENV = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')


def load(path):
    spec = importlib.util.spec_from_file_location('rag_example', path)
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def run(path):
    return subprocess.run(
        [sys.executable, '-B', str(path)], capture_output=True,
        text=True, encoding='utf-8', env=ENV, timeout=30, check=True,
    ).stdout


class SimpleRetrievalTests(unittest.TestCase):
    def test_vocab_is_sorted_and_corpus_only(self):
        m = load(SIMPLE)
        self.assertEqual(m.build_vocab(['票 10 1', '发票 10']), ['1', '10', '发', '票'])

    def test_exact_tokens_do_not_count_numeric_or_latin_substrings(self):
        m = load(SIMPLE)
        np.testing.assert_array_equal(m.vec('10 10 1 32GB GB', ['1', '10', 'GB', '32GB']),
                                      [1, 2, 1, 1])

    def test_cosine_matches_hand_calculation(self):
        m = load(SIMPLE)
        scores, hits = m.retrieve(['票 票 1', '10', '无关'], '票 1', top_k=3)
        np.testing.assert_allclose(scores, [3 / np.sqrt(10), 0, 0])
        self.assertEqual(hits, [0])

    def test_empty_and_unknown_queries_do_not_hit(self):
        m = load(SIMPLE)
        for query in ('', '未知', '10'):
            with self.subTest(query=query):
                scores, hits = m.retrieve(['票 1', ''], query)
                np.testing.assert_array_equal(scores, [0, 0])
                self.assertEqual(hits, [])

    def test_empty_corpus_and_zero_top_k_are_safe(self):
        m = load(SIMPLE)
        scores, hits = m.retrieve([], '票')
        self.assertEqual(scores.tolist(), [])
        self.assertEqual(hits, [])
        self.assertEqual(m.retrieve(['票'], '票', top_k=0)[1], [])

    def test_ties_use_original_document_order(self):
        m = load(SIMPLE)
        self.assertEqual(m.retrieve(['票', '票', '票'], '票', top_k=2)[1], [0, 1])


class FusionTests(unittest.TestCase):
    def test_coverage_uses_exact_query_tokens(self):
        m = load(FUSION)
        self.assertAlmostEqual(m.kw_score('1 10', '10'), 0.5)
        self.assertEqual(m.kw_score('', '票'), 0)

    def test_coverage_and_cosine_are_distinct_literal_scores(self):
        m = load(FUSION)
        coverage, cosine = m.score_routes(['票 票 1', '10', ''], '票 1')
        np.testing.assert_allclose(coverage, [1, 0, 0])
        np.testing.assert_allclose(cosine, [3 / np.sqrt(10), 0, 0])

    def test_positive_ranks_exclude_zero_and_keep_ties_stable(self):
        m = load(FUSION)
        self.assertEqual(m.positive_ranks([0, 0.5, 0.5, 0]), [1, 2])
        self.assertEqual(m.positive_ranks([]), [])
        self.assertEqual(m.positive_ranks([0, 0]), [])

    def test_rrf_rank_starts_at_one_and_scores_match_formula(self):
        m = load(FUSION)
        scores = m.rrf([[0, 1], [1, 2]], k=60)
        self.assertAlmostEqual(scores[0], 1 / 61)
        self.assertAlmostEqual(scores[1], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(scores[2], 1 / 62)

    def test_rrf_duplicate_id_counts_once_without_changing_later_ranks(self):
        m = load(FUSION)
        self.assertEqual(m.rrf([[7, 7, 8], [7]], k=1), {7: 1.0, 8: 1 / 4})

    def test_rrf_empty_routes_are_safe(self):
        m = load(FUSION)
        self.assertEqual(m.rrf([]), {})
        self.assertEqual(m.rrf([[], []]), {})

    def test_no_zero_score_documents_enter_fusion(self):
        m = load(FUSION)
        coverage, cosine, scores, hits = m.retrieve(['发票', '退款', ''], '发票', top_k=4)
        self.assertEqual(hits, [0])
        self.assertEqual(set(scores), {0})
        self.assertAlmostEqual(scores[0], 2 / 61)

    def test_zero_query_and_empty_corpus_return_no_candidates(self):
        m = load(FUSION)
        for docs, query in ((['发票', '退款'], '未知'), (['发票'], ''), ([], '发票')):
            with self.subTest(docs=docs, query=query):
                coverage, cosine, scores, hits = m.retrieve(docs, query)
                self.assertTrue(np.isfinite(coverage).all())
                self.assertTrue(np.isfinite(cosine).all())
                self.assertEqual(scores, {})
                self.assertEqual(hits, [])

    def test_rrf_k_changes_scores_not_top_k(self):
        m = load(FUSION)
        result = m.retrieve(['发票', '发票开具'], '发票', top_k=1, k=1)
        self.assertEqual(len(result[2]), 2)
        self.assertEqual(result[3], [0])
        self.assertEqual(result[2][0], 1)
        self.assertAlmostEqual(m.retrieve(['发票'], '发票', k=60)[2][0], 2 / 61)
        self.assertEqual(m.retrieve(['发票'], '发票', top_k=0)[3], [])


class ImportAndCLITests(unittest.TestCase):
    def test_all_imports_are_quiet_and_preserve_stdout(self):
        for path in (SIMPLE, FUSION, VARIANTS):
            with self.subTest(path=path.name):
                code = (
                    'import contextlib, importlib.util, io, sys; '
                    f'spec=importlib.util.spec_from_file_location("example", {str(path)!r}); '
                    'm=importlib.util.module_from_spec(spec); '
                    'original=sys.stdout; sink=io.StringIO(); '
                    '\nwith contextlib.redirect_stdout(sink):\n'
                    '    spec.loader.exec_module(m)\n'
                    '    assert sys.stdout is sink, "stdout replaced"\n'
                    'assert sys.stdout is original\n'
                    'assert not sink.getvalue(), "import printed output"\n'
                )
                completed = subprocess.run([sys.executable, '-B', '-c', code], env=ENV,
                                           capture_output=True, timeout=30)
                self.assertEqual(completed.returncode, 0, completed.stderr.decode('utf-8'))

    def test_three_real_clis_report_offline_boundary(self):
        for path in (SIMPLE, FUSION, VARIANTS):
            with self.subTest(path=path.name):
                output = run(path)
                self.assertIn('离线', output)
                self.assertIn('词频', output)
                self.assertIn('没有调用生成模型', output)
                self.assertNotIn('送去调用大模型', output)

    def test_simple_cli_scores_and_prompt(self):
        output = run(SIMPLE)
        values = ast.literal_eval(re.search(r'检索得分: (\[[^\]]+\])', output)[1])
        # 查询与退款文档共有：买、天、退、款；精确 token 计数。
        expected, _ = load(SIMPLE).retrieve(load(SIMPLE).docs, load(SIMPLE).question)
        np.testing.assert_allclose(values, np.round(expected, 3))
        self.assertIn('仅组装提示词', output)
        self.assertIn('10 天', output)

    def test_fusion_cli_does_not_reward_zero_candidates(self):
        output = run(FUSION)
        rows = re.findall(r'^RRF 得分 ([\d.]+)  (.+)$', output, re.MULTILINE)
        self.assertEqual([text for _, text in rows], ['发票可在控制台自助开具', '发票抬头可修改', '专票需提供税号'])
        np.testing.assert_allclose([float(score) for score, _ in rows],
                                  [2 / 61, 2 / 62, 2 / 63], atol=0.00000051)
        self.assertNotIn('退款', '\n'.join(text for _, text in rows))
        self.assertIn('不是 BM25', output)
        self.assertIn('不是语义', output)

    def test_variants_zero_denominator_is_real_and_safe_path_is_finite(self):
        output = run(VARIANTS)
        self.assertIn('真实 0/0 数值失败: [nan, nan, nan, nan]', output)
        self.assertIn('安全归一化: [0.0, 0.0, 0.0, 0.0]', output)
        self.assertIn('无正分候选', output)
        self.assertIn('不是答案存在性判定', output)
        self.assertIn('TopK', output)
        self.assertIn('k=60', output)

    def test_safe_normalize_handles_zeros_and_empty(self):
        m = load(VARIANTS)
        np.testing.assert_array_equal(m.safe_normalize([0, 0]), [0, 0])
        np.testing.assert_allclose(m.safe_normalize([1, 2]), [0.5, 1])
        self.assertEqual(m.safe_normalize([]).tolist(), [])

    def test_simple_cli_is_reproducible_across_hash_seeds(self):
        outputs = []
        for seed in ('1', '17'):
            outputs.append(subprocess.run(
                [sys.executable, '-B', str(SIMPLE)], env=dict(ENV, PYTHONHASHSEED=seed),
                capture_output=True, text=True, encoding='utf-8', timeout=30, check=True,
            ).stdout)
        self.assertEqual(outputs[0], outputs[1])


if __name__ == '__main__':
    unittest.main()
