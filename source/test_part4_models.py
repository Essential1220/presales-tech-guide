# -*- coding: utf-8 -*-
"""4.6-4.13 模型与检索教学脚本回归；只加载本地确定性代码。"""
from fractions import Fraction
import importlib.util
from pathlib import Path
import sys
import unittest


SOURCE = Path(__file__).resolve().parent
CODE = SOURCE / "code" / "4"


def load_script(filename):
    name = "part4_" + filename.replace(".", "_")
    spec = importlib.util.spec_from_file_location(name, CODE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class HallucinationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script("4.6_hallucination_check.py")

    def test_claim_and_citation_metrics(self):
        metrics = self.module.grounding_metrics(self.module.CLAIMS)
        self.assertEqual(metrics["total"], 5)
        self.assertEqual(metrics["supported"], 2)
        self.assertEqual(metrics["unsupported"], 3)
        self.assertEqual(metrics["faithfulness"], Fraction(2, 5))
        self.assertEqual(metrics["unsupported_claim_rate"], Fraction(3, 5))
        self.assertEqual(metrics["citation_precision"], Fraction(1, 4))
        self.assertEqual(metrics["citation_recall"], Fraction(1, 2))
        self.assertEqual(metrics["citation_coverage"], Fraction(4, 5))
        self.assertEqual((metrics["intrinsic"], metrics["extrinsic"]), (2, 1))

    def test_strict_majority_and_invalid_inputs(self):
        self.assertAlmostEqual(self.module.strict_majority_probability(5, 0.6), 0.68256)
        with self.assertRaises(ValueError):
            self.module.grounding_metrics([])
        with self.assertRaises(ValueError):
            self.module.strict_majority_probability(4, 0.6)
        with self.assertRaises(ValueError):
            self.module.strict_majority_probability(5, 1.1)


class RepetitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script("4.7_repetition_metrics.py")

    def test_short_text_distinct_metrics(self):
        tokens = self.module.SHORT_TEXT
        self.assertEqual(len(tokens), 10)
        self.assertEqual(self.module.distinct_n(tokens, 1), 0.5)
        self.assertAlmostEqual(self.module.distinct_n(tokens, 2), 6 / 9)
        self.assertAlmostEqual(self.module.repetition_rate(tokens, 2), 3 / 9)
        counts = self.module.Counter(self.module.ngrams(tokens, 2))
        self.assertEqual(counts[("很", "好")], 3)
        self.assertEqual(counts[("好", "很")], 2)

    def test_sampling_and_sign_aware_penalty(self):
        first = self.module.sample_tokens(seed=7)
        self.assertEqual(first, self.module.sample_tokens(seed=7))
        self.assertEqual(len(first), 16)
        self.assertAlmostEqual(self.module.sign_aware_penalty(2.4, True, 1.2), 2.0)
        self.assertAlmostEqual(self.module.sign_aware_penalty(-1.2, True, 1.2), -1.44)
        with self.assertRaises(ValueError):
            self.module.softmax(self.module.LOGITS, 0)


class MemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script("4.8_memory_window.py")

    def test_six_turn_fixed_window(self):
        rows = self.module.run_window()
        self.assertEqual([row.added for row in rows], [180, 160, 220, 140, 200, 260])
        self.assertEqual([row.before_eviction for row in rows], [180, 340, 560, 700, 900, 1160])
        self.assertEqual([row.retained_tokens for row in rows], [180, 340, 560, 700, 900, 820])
        self.assertEqual(rows[-1].visible, (3, 4, 5, 6))
        self.assertFalse(rows[-1].key_visible)

    def test_summary_restores_key_without_exceeding_budget(self):
        summary = self.module.summary_policy()
        self.assertEqual(summary["recent_tokens"], 820)
        self.assertEqual(summary["summary_tokens"], 70)
        self.assertEqual(summary["total_tokens"], 890)
        self.assertEqual(summary["saved_tokens"], 270)
        self.assertIn("2026-09-30", summary["summary_text"])
        self.assertTrue(summary["key_visible"])


class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script("4.10_selection_matrix.py")

    def test_weights_scores_and_tco(self):
        module = self.module
        self.assertEqual(sum(module.WEIGHTS.values()), 1)
        self.assertEqual(module.HORIZON_MONTHS * module.MONTHLY_REQUESTS, 3_600_000)
        expected = {
            "A": (34, 1_652_000, Fraction(1652000, 3600000), Fraction(385, 100), True),
            "B": (36, 898_000, Fraction(898000, 3600000), Fraction(425, 100), True),
            "C": (30, 665_000, Fraction(665000, 3600000), Fraction(355, 100), False),
        }
        for name, (correct, cost, unit, weighted, eligible) in expected.items():
            with self.subTest(candidate=name):
                result = module.evaluate(name)
                self.assertEqual(result["correct"], correct)
                self.assertEqual(result["tco"], cost)
                self.assertEqual(result["unit_cost"], unit)
                self.assertEqual(result["weighted"], weighted)
                self.assertEqual(result["eligible"], eligible)
                self.assertEqual(sum(module.weighted_components(result).values()), weighted)

    def test_b_is_the_only_top_ranked_eligible_candidate(self):
        eligible = [name for name in self.module.CANDIDATES if self.module.evaluate(name)["eligible"]]
        winner = max(eligible, key=lambda name: self.module.evaluate(name)["weighted"])
        self.assertEqual(eligible, ["A", "B"])
        self.assertEqual(winner, "B")


class LongContextToyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script("4.13_long_context_toy.py")

    def test_context_has_each_fact_once(self):
        for position in ("beginning", "middle", "end"):
            for distractors in (False, True):
                context = self.module.make_context(position, distractors)
                self.assertEqual(len(context), 31)
                for project, field, value in self.module.FACTS:
                    matches = [doc for doc in context if all(term in doc for term in (project, field, value))]
                    self.assertEqual(len(matches), 1)

    def test_retrieval_table_is_deterministic_and_not_a_model_score(self):
        for distractors in (False, True):
            for position in ("beginning", "middle", "end"):
                first = self.module.evaluate(position, distractors)
                self.assertEqual(first, self.module.evaluate(position, distractors))
        self.assertEqual(self.module.evaluate("beginning", False), (1.0, 1.0))
        self.assertEqual(self.module.evaluate("middle", False), (1.0, 1.0))
        self.assertEqual(self.module.evaluate("end", False), (1.0, 1.0))
        self.assertAlmostEqual(self.module.evaluate("beginning", True)[0], 1 / 3)
        self.assertAlmostEqual(self.module.evaluate("middle", True)[0], 122 / 150)
        self.assertEqual(self.module.evaluate("end", True), (1.0, 1.0))
        result = self.module.retrieve(self.module.make_context("end", True), self.module.FACTS[0], 3)
        self.assertIsInstance(result, bool)


if __name__ == "__main__":
    unittest.main()
