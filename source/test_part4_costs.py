# -*- coding: utf-8 -*-
"""4.11-4.15 预算、量化与成本脚本回归；不访问网络或外部服务。"""
import importlib.util
import math
from pathlib import Path
import sys
import unittest


SOURCE = Path(__file__).resolve().parent
CODE = SOURCE / "code" / "4"


def load_script(filename):
    name = "part4_cost_" + filename.replace(".", "_")
    spec = importlib.util.spec_from_file_location(name, CODE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class PretrainingBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script("4.11_pretraining_budget.py")

    def test_compute_and_gpu_time(self):
        n, d = 7_000_000_000, 140_000_000_000
        flops = self.module.training_budget(n, d)
        self.assertEqual(flops, 5_880_000_000_000_000_000_000)
        self.assertEqual(flops / (6 * 14_000_000_000), 70_000_000_000)
        seconds = self.module.gpu_time(flops, 1024, 100e12, 0.4)
        self.assertAlmostEqual(seconds, 143554.688, delta=0.001)
        self.assertAlmostEqual(seconds / 86400, 1.6615, places=4)
        self.assertEqual(1_400_000_000_000 / 70_000_000_000, 20)

    def test_dedup_minhash_quality_and_mixture(self):
        module = self.module
        a = "Ａ合同　金额：1,000 元。"
        b = "A合同金额1000元"
        self.assertEqual(module.normalize_exact(a), module.normalize_exact(b))
        self.assertEqual(module.exact_hash(a), module.exact_hash(b))
        sa = module.shingles("合同金额为1000元")
        sb = module.shingles("合同金额为10000元")
        sc = module.shingles("合同金额为1000元整")
        self.assertEqual(module.jaccard(sa, sb), 1.0)
        self.assertAlmostEqual(module.jaccard(sa, sc), 8 / 9)
        self.assertEqual(module.minhash_similarity(sa, sc), 1.0)
        self.assertEqual(module.quality_flag("限时优惠限时优惠限时优惠")[0], False)
        self.assertEqual(module.quality_flag("本合同自公布之日起施行。")[0], True)
        amounts = module.mixture_rows(200_000_000_000, [0.4, 0.2, 0.2, 0.2, 0.0])
        self.assertEqual(amounts, [80_000_000_000, 40_000_000_000, 40_000_000_000, 40_000_000_000, 0])
        with self.assertRaises(ValueError):
            module.mixture_rows(100, [0.5, 0.4])
        with self.assertRaises(ValueError):
            module.minhash_signature(set())


class ReasoningBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script("4.12_reasoning_budget.py")

    def test_request_cost_and_quality_adjusted_cost(self):
        module = self.module
        price = module.HYPOTHETICAL_PRICE
        direct = module.request_cost(1200, 300, 0, price)
        short = module.request_cost(1200, 300, 1500, price)
        long = module.request_cost(1200, 300, 6000, price)
        self.assertAlmostEqual(direct, 0.0048)
        self.assertAlmostEqual(short, 0.0168)
        self.assertAlmostEqual(long, 0.0528)
        self.assertAlmostEqual(long / direct, 11.0)
        self.assertAlmostEqual(module.quality_adjusted_cost(direct, 0.70), 0.006857142857)
        self.assertAlmostEqual(module.quality_adjusted_cost(long, 0.90), 0.058666666667)
        cached = module.request_cost(1200, 300, 6000, price, 900)
        self.assertAlmostEqual(cached, 0.05136)
        self.assertAlmostEqual(1 - cached / long, 0.02727272727)

    def test_budget_allocation_and_invalid_cache(self):
        module = self.module
        price = module.HYPOTHETICAL_PRICE
        one = module.request_cost(1200, 300, 6000, price)
        three = 3 * module.request_cost(1200, 200, 2000, price)
        self.assertAlmostEqual(one, 0.0528)
        self.assertAlmostEqual(three, 0.06)
        with self.assertRaises(ValueError):
            module.request_cost(1200, 300, 0, price, 1300)
        with self.assertRaises(ValueError):
            module.quality_adjusted_cost(1.0, 0.0)


class QuantizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script("4.14_quantization_demo.py")

    def test_float_format_layouts(self):
        for name, bits, exponent, mantissa in self.module.FORMATS:
            self.assertEqual(1 + exponent + mantissa, bits)
        self.assertEqual(dict((name, (bits, exponent, mantissa))
                              for name, bits, exponent, mantissa in self.module.FORMATS),
                         {"FP32": (32, 8, 23), "FP16": (16, 5, 10), "BF16": (16, 8, 7)})

    def test_symmetric_asymmetric_codes_and_mse(self):
        module = self.module
        values = [-1.2, -0.4, 0.0, 0.5, 1.8]
        codes, scale, zero, decoded = module.symmetric_quantize(values, 4)
        self.assertEqual(codes, [-5, -2, 0, 2, 7])
        self.assertAlmostEqual(scale, 1.8 / 7)
        self.assertEqual(zero, 0)
        self.assertAlmostEqual(module.mse(values, decoded), 0.0041224489796)
        codes, scale, zero, decoded = module.asymmetric_quantize(values, 4)
        self.assertEqual(codes, [0, 4, 6, 8, 15])
        self.assertAlmostEqual(scale, 0.2)
        self.assertEqual(zero, 6)
        self.assertAlmostEqual(module.mse(values, decoded), 0.002)
        positive_codes, _, positive_zero, _ = module.asymmetric_quantize([0.2, 0.6, 1.0], 4)
        self.assertTrue(all(0 <= code <= 15 for code in positive_codes))
        self.assertEqual(positive_zero, 0)

    def test_channel_granularity_example(self):
        rows = [[0.1, -0.2, 0.3, 0.4, -0.1, 0.2], [0.1, -0.2, 0.3, 0.4, 8.0, 0.2]]
        flat = [value for row in rows for value in row]
        tensor = [value for row in self.module.quantize_rows(rows, 4, False) for value in row]
        channel = [value for row in self.module.quantize_rows(rows, 4, True) for value in row]
        self.assertAlmostEqual(self.module.mse(flat, tensor), 0.0575)
        self.assertAlmostEqual(self.module.mse(flat, channel), 0.02852, delta=1e-6)
        self.assertLess(self.module.mse(flat, channel), self.module.mse(flat, tensor))

    def test_weight_memory_and_group_metadata(self):
        rows = {name: (payload, gb, gib) for name, payload, gb, gib in self.module.weight_memory_rows()}
        self.assertEqual(rows["FP32"], (28_000_000_000, 28.0, 28_000_000_000 / 2 ** 30))
        self.assertEqual(rows["INT4（理想打包）"], (3_500_000_000, 3.5, 3_500_000_000 / 2 ** 30))
        payload, groups, metadata, total, gb, gib = self.module.grouped_int4_memory()
        self.assertEqual(payload, 3_500_000_000)
        self.assertEqual(groups, 54_687_500)
        self.assertEqual(metadata, 109_375_000)
        self.assertEqual(total, 3_609_375_000)
        self.assertAlmostEqual(gb, 3.609375)
        self.assertAlmostEqual(gib, total / 2 ** 30)
        with self.assertRaises(ValueError):
            self.module.symmetric_quantize([1.0], 1)


class TokenCostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script("4.15_cost_calculator.py")

    def test_monthly_cost_and_cache_sensitivity(self):
        module = self.module
        expected = {0.0: 144.0, 0.2: 132.48, 0.5: 115.2, 0.8: 97.92, 1.0: 86.4}
        for hit, cost in expected.items():
            with self.subTest(hit=hit):
                actual = module.monthly_cost(1000, 30, 1200, 300, module.HYPOTHETICAL_PRICE, hit)
                self.assertAlmostEqual(actual, cost)
        split = module.token_cost(36_000_000, 9_000_000, module.HYPOTHETICAL_PRICE, 7_200_000)
        self.assertAlmostEqual(split, 132.48)

    def test_latency_example_and_invalid_inputs(self):
        ttft, decode_seconds, tpot = self.module.latency_example(1200, 300, 50_000, 100)
        self.assertAlmostEqual(ttft, 0.024)
        self.assertAlmostEqual(decode_seconds, 2.99)
        self.assertAlmostEqual(tpot, 0.01)
        self.assertAlmostEqual(ttft + decode_seconds, 3.014)
        with self.assertRaises(ValueError):
            self.module.monthly_cost(1000, 30, 1200, 300, self.module.HYPOTHETICAL_PRICE, 1.1)
        with self.assertRaises(ValueError):
            self.module.token_cost(100, 100, self.module.HYPOTHETICAL_PRICE, 101)


if __name__ == "__main__":
    unittest.main()
