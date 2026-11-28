"""仅测试本地 LoRA 数学与手写评测器反例；不下载模型、不生成权重。"""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch
from torch.nn import functional as F


SCRIPTS = Path(__file__).resolve().parent / "code" / "_run"


def load_example(filename):
    spec = importlib.util.spec_from_file_location("example_" + filename, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    # RED 阶段也不能让旧脚本构造假 Transformer 或覆盖已有权重。
    with mock.patch.object(torch.nn, "Sequential", side_effect=AssertionError(
        "导入不应构造假 Transformer"
    )), mock.patch.object(torch, "save", side_effect=AssertionError(
        "导入不应保存权重"
    )):
        spec.loader.exec_module(module)
    return module


class ImportSafetyTests(unittest.TestCase):
    def check_quiet_import(self, filename):
        output = io.StringIO()
        rng_before = torch.random.get_rng_state().clone()
        with contextlib.redirect_stdout(output):
            stdout_before = sys.stdout
            module = load_example(filename)
            self.assertIs(sys.stdout, stdout_before)
        self.assertEqual(output.getvalue(), "")
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))
        self.assertFalse(any(isinstance(value, torch.nn.Module)
                             for value in vars(module).values()))

    def test_lora_import_is_quiet_and_has_no_model_or_save(self):
        self.check_quiet_import("7.2_1.py")

    def test_evaluator_import_is_quiet(self):
        self.check_quiet_import("7.8_1.py")


class LoRATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = load_example("7.2_1.py")

    def setUp(self):
        torch.manual_seed(123)

    def test_initial_output_equals_base_even_with_dropout(self):
        layer = self.example.LoRA(7, r=3, dropout=0.8)
        x = torch.randn(2, 4, 7)
        torch.testing.assert_close(layer(x), layer.W(x), rtol=0, atol=0)

    def test_non_square_column_matrix_shapes_and_formula(self):
        layer = self.example.LoRA(7, 5, r=3, alpha=6, dropout=0)
        self.assertEqual(tuple(layer.A.shape), (3, 7))
        self.assertEqual(tuple(layer.B.shape), (5, 3))
        with torch.no_grad():
            layer.B.normal_()
        x = torch.randn(2, 4, 7)
        expected = F.linear(x, layer.W.weight + 2 * (layer.B @ layer.A))
        self.assertEqual(tuple(layer(x).shape), (2, 4, 5))
        torch.testing.assert_close(layer(x), expected)

    def test_base_stays_frozen_after_backward_and_optimizer_step(self):
        layer = self.example.LoRA(7, r=3, dropout=0)
        before = layer.W.weight.detach().clone()
        b_before = layer.B.detach().clone()
        optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
        F.mse_loss(layer(torch.ones(4, 7)), torch.ones(4, 7)).backward()
        self.assertFalse(layer.W.weight.requires_grad)
        self.assertIsNone(layer.W.weight.grad)
        optimizer.step()
        self.assertTrue(torch.equal(layer.W.weight, before))
        self.assertFalse(torch.equal(layer.B, b_before))

    def test_zero_b_initialization_gives_nonzero_b_gradient(self):
        layer = self.example.LoRA(7, r=3, dropout=0)
        layer(torch.ones(4, 7)).sum().backward()
        self.assertGreater(layer.B.grad.norm().item(), 0)
        self.assertEqual(layer.A.grad.count_nonzero().item(), 0)

    def test_both_zero_initialization_blocks_both_gradients(self):
        layer = self.example.LoRA(7, r=3, dropout=0)
        with torch.no_grad():
            layer.A.zero_()
            layer.B.zero_()
        layer(torch.ones(4, 7)).sum().backward()
        self.assertEqual(layer.A.grad.count_nonzero().item(), 0)
        self.assertEqual(layer.B.grad.count_nonzero().item(), 0)

    def test_eval_disables_dropout_and_merge_matches_nonzero_adapter(self):
        layer = self.example.LoRA(7, 5, r=3, dropout=0.7)
        with torch.no_grad():
            layer.B.normal_()
        x = torch.randn(2, 4, 7)
        layer.eval()
        self.assertFalse(layer.drop.training)
        torch.testing.assert_close(layer(x), layer(x), rtol=0, atol=0)
        torch.testing.assert_close(layer(x), F.linear(x, layer.merged_weight()))

    def test_merge_rejects_active_training_dropout(self):
        layer = self.example.LoRA(7, r=3, dropout=0.7)
        with self.assertRaisesRegex(RuntimeError, "eval"):
            layer.merged_weight()

    def test_rank_must_be_positive(self):
        with self.assertRaises(ValueError):
            self.example.LoRA(7, r=0)


class EvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = load_example("7.8_1.py")

    def test_numeric_substring_is_not_exact_amount_evidence(self):
        self.assertTrue(self.example.keyword_hit("5000", ("500",)))
        self.assertFalse(self.example.strict_field_match({"限额": 500}, {"限额": 5000}))

    def test_missing_city_conditions_are_false_positive(self):
        case = next(c for c in self.example.EXAMPLES if c["name"] == "缺少城市条件")
        self.assertTrue(self.example.keyword_hit(case["answer"], case["keywords"]))
        self.assertFalse(self.example.strict_field_match(case["expected"], case["manual_fields"]))

    def test_wrong_annual_leave_is_false_positive(self):
        case = next(c for c in self.example.EXAMPLES if c["name"] == "错误年假")
        self.assertTrue(self.example.keyword_hit(case["answer"], case["keywords"]))
        self.assertFalse(self.example.strict_field_match(case["expected"], case["manual_fields"]))

    def test_strict_fields_accept_only_complete_exact_values_and_types(self):
        expected = {"一线城市": 500, "其他城市": 350}
        self.assertTrue(self.example.strict_field_match(expected, dict(expected)))
        for actual in ({"一线城市": 500}, {**expected, "额外字段": 1},
                       {**expected, "一线城市": "500"}):
            with self.subTest(actual=actual):
                self.assertFalse(self.example.strict_field_match(expected, actual))
        self.assertFalse(self.example.strict_field_match({"天数": 1}, {"天数": True}))

    def test_all_handwritten_examples_have_explicit_rule_results(self):
        results = self.example.evaluate_examples()
        self.assertEqual(len(results), 7)
        self.assertEqual(sum(row["keyword_hit"] for row in results), 7)
        self.assertEqual(sum(row["strict_match"] for row in results), 3)
        self.assertEqual([row["name"] for row in results if row["strict_match"]],
                         ["完整住宿", "完整年假", "完整报销"])


if __name__ == "__main__":
    unittest.main()
