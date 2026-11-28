"""Tiny GPT regressions; set TINY_GPT_TEST_DEVICE=cuda for real GPU checks."""
from __future__ import annotations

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
from unittest import mock

import torch

SCRIPT = Path(__file__).resolve().parent / "code" / "fde" / "tiny_gpt_cpu.py"
SPEC = importlib.util.spec_from_file_location("tiny_gpt_under_test", SCRIPT)
gpt = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gpt)
DEVICE = os.environ.get("TINY_GPT_TEST_DEVICE", "cpu")


class TinyGPTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        # An explicit GPU run must fail, not skip or silently use the CPU.
        if DEVICE not in ("cpu", "cuda"):
            raise ValueError("TINY_GPT_TEST_DEVICE must be cpu or cuda")
        if DEVICE == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA verification requested but CUDA is unavailable")

    def setUp(self):
        torch.manual_seed(42)

    def run_main(self, *args):
        output = io.StringIO()
        with mock.patch.object(sys, "argv", [str(SCRIPT), *args]):
            with contextlib.redirect_stdout(output):
                gpt.main()
        return output.getvalue()

    def test_batch_targets_shift_right_on_requested_device(self):
        data = torch.arange(12, device=DEVICE)
        inputs, targets = gpt.sample_batch(data, block_size=4, batch_size=5)
        self.assertEqual(inputs.shape, (5, 4))
        self.assertEqual(inputs.device, data.device)
        self.assertEqual(targets.device, data.device)
        torch.testing.assert_close(targets, inputs + 1)

    def test_batch_includes_last_legal_start(self):
        data = torch.arange(7, device=DEVICE)

        def last_start(high, size, *, device):
            self.assertEqual(high, 4)  # Exclusive high: starts 0, 1, 2, 3.
            self.assertEqual(torch.device(device), data.device)
            return torch.full(size, high - 1, dtype=torch.long, device=device)

        with mock.patch.object(gpt.torch, "randint", side_effect=last_start):
            inputs, targets = gpt.sample_batch(data, 3, 2)
        torch.testing.assert_close(inputs, data[3:6].repeat(2, 1))
        torch.testing.assert_close(targets, data[4:7].repeat(2, 1))

    def test_batch_single_legal_window(self):
        data = torch.arange(5, device=DEVICE)
        inputs, targets = gpt.sample_batch(data, 4, 1)
        torch.testing.assert_close(inputs[0], data[:-1])
        torch.testing.assert_close(targets[0], data[1:])

    def test_batch_rejects_invalid_sizes(self):
        data = torch.arange(5, device=DEVICE)
        for block, batch in ((5, 1), (6, 1), (0, 1), (-1, 1), (2, 0)):
            with self.subTest(block=block, batch=batch):
                with self.assertRaises(ValueError):
                    gpt.sample_batch(data, block, batch)

    def test_future_tokens_do_not_change_prefix_logits(self):
        model = gpt.TinyGPT(9, 8).to(DEVICE).eval()
        original = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]], device=DEVICE)
        changed = original.clone()
        changed[:, 4:] = torch.tensor([8, 8, 8, 8], device=DEVICE)
        with torch.no_grad():
            before = model(original)
            after = model(changed)
        torch.testing.assert_close(before[:, :4], after[:, :4], rtol=0, atol=1e-6)
        self.assertFalse(torch.allclose(before[:, 4:], after[:, 4:]))

    def test_model_rejects_overlong_sequence(self):
        model = gpt.TinyGPT(9, 4).to(DEVICE)
        with self.assertRaisesRegex(ValueError, "longer than block_size"):
            model(torch.zeros((1, 5), dtype=torch.long, device=DEVICE))

    def test_main_updates_parameters_with_finite_gradients_and_same_device(self):
        model = gpt.TinyGPT(len(set(gpt.CORPUS)), 8).to(DEVICE)
        before = [parameter.detach().clone() for parameter in model.parameters()]
        seen_devices = []

        def record_device(module, inputs):
            seen_devices.append(inputs[0].device.type)

        handle = model.register_forward_pre_hook(record_device)
        try:
            with mock.patch.object(gpt, "TinyGPT", return_value=model):
                output = self.run_main("--device", DEVICE, "--steps", "2", "--block-size", "8")
        finally:
            handle.remove()
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, model.parameters())))
        self.assertEqual(set(seen_devices), {DEVICE})  # Training and all generation calls.
        self.assertEqual({buffer.device.type for buffer in model.buffers()}, {DEVICE})
        for parameter in model.parameters():
            self.assertEqual(parameter.device.type, DEVICE)
            self.assertIsNotNone(parameter.grad)
            self.assertEqual(parameter.grad.device.type, DEVICE)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())
            self.assertTrue(torch.isfinite(parameter).all().item())
        self.assertTrue(ast.literal_eval(output.split("sample=", 1)[1].strip()))

    def test_nonfinite_loss_fails_before_optimizer_step(self):
        real_loss = gpt.F.cross_entropy
        with mock.patch.object(gpt.F, "cross_entropy", side_effect=lambda *a, **kw: real_loss(*a, **kw) * float("nan")):
            with mock.patch.object(torch.optim.AdamW, "step") as step:
                with self.assertRaisesRegex(RuntimeError, "non-finite loss.*step=1"):
                    self.run_main("--steps", "2")
        step.assert_not_called()

    def test_nonfinite_gradient_fails_before_optimizer_step(self):
        model = gpt.TinyGPT(len(set(gpt.CORPUS)), 16)
        handle = next(model.parameters()).register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
        try:
            with mock.patch.object(gpt, "TinyGPT", return_value=model):
                with mock.patch.object(torch.optim.AdamW, "step") as step:
                    with self.assertRaisesRegex(RuntimeError, "non-finite gradient.*step=1"):
                        self.run_main("--steps", "2")
            step.assert_not_called()
        finally:
            handle.remove()

    def test_bad_learning_rates_are_parser_errors(self):
        for lr in ("0", "-0.1", "nan", "inf", "-inf"):
            with self.subTest(lr=lr), contextlib.redirect_stderr(io.StringIO()) as error:
                with self.assertRaises(SystemExit) as raised:
                    self.run_main("--steps", "1", "--lr=" + lr)
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("lr must be finite and positive", error.getvalue())

    def test_overlong_block_is_parser_error(self):
        for size in (len(gpt.CORPUS), len(gpt.CORPUS) + 1):
            with self.subTest(size=size), contextlib.redirect_stderr(io.StringIO()) as error:
                with self.assertRaises(SystemExit) as raised:
                    self.run_main("--block-size", str(size))
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("block-size must be smaller than corpus length", error.getvalue())

    def test_explicit_cuda_unavailable_is_clear_parser_error(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            with contextlib.redirect_stderr(io.StringIO()) as error:
                with self.assertRaises(SystemExit) as raised:
                    self.run_main("--device", "cuda", "--steps", "1")
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("CUDA requested but unavailable", error.getvalue())
        self.assertNotIn("unrecognized arguments", error.getvalue())

    def test_cpu_cli_20_steps_loss_falls_and_sample_is_nonempty(self):
        # Omitting --device exercises the backwards-compatible CPU default.
        result = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--steps", "20", "--seed", "42"],
            capture_output=True, text=True, encoding="utf-8", timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        losses = re.search(r"initial_loss=([0-9.]+) final_loss=([0-9.]+)", result.stdout)
        self.assertIsNotNone(losses, result.stdout)
        self.assertLess(float(losses[2]), float(losses[1]))
        sample = ast.literal_eval(result.stdout.split("sample=", 1)[1].strip())
        self.assertEqual(len(sample), 48)
        self.assertTrue(sample.strip())


if __name__ == "__main__":
    unittest.main()
