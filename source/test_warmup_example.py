"""Regression tests for the CPU batch-noise and warmup example."""
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = Path(__file__).resolve().parent / "code" / "c36_verify.py"


class WarmupExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(EXAMPLE)],
            cwd=ROOT,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )

    def test_example_has_no_stderr(self):
        self.assertEqual(self.result.returncode, 0, self.result.stderr)
        self.assertEqual(self.result.stderr, "")

    def test_learning_rates_and_batch_mean_standard_deviations(self):
        self.assertEqual(self.result.returncode, 0, self.result.stderr)
        rates = re.findall(r"\blr = ([0-9.eE+-]+)", self.result.stdout)
        self.assertEqual(len(rates), 4)
        for actual, expected in zip(rates, (0.001, 0.002, 0.003, 0.004)):
            self.assertAlmostEqual(float(actual), expected, places=12)
        means = re.findall(
            r"^B=\s*(\d+)  批梯度的抖动\(标准差\)=([0-9.]+)$",
            self.result.stdout,
            re.MULTILINE,
        )
        self.assertEqual(means, [("4", "0.496"), ("16", "0.246"),
                                 ("64", "0.124"), ("256", "0.062")])

    def test_runpy_performs_real_cpu_parameter_updates(self):
        probe = """
import runpy
import sys
state = runpy.run_path(sys.argv[1])
parameter = state['opt'].param_groups[0]['params'][0]
assert parameter.device.type == 'cpu'
assert parameter.detach().abs().sum().item() > 0, 'parameter stayed zero'
assert parameter.grad is not None, 'backward did not populate grad'
assert state['torch'].isfinite(parameter.grad).all().item()
assert parameter.grad.abs().sum().item() > 0, 'gradient stayed zero'
"""
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-W", "error",
             "-c", probe, str(EXAMPLE)],
            cwd=ROOT,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
