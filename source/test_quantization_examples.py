"""4.14 数值回归：先测实际脚本函数，再在 CPU 上执行完整 CLI（每个限 90 秒）。"""
import ast
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / 'source' / 'code'
SCRIPTS = ('_run/4.14_1.py', '_run/4.14_2.py', 'c414_variants.py')


def functions_from_script(script):
    # 只加载函数，避免每个小型单元测试都重复执行顶层 512 维实验。
    path = CODE / script
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    definitions = ast.Module(
        body=[node for node in tree.body if isinstance(node, ast.FunctionDef)],
        type_ignores=[],
    )
    namespace = {'np': np}
    exec(compile(definitions, str(path), 'exec'), namespace)
    return namespace


class QuantizationNumericalTests(unittest.TestCase):
    def test_asymmetric_reconstruction_includes_zero_in_range(self):
        cases = (
            np.array([0.2, 0.6, 1.0]),  # 全正：lo 应扩到 0
            np.array([-1.0, -0.6, -0.2]),  # 全负：hi 应扩到 0
            np.zeros(3),
            np.full(3, 0.6),
            np.full(3, -0.6),
            np.array([-0.2, 0.0, 0.4, 1.3]),  # 偏正、非零零点
            np.array([-3.5, 0.0, 11.5]),  # ties-to-even 后上端码为 16，必须裁到 15
        )
        for script in (SCRIPTS[0], SCRIPTS[2]):
            f = functions_from_script(script)['asym_q']
            for values in cases:
                with self.subTest(script=script, values=values):
                    lo, hi = min(float(values.min()), 0), max(float(values.max()), 0)
                    scale = (hi - lo) / 15 if hi > lo else 1.0
                    zp = int(np.clip(np.round(-lo / scale), 0, 15))
                    expected_codes = np.clip(np.round(values / scale) + zp, 0, 15)
                    np.testing.assert_allclose(f(values, 4), (expected_codes - zp) * scale)

    def test_asymmetric_integer_codes_and_zero_point_are_legal(self):
        for script in (SCRIPTS[0], SCRIPTS[2]):
            f = functions_from_script(script)['asym_q']
            for bits in (2, 4, 8):
                for values in (np.array([-0.2, 0, 0.4, 1.3]), np.ones(4),
                               -np.ones(4), np.zeros(4)):
                    with self.subTest(script=script, bits=bits, values=values):
                        q, scale, zp = f(values, bits, return_codes=True)
                        self.assertTrue(np.issubdtype(q.dtype, np.integer))
                        self.assertIsInstance(zp, (int, np.integer))
                        self.assertTrue(np.all((q >= 0) & (q <= 2 ** bits - 1)))
                        self.assertTrue(0 <= zp <= 2 ** bits - 1)
                        self.assertTrue(np.isfinite(scale) and scale > 0)
                        np.testing.assert_allclose(f(values, bits), (q - zp) * scale)
                        self.assertEqual(float(f(np.zeros(4), bits).max()), 0.0)

    def test_symmetric_zero_rows_and_narrow_integer_range(self):
        values = np.array([[0., 0., 0.], [-2., 0., 1.], [0.6, 0.6, 0.6]])
        for script in SCRIPTS:
            f = functions_from_script(script)['sym_q']
            for bits in (2, 4, 8):
                for per_channel in (False, True):
                    with self.subTest(script=script, bits=bits, per_channel=per_channel):
                        reconstructed = f(values, bits, per_channel)
                        self.assertTrue(np.isfinite(reconstructed).all())
                        np.testing.assert_array_equal(reconstructed[0], 0)
                        np.testing.assert_array_equal(f(np.zeros((2, 3)), bits, per_channel), 0)
                        q, scale = f(values, bits, per_channel, return_codes=True)
                        qmax = 2 ** (bits - 1) - 1
                        self.assertTrue(np.issubdtype(q.dtype, np.integer))
                        self.assertTrue(np.all(np.abs(q) <= qmax))
                        np.testing.assert_allclose(reconstructed, q * scale)

    def test_invalid_bit_widths_are_rejected(self):
        for script in SCRIPTS:
            functions = functions_from_script(script)
            for name in ('sym_q', 'asym_q'):
                if name not in functions:
                    continue
                for bits in (0, 1, -4, 4.5, True, 64):
                    with self.subTest(script=script, name=name, bits=bits):
                        with self.assertRaises(ValueError):
                            functions[name](np.ones((2, 3)), bits)

    def test_smoothquant_endpoints_and_full_precision_equivalence(self):
        rng = np.random.default_rng(14)
        x, w = rng.normal(size=(7, 5)), rng.normal(size=(3, 5))
        x[:, 0] *= 30
        mx, mw = abs(x).max(axis=0), abs(w).max(axis=0)
        for script in (SCRIPTS[1], SCRIPTS[2]):
            f = functions_from_script(script)['smoothing_scale']
            np.testing.assert_allclose(f(mx, mw, 0), 1 / mw)
            np.testing.assert_allclose(f(mx, mw, 1), mx)
            self.assertFalse(np.allclose(f(mx, mw, 0), 1))
            for alpha in (0, 0.25, 0.5, 0.75, 1):
                s = f(mx, mw, alpha)
                np.testing.assert_allclose(s, mx ** alpha / mw ** (1 - alpha))
                np.testing.assert_allclose((x / s) @ (w * s).T, x @ w.T,
                                           rtol=1e-12, atol=1e-12)
                s_zero = f(np.array([0., 2., 0.]), np.array([1., 0., 0.]), alpha)
                self.assertTrue(np.all(np.isfinite(s_zero) & (s_zero > 0)))


class QuantizationCLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outputs = {}
        env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')
        for script in SCRIPTS:
            result = subprocess.run(
                [sys.executable, '-B', str(CODE / script)], cwd=ROOT, env=env,
                capture_output=True, text=True, encoding='utf-8', timeout=90, check=True,
            )
            if result.stderr:
                raise AssertionError(result.stderr)
            cls.outputs[script] = result.stdout

    def test_cli_reports_scope_without_false_precision_or_quality_claims(self):
        for script, output in self.outputs.items():
            with self.subTest(script=script):
                self.assertIn('float64', output)
                self.assertIn('单层输出', output)
                self.assertNotIn('端到端', output)
                self.assertNotRegex(output.lower(), r'\b(?:nan|inf)\b')
        self.assertNotIn('逐通道更好', self.outputs[SCRIPTS[0]])
        self.assertNotIn('离群列几乎不影响', self.outputs[SCRIPTS[1]])

    def test_cli_uses_independent_no_smoothing_baseline(self):
        for script in (SCRIPTS[1], SCRIPTS[2]):
            output = self.outputs[script]
            self.assertRegex(output, r'baseline s=1.*?([\d.]+e[-+]\d+)')
            self.assertIn('α=0 时 s=1/mw', output)
            self.assertIn('全精度等价', output)
            self.assertNotIn('相对 α=0', output)
            self.assertNotIn('全留给激活', output)
        output = self.outputs[SCRIPTS[1]]
        baseline = float(re.search(r'baseline s=1.*?([\d.]+e[-+]\d+)', output)[1])
        rows = re.findall(r'α=([\d.]+).*?误差 ([\d.]+e[-+]\d+).*?相对 baseline ([\d.]+)x', output)
        self.assertEqual(len(rows), 5)
        for _, error, ratio in rows:
            self.assertAlmostEqual(float(error) / baseline, float(ratio), delta=0.015)
        self.assertNotAlmostEqual(float(rows[0][1]), baseline, places=3)

    def test_variants_labels_old_zero_point_cancellation_as_wrong(self):
        output = self.outputs[SCRIPTS[2]]
        self.assertIn('错误反例', output)
        self.assertIn('合法整数码 [0, 2, 6, 15]', output)
        self.assertIn('理想带宽上限', output)
        self.assertIn('GiB', output)

    def test_document_preserves_anchors_links_and_main_script_error_values(self):
        document_path = ROOT / 'source' / 'md' / '4' / '4.14.md'
        document = document_path.read_text(encoding='utf-8')
        self.assertEqual(set(re.findall(r'\{#([^}]+)\}', document)), {
            '414-量化落地从fp16到int4', 'd414-what', 'd414-code1', 'd414-code2',
            'd414-code3', 'd414-methods', 'd414-pick', 'd414-honest', 'recap-414',
        })
        self.assertNotIn('```', document)
        links = re.findall(r'\]\(([^)]+\.py)\)', document)
        expected_links = {'source/code/' + script for script in SCRIPTS}
        expected_links.add('source/test_quantization_examples.py')
        self.assertEqual(set(links), expected_links)
        self.assertEqual(len(links), 4)
        for link in links:
            target = (ROOT / link).resolve()
            self.assertTrue(target.is_relative_to(ROOT.resolve()), link)
            self.assertTrue(target.is_file(), link)
        for script in SCRIPTS[:2]:
            for value in re.findall(r'\d\.\d{2}e[-+]\d+', self.outputs[script]):
                # 浮点等价残差受 BLAS 舍入影响；只对齐正文中的量化误差。
                if float(value) > 1e-12:
                    self.assertIn(value, document, f'{script}: {value}')


if __name__ == '__main__':
    unittest.main()
