"""Circle examples report training metrics for the final parameter update."""
import contextlib
import io
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / 'source/code/_run/3.15_1.py'
VARIANTS = ROOT / 'source/code/c315_variants.py'


class CircleTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        probe = r'''
import json
import runpy
import sys
from unittest.mock import patch
import numpy as np
before_stdout = sys.stdout
ns = runpy.run_path(sys.argv[1], run_name='circle_variants_test')
result = {'same_stdout': sys.stdout is before_stdout, 'demo_ran': 'X' in ns}
X = np.array([[1.0, 0.0]])
y = np.array([0.0])
for act in ('tanh', 'relu'):
    for steps in (0, 1):
        # After the existing * 0.5: W1 = [[0.2], [0]], W2 = [0.5].
        with patch.object(np.random, 'randn', side_effect=[
            np.array([[0.4], [0.0]]), np.array([1.0])
        ]):
            try:
                value = ns['twonet'](X, y, hid=1, steps=steps, lr=2.0, act=act)
            except UnboundLocalError as exc:
                value = str(exc)
        result[f'{act}_{steps}'] = value
result['inputs_unchanged'] = bool(np.array_equal(X, [[1.0, 0.0]]) and np.array_equal(y, [0.0]))
Xd, yd = ns['make']()
result['data'] = [Xd.tolist(), yd.tolist()]
result['defaults'] = {act: ns['twonet'](Xd, yd, act=act) for act in ('tanh', 'relu')}
print('CIRCLE_RESULT=' + json.dumps(result))
'''
        completed = subprocess.run(
            [sys.executable, '-B', '-X', 'utf8', '-c', probe, str(VARIANTS)],
            cwd=ROOT, capture_output=True, text=True, encoding='utf-8',
            timeout=30, check=True,
        )
        cls.probe_stdout = completed.stdout
        cls.results = json.loads(completed.stdout.split('CIRCLE_RESULT=')[-1])

    @staticmethod
    def scalar_forward_after_one_step(act):
        # Independent scalar calculation, not the production matrix operations.
        a0, w2, lr = 0.2, 0.5, 2.0
        h0 = math.tanh(a0) if act == 'tanh' else a0
        p0 = 1.0 / (1.0 + math.exp(-h0 * w2))
        derivative = 1.0 - h0 * h0 if act == 'tanh' else 1.0
        hidden_gradient = p0 * w2 * derivative  # y = 0, n = 1
        # x1 = 1: W1 and b1 each move by lr * hidden_gradient.
        a1 = a0 - 2.0 * lr * hidden_gradient
        h1 = math.tanh(a1) if act == 'tanh' else max(a1, 0.0)
        w2_final = w2 - lr * h0 * p0
        b2_final = -lr * p0
        p1 = 1.0 / (1.0 + math.exp(-(h1 * w2_final + b2_final)))
        return p0, h0, p1, h1

    def test_one_step_accuracy_uses_updated_weights_for_both_activations(self):
        for act in ('tanh', 'relu'):
            with self.subTest(act=act):
                p0, _, p1, _ = self.scalar_forward_after_one_step(act)
                self.assertGreater(p0, 0.5)
                self.assertLess(p1, 0.5)  # This fixture must expose stale accuracy.
                self.assertEqual(self.results[f'{act}_1'][0], float(p1 <= 0.5))

    def test_one_step_alive_uses_updated_hidden_activations(self):
        for act in ('tanh', 'relu'):
            with self.subTest(act=act):
                _, h0, _, h1 = self.scalar_forward_after_one_step(act)
                if act == 'relu':
                    self.assertNotEqual(h0 != 0, h1 != 0)
                self.assertEqual(self.results[f'{act}_1'][1], float(h1 != 0))

    def test_zero_steps_reports_initial_forward_for_both_activations(self):
        for act in ('tanh', 'relu'):
            with self.subTest(act=act):
                p0, h0, _, _ = self.scalar_forward_after_one_step(act)
                self.assertEqual(self.results[f'{act}_0'], [float(p0 <= 0.5), float(h0 != 0)])

    def test_variants_import_is_quiet_and_preserves_stdout(self):
        self.assertTrue(self.results['same_stdout'])
        self.assertFalse(self.results['demo_ran'])
        self.assertEqual(self.probe_stdout.split('CIRCLE_RESULT=')[0], '')

    def test_make_retains_legacy_random_stream_and_inputs_are_unchanged(self):
        rng = np.random.RandomState(0)
        X = rng.uniform(-2, 2, size=(400, 2))
        y = (np.sqrt((X ** 2).sum(1)) < 1).astype(float)
        np.testing.assert_array_equal(self.results['data'][0], X)
        np.testing.assert_array_equal(self.results['data'][1], y)
        self.assertTrue(self.results['inputs_unchanged'])

    def check_main_final_forward(self, one_step=False):
        output = io.StringIO()
        state = np.random.get_state()
        try:
            globals_ = {'range': lambda n: range(1 if n == 5000 else n)} if one_step else None
            with contextlib.redirect_stdout(output):
                ns = runpy.run_path(str(MAIN), init_globals=globals_)
        finally:
            np.random.set_state(state)
        a = ns['X'] @ ns['W1'] + ns['b1']
        h = np.tanh(a)
        p = 1.0 / (1.0 + np.exp(-(h @ ns['W2'] + ns['b2'])))
        np.testing.assert_allclose(ns['h'], h, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(ns['p'], p, rtol=1e-13, atol=1e-13)
        accuracy = float(np.mean((p > 0.5) == ns['y']))
        printed = float(output.getvalue().splitlines()[-1].rsplit(':', 1)[1])
        self.assertEqual(printed, accuracy)
        return accuracy

    def test_main_one_step_probability_matches_final_parameters(self):
        self.check_main_final_forward(one_step=True)

    def test_default_training_metrics_are_measured(self):
        main_accuracy = self.check_main_final_forward()
        print(f'实测训练准确率 main={main_accuracy}; variants={self.results["defaults"]}')


if __name__ == '__main__':
    unittest.main()
