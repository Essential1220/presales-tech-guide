import contextlib
import importlib.util
import io
import math
from pathlib import Path
import subprocess
import sys
import unittest


CODE = Path(__file__).resolve().parent / "code" / "3"
STRUCTURE = CODE / "3.4_structure_calculations.py"
BACKPROP = CODE / "3.5_backprop.py"


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StructureTests(unittest.TestCase):
    def setUp(self):
        self.module = load_module(STRUCTURE)

    def assertVectorAlmostEqual(self, actual, expected, places=5):
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, places=places)

    def test_cross_correlation_boundary_and_uniform_region(self):
        image = [[0, 0, 0, 9] for _ in range(4)]
        kernel = [[-1, 0, 1] for _ in range(3)]
        self.assertEqual(self.module.cross_correlate(image, kernel), [[0, 27], [0, 27]])
        wide_bright_region = [[0, 0, 9, 9] for _ in range(4)]
        self.assertEqual(self.module.cross_correlate(wide_bright_region, kernel), [[27, 27], [27, 27]])
        uniform_image = [[5, 5, 5, 5] for _ in range(4)]
        self.assertEqual(self.module.cross_correlate(uniform_image, kernel), [[0, 0], [0, 0]])

    def test_nonoverlapping_max_pool_2x2(self):
        image = [[1, 4, 2, 5], [3, 2, 1, 0], [6, 0, 1, 3], [2, 1, 2, 0]]
        self.assertEqual(self.module.max_pool_2x2(image), [[4, 5], [6, 3]])

    def test_three_step_tanh_recurrence(self):
        states = self.module.rnn_states([1, 0, 0])
        expected = [math.tanh(1)]
        expected.append(math.tanh(0.5 * expected[-1]))
        expected.append(math.tanh(0.5 * expected[-1]))
        self.assertVectorAlmostEqual(states, expected, places=12)
        self.assertVectorAlmostEqual(states, [0.76159416, 0.36339948, 0.17972621], places=7)

    def test_softmax_large_scores_and_translation_invariance(self):
        expected = self.module.softmax([1, 1, 2])
        actual = self.module.softmax([10001, 10001, 10002])
        self.assertTrue(all(math.isfinite(value) for value in actual))
        self.assertAlmostEqual(sum(actual), 1)
        self.assertVectorAlmostEqual(actual, expected, places=12)
        self.assertVectorAlmostEqual(actual, [0.21194, 0.21194, 0.57612])

    def test_unscaled_and_scaled_attention(self):
        vectors = [[1, 0], [0, 1], [1, 1]]
        weights, output = self.module.self_attention(vectors, scaled=False)
        self.assertVectorAlmostEqual(weights[2], [0.21194, 0.21194, 0.57612])
        self.assertVectorAlmostEqual(output[2], [0.78806, 0.78806])
        weights, output = self.module.self_attention(vectors, scaled=True)
        self.assertVectorAlmostEqual(weights[2], [0.24826, 0.24826, 0.50349])
        self.assertVectorAlmostEqual(output[2], [0.75174, 0.75174])

    def test_causal_mask_has_exact_zero_future_weights(self):
        weights, output = self.module.self_attention([[1, 0], [0, 1], [1, 1]], causal=True)
        for i, row in enumerate(weights):
            self.assertAlmostEqual(sum(row), 1)
            self.assertTrue(all(value == 0 for value in row[i + 1:]))
        self.assertEqual(output[0], [1, 0])


class BackpropTests(unittest.TestCase):
    def setUp(self):
        self.module = load_module(BACKPROP)

    def test_default_gradient(self):
        self.assertEqual(self.module.manual_grad((2, 3, -1), 1, 0), (36, 24, -72))
        self.assertEqual(self.module.forward_loss((2, 3, -1), 1, 0), 36)

    def test_central_difference_matches_manual_away_from_kinks(self):
        for weights, x, target, relu in [
            ((2, 3, -1), 1, 0, True),
            ((1, 2, -1), 1, 5, True),
            ((-2, 3, -1), 1, 5, True),
            ((2, -3, -1), 1, 5, True),
            ((-2, 3, -1), 0.7, 5, False),
        ]:
            with self.subTest(weights=weights, relu=relu):
                manual = self.module.manual_grad(weights, x, target, use_relu=relu)
                numeric = self.module.numeric_gradient(weights, x, target, use_relu=relu)
                for a, b in zip(manual, numeric):
                    self.assertAlmostEqual(a, b, places=6)

    def test_changed_target_and_dead_relu(self):
        self.assertEqual(self.module.manual_grad((1, 2, -1), 1, 5), (28, 14, -28))
        self.assertEqual(self.module.manual_grad((-1, 2, -1), 1, 5), (0, 0, 0))
        self.assertEqual(self.module.forward_loss((-1, 2, -1), 1, 5), 25)

    def test_sgd_step_and_losses_at_two_learning_rates(self):
        weights = (2, 3, -1)
        gradient = self.module.manual_grad(weights, 1, 0)
        large_step = self.module.sgd_step(weights, gradient, 0.1)
        self.assertLess(large_step[0], 0)
        self.assertEqual(self.module.forward_loss(large_step, 1, 0), 0)
        self.assertEqual(self.module.manual_grad(large_step, 1, 5), (0, 0, 0))
        small_step = self.module.sgd_step(weights, gradient, 0.01)
        self.assertGreater(small_step[0], 0)
        self.assertGreater(small_step[1], 0)
        self.assertAlmostEqual(self.module.forward_loss(small_step, 1, 0), 1.606282481664, places=12)
        self.assertEqual(weights, (2, 3, -1))


class EntryPointTests(unittest.TestCase):
    def test_import_has_no_output(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            load_module(STRUCTURE)
            load_module(BACKPROP)
        self.assertEqual(output.getvalue(), "")

    def test_clis_run_with_standard_library_only(self):
        for path, expected in [
            (STRUCTURE, ["0.21194", "0.57612", "0.24826", "0.50349", "0.75174"]),
            (BACKPROP, ["36.0", "24.0", "-72.0", "1.60628248", "0.1", "0.01"]),
        ]:
            with self.subTest(path=path.name):
                result = subprocess.run(
                    [sys.executable, "-B", "-S", str(path)],
                    capture_output=True, text=True, encoding="utf-8", timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")
                for text in expected:
                    self.assertIn(text, result.stdout)


if __name__ == "__main__":
    unittest.main()
