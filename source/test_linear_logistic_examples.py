"""Linear/logistic teaching examples must use their stated loss gradients."""
import ast
import contextlib
import io
from pathlib import Path
import runpy
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class LogisticGradientTests(unittest.TestCase):
    """Differentiate the loss itself, independently of the update formula."""

    def test_cross_entropy_updates_match_central_differences_for_w_and_b(self):
        self.check_gradients("ce")

    def test_sigmoid_mse_updates_match_central_differences_for_w_and_b(self):
        self.check_gradients("mse", activate_grad=lambda p: p * (1 - p))

    def check_gradients(self, loss, **kwargs):
        for name, function, iterations in (
            ("c22_2.py", "gd", "epochs"),
            ("c22_more.py", "gd", "steps"),
            ("c22_variants.py", "gd2", "epochs"),
        ):
            # Load only the small five-point example, not the 100,000-step scans.
            tree = ast.parse((ROOT / "source/code" / name).read_text(encoding="utf-8"))
            selected = [node for node in tree.body if
                        isinstance(node, ast.Import) or
                        isinstance(node, ast.FunctionDef) and node.name == function or
                        isinstance(node, ast.Assign) and any(
                            isinstance(t, ast.Name) and t.id in {"X", "y_clf", "sig"}
                            for t in node.targets)]
            state = {}
            exec(compile(ast.Module(body=selected, type_ignores=[]), name, "exec"), state)
            train, sig = state[function], state["sig"]
            x, y = state["X"].ravel(), state["y_clf"].astype(float)
            lr = 0.01

            def objective(params):
                z = x * params[0] + params[1]
                if loss == "ce":
                    return np.mean(np.logaddexp(0, z) - y * z)
                return np.mean((sig(z) - y) ** 2)

            for steps in (0, 7, 50):
                with self.subTest(script=name, steps=steps, loss=loss):
                    current = np.array(train(y, sig, **{iterations: steps}, loss=loss, lr=lr, **kwargs))
                    following = np.array(train(y, sig, **{iterations: steps + 1}, loss=loss, lr=lr, **kwargs))
                    eps = 1e-5
                    numeric = np.array([
                        (objective(current + eps * axis) - objective(current - eps * axis)) / (2 * eps)
                        for axis in np.eye(2)
                    ])
                    np.testing.assert_allclose((current - following) / lr, numeric,
                                               rtol=2e-6, atol=2e-9)


class LogisticOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states, cls.outputs = {}, {}
        for name in ("c22_2.py", "c22_more.py", "c22_variants.py"):
            source = (ROOT / "source/code" / name).read_text(encoding="utf-8")
            if name == "c22_variants.py":
                source = source[source.index("X = np.array"):]
            state, output = {"np": np}, io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(compile(source, name, "exec"), state)
            cls.states[name], cls.outputs[name] = state, output.getvalue()

    def test_final_coefficients_match_independent_numeric_gradient_training(self):
        x, y = np.arange(1., 6.), np.array([0., 0., 0., 1., 1.])

        def ce(params):
            z = x * params[0] + params[1]
            return np.mean(np.logaddexp(0, z) - y * z)

        params = np.zeros(2)
        for _ in range(2000):
            grad = np.array([(ce(params + 1e-5 * axis) - ce(params - 1e-5 * axis)) / 2e-5
                             for axis in np.eye(2)])
            params -= .01 * grad
        for name, keys in (("c22_2.py", ("log_w", "log_b")),
                           ("c22_more.py", ("sw", "sb")),
                           ("c22_variants.py", ("cw", "cb"))):
            with self.subTest(script=name):
                state = self.states[name]
                np.testing.assert_allclose([state[k] for k in keys], params, rtol=0, atol=1e-8)
                self.assertIn(f"w={params[0]:.3f} b={params[1]:.3f}", self.outputs[name])
                self.assertIn("交叉熵", self.outputs[name])

    def test_probability_thresholds_use_actual_unrounded_predictions(self):
        state = self.states["c22_2.py"]
        x = state["X"].ravel()
        probabilities = state["sig"](state["log_w"] * x + state["log_b"])
        for threshold, expected in ((.4, [3, 4, 5]), (.5, [4, 5]), (.6, [4, 5])):
            with self.subTest(threshold=threshold):
                self.assertEqual(x[probabilities >= threshold].tolist(), expected)
        more = self.outputs["c22_more.py"]
        self.assertIn("五点概率（x=1..5）", more)
        for p in probabilities:
            self.assertIn(f"{p:.3f}", more)
        for threshold, expected in ((.4, [3, 4, 5]), (.5, [4, 5]), (.6, [4, 5])):
            self.assertIn(f"阈值 {threshold:.1f}：判为买的 x = {expected}", more)


class LinearLogisticExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outputs = {}
        for name in ("c22_1.py", "c22_2.py", "c22_more.py", "c22_variants.py"):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                runpy.run_path(str(ROOT / "source/code" / name))
            cls.outputs[name] = output.getvalue()

    def test_house_regression_reproduces_documented_curve(self):
        out = self.outputs["c22_1.py"]
        self.assertRegex(out, r"第\s+20000轮\s+w=\s+247\.82\s+b=\s+35\.47\s+loss=\s+223\.31")
        self.assertRegex(out, r"第100000轮\s+w=\s+248\.42\s+b=\s+34\.75\s+loss=\s+223\.30")
        self.assertIn("标准 GD lr=0.5", out)
        self.assertRegex(out, r"标准 GD.*loss=\s+nan")

    def test_unscaled_divergence_is_not_a_general_learning_rate_limit(self):
        out = self.outputs["c22_variants.py"]
        self.assertIn("不÷100", out)
        self.assertRegex(out, r"不÷100[\s\S]*?折回㎡=\s+nan")
        self.assertIn("噪声 0", out)
        self.assertIn("折回㎡=   2.500", out)


if __name__ == "__main__":
    unittest.main()
