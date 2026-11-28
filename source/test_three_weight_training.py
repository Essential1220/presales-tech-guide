import contextlib
import importlib.util
import io
import math
from pathlib import Path
import re
import runpy
import unittest

import torch


SCRIPT = Path(__file__).resolve().parent / "code" / "_run" / "3.3_6.py"


def load_module():
    spec = importlib.util.spec_from_file_location("three_weight_training", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ThreeWeightTrainingTests(unittest.TestCase):
    def test_import_does_not_train_or_print(self):
        output = io.StringIO()
        rng_before = torch.get_rng_state().clone()
        with contextlib.redirect_stdout(output):
            load_module()
        self.assertEqual(output.getvalue(), "", "Import must not run training")
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))

    def test_cli_logs_prediction_and_loss_from_same_state(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            runpy.run_path(str(SCRIPT), run_name="__main__")
        lines = output.getvalue().splitlines()
        self.assertEqual(len(lines), 10)
        for line in lines:
            with self.subTest(line=line):
                match = re.search(r"预测值:\s*([-+\d.eE]+).*损失:\s*([-+\d.eE]+)", line)
                self.assertIsNotNone(match)
                prediction, loss = map(float, match.groups())
                self.assertTrue(math.isclose(prediction ** 2, loss, rel_tol=1e-5, abs_tol=1e-44))

    def test_initial_model_loss_and_gradients(self):
        model = load_module().build_model()
        self.assertEqual([type(layer) for layer in model], [
            torch.nn.Linear, torch.nn.ReLU, torch.nn.Linear,
            torch.nn.ReLU, torch.nn.Linear,
        ])
        self.assertTrue(all(layer.bias is None for layer in model if isinstance(layer, torch.nn.Linear)))
        self.assertEqual([p.item() for p in model.parameters()], [2.0, 3.0, -1.0])
        prediction = model(torch.tensor([[1.0]]))
        loss = torch.nn.functional.mse_loss(prediction, torch.tensor([[0.0]]))
        self.assertEqual(prediction.item(), -6.0)
        self.assertEqual(loss.item(), 36.0)
        loss.backward()
        self.assertEqual([p.grad.item() for p in model.parameters()], [36.0, 24.0, -72.0])

    def test_one_sgd_step(self):
        model, history = load_module().train(epochs=1, log_every=0)
        for parameter, expected in zip(model.parameters(), [1.64, 2.76, -0.28]):
            self.assertAlmostEqual(parameter.item(), expected, places=6)
        self.assertEqual(len(history), 1)
        self.assertAlmostEqual(history[0]["prediction"], -1.267392, places=6)
        self.assertAlmostEqual(history[0]["loss"], 1.60628248, places=5)
        with torch.no_grad():
            self.assertEqual(history[0]["prediction"], model(torch.tensor([[1.0]])).item())

    def test_large_learning_rate_dead_relu_with_nonzero_target(self):
        model, history = load_module().train(epochs=2, lr=0.1, target=5.0, log_every=0)
        self.assertLess(model[0].weight.item(), 0.0)
        self.assertEqual([row["prediction"] for row in history], [0.0, 0.0])
        self.assertEqual([row["loss"] for row in history], [25.0, 25.0])
        model.zero_grad()
        loss = torch.nn.functional.mse_loss(model(torch.tensor([[1.0]])), torch.tensor([[5.0]]))
        self.assertEqual(loss.item(), 25.0)
        loss.backward()
        self.assertEqual([p.grad.item() for p in model.parameters()], [0.0, 0.0, 0.0])

    def test_default_training_is_100_cpu_steps_with_consistent_logs(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            model, history = load_module().train()
        self.assertEqual(len(history), 100)
        self.assertTrue(all(p.device.type == "cpu" for p in model.parameters()))
        self.assertLess(history[-1]["loss"], history[0]["loss"])
        self.assertLess(history[0]["loss"], 36.0)
        self.assertTrue(all(b["loss"] <= a["loss"] for a, b in zip(history, history[1:])))
        for row in history:
            self.assertTrue(math.isclose(row["prediction"] ** 2, row["loss"], rel_tol=1e-5, abs_tol=1e-44))
        with torch.no_grad():
            self.assertEqual(history[-1]["prediction"], model(torch.tensor([[1.0]])).item())
        lines = output.getvalue().splitlines()
        self.assertEqual(len(lines), 10)
        for line, row in zip(lines, history[::10]):
            self.assertIn("更新后预测值:", line)
            self.assertIn("更新后损失:", line)
            match = re.search(r"Epoch\s+(\d+).*预测值:\s*([-+\d.eE]+).*损失:\s*([-+\d.eE]+)", line)
            self.assertIsNotNone(match)
            self.assertEqual(int(match[1]), row["epoch"])
            self.assertTrue(math.isclose(float(match[2]), row["prediction"], rel_tol=1e-8))
            self.assertTrue(math.isclose(float(match[3]), row["loss"], rel_tol=1e-8))


if __name__ == "__main__":
    unittest.main()
