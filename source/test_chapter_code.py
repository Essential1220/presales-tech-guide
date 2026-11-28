import contextlib
import io
from pathlib import Path
import runpy
import unittest


ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = (
    ("1.3", "1.3_classification_regression.py", "c14_cls_reg.py"),
    ("1.6", "1.6_classification_metrics.py", "c17_auc_scale.py"),
    ("1.7", "1.7_regression_metrics.py", "c18_final.py"),
    ("1.8", "1.8_ranking_metrics.py", "c19_ndcg.py"),
)


class ChapterCodeTests(unittest.TestCase):
    def test_scripts_have_current_section_paths_and_book_links(self):
        for section, filename, old_name in EXAMPLES:
            with self.subTest(section=section):
                relative = f"source/code/1/{filename}"
                self.assertTrue((ROOT / relative).is_file(), relative)
                self.assertFalse((ROOT / "source/code" / old_name).exists())
                text = (ROOT / f"source/md/1/{section}.md").read_text(encoding="utf-8")
                self.assertIn(f"]({relative})", text)

    def execute(self, filename):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            state = runpy.run_path(str(ROOT / "source/code/1" / filename))
        return state, output.getvalue()

    def test_softmax_normalizes_and_preserves_winner(self):
        state, _ = self.execute("1.3_classification_regression.py")
        probabilities = state["softmax"](state["logits"])
        self.assertAlmostEqual(float(probabilities.sum()), 1.0)
        self.assertEqual(int(probabilities.argmax()), 0)
        self.assertEqual(state["age_band"](18), "成年")
        self.assertEqual(state["age_band"](60), "老年")

    def test_regression_metrics_match_five_point_example(self):
        state, _ = self.execute("1.7_regression_metrics.py")
        self.assertAlmostEqual(float(state["mae"]), 2.74)
        self.assertAlmostEqual(float(state["mse"]), 33.826)
        self.assertAlmostEqual(float(state["r2"]), 1 - 169.13 / 233.8)
        self.assertEqual(len(state["te"]), 400)
        self.assertAlmostEqual(float(state["naive"][0]), float(state["y"][state["tr"]].mean()))

    def test_ranking_changes_ndcg_but_not_hit_rates(self):
        _, output = self.execute("1.8_ranking_metrics.py")
        lines = output.splitlines()
        self.assertEqual(len(lines), 4)
        for line in lines[:2]:
            self.assertIn("精准率=0.50 召回率=1.00", line)
        self.assertIn("NDCG=0.651", lines[0])
        self.assertIn("NDCG=1.000", lines[1])
        self.assertIn("指数增益=False：DCG=4.000，IDCG=4.262，NDCG=0.939", lines[2])
        self.assertIn("指数增益=True：DCG=8.500，IDCG=8.893，NDCG=0.956", lines[3])

    def test_ranking_ideal_score_uses_the_same_cutoff(self):
        state, _ = self.execute("1.8_ranking_metrics.py")
        metrics = state["ranking_metrics"]
        liked = {"A", "C"}
        for n in (1, 2, 4, 5):
            with self.subTest(n=n):
                hits, dcg, idcg = metrics(["A", "C", "B", "D", "E"], liked, n)
                self.assertEqual(sum(hits), min(n, 2))
                self.assertAlmostEqual(dcg / idcg, 1.0)
        _, dcg, idcg = metrics(["B", "A", "D", "C", "E"], liked, 1)
        self.assertEqual(dcg, 0)
        self.assertEqual(idcg, 1)


class ForwardTeachingTests(unittest.TestCase):
    def execute(self, relative):
        with contextlib.redirect_stdout(io.StringIO()):
            return runpy.run_path(str(ROOT / 'source/code' / relative))

    def test_gradient_chain_labels_do_not_claim_a_real_lstm(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            runpy.run_path(str(ROOT / 'source/code/_run/3.9_2.py'))
        text = output.getvalue()
        self.assertIn('不是完整 LSTM', text)
        self.assertIn('四组 W 分别抽样', text)
        self.assertIn('scale=0.8', text)
        self.assertNotIn('加法主干(LSTM)', text)
        self.assertNotIn('W收缩型', text)
        self.assertNotIn('W放大型', text)
        self.assertRegex(text, r'初始状态梯度范数 = [\d.]+e-\d+')

    def test_miniature_gpt_parameters_causality_and_finite_gradients(self):
        import torch
        state = self.execute('c314_mini_gpt.py')
        model = state['model'].eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 123932)
        ids = torch.tensor([[1, 2, 3, 4]])
        changed = torch.tensor([[1, 2, 8, 9]])
        logits, altered = model(ids), model(changed)
        self.assertEqual(tuple(logits.shape), (1, 4, 1500))
        self.assertTrue(torch.allclose(logits[:, :2], altered[:, :2]))
        self.assertFalse(torch.allclose(logits[:, 2:], altered[:, 2:]))
        torch.nn.functional.cross_entropy(logits.reshape(-1, 1500), ids.reshape(-1)).backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_attention_rows_output_and_multihead_parameter_count(self):
        import torch
        state = self.execute('_run/3.11_1.py')
        self.assertTrue(torch.allclose(state['A'].sum(-1), torch.ones(5)))
        self.assertTrue(torch.allclose(state['O'], state['A'] @ state['V']))
        self.assertEqual(tuple(state['out'].shape), (1, 5, 512))
        self.assertEqual(tuple(state['w'].shape), (1, 5, 5))
        self.assertTrue(torch.allclose(state['w'].sum(-1), torch.ones(1, 5)))
        self.assertEqual(sum(p.numel() for p in state['mha'].parameters()), 1050624)

    def test_positions_and_causal_mask_preserve_invariants(self):
        import torch
        state = self.execute('_run/3.12_1.py')
        pe, weights = state['pe'], state['A']
        self.assertEqual(tuple(pe.shape), (50, 16))
        self.assertTrue(torch.allclose(pe[0, 0::2], torch.zeros(8)))
        self.assertTrue(torch.allclose(pe[0, 1::2], torch.ones(8)))
        self.assertTrue(torch.allclose((pe * pe).sum(-1), torch.full((50,), 8.0)))
        self.assertEqual(int(torch.count_nonzero(weights.triu(diagonal=1))), 0)
        self.assertTrue(torch.allclose(weights.sum(-1), torch.ones(4)))
        self.assertTrue(torch.isfinite(weights).all())

    def test_temperature_probabilities_and_finite_sample_frequencies(self):
        import numpy as np
        state = self.execute('_run/4.3_2.py')
        maxima = []
        for temperature in (0.5, 1.0, 2.0):
            p, freq = state['sample'](state['logits'], temperature)
            scaled = state['logits'] / temperature
            expected = np.exp(scaled - scaled.max())
            expected /= expected.sum()
            np.testing.assert_allclose(p, expected)
            self.assertAlmostEqual(float(freq.sum()), 1.0)
            self.assertLess(float(np.max(np.abs(freq - p))), 0.025)
            maxima.append(float(p.max()))
        self.assertGreater(maxima[0], maxima[1])
        self.assertGreater(maxima[1], maxima[2])

    def test_fixed_attention_last_row_matches_manual_probability(self):
        import numpy as np
        state = self.execute('_run/4.3_1.py')
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            state['step_by_step']([0, 1], '吃')
        self.assertIn('[0.156 0.234 0.287 0.191 0.133]', output.getvalue())
        self.assertIn('选出: 吃', output.getvalue())
        x = state['E'][[0, 1]]
        a = np.exp(0.48 * (x @ x.T))
        a /= a.sum(axis=1, keepdims=True)
        logits = (a @ x)[-1] @ state['Wout']
        p = np.exp(logits - logits.max())
        p /= p.sum()
        self.assertEqual(int(p.argmax()), 2)
        self.assertAlmostEqual(float(p[2]), 0.28675536, places=6)


class AucFallbackTests(unittest.TestCase):
    def test_all_tied_scores_get_half_credit_without_sklearn(self):
        import numpy as np
        from unittest.mock import Mock, patch

        rng = Mock()
        rng.normal.side_effect = lambda loc, scale, size: np.full(size, 0.5)
        with patch("numpy.random.default_rng", return_value=rng):
            with patch.dict("sys.modules", {"sklearn.metrics": None}):
                with contextlib.redirect_stdout(io.StringIO()):
                    state = runpy.run_path(str(ROOT / "source/code/1/1.6_classification_metrics.py"))
        self.assertAlmostEqual(float(state["area"]), 0.5)


if __name__ == "__main__":
    unittest.main()
