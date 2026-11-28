"""Part 3: offline, bounded numerical oracles and manuscript preservation."""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

SOURCE = Path(__file__).resolve().parent
CODE = SOURCE / "code" / "3"
# Frozen from the incoming manuscript, before this review's edits.
PRESERVATION = {'3.1.md': ['85c2389174e54f0d181a53cc0cd6fedeaa249e24e2ca86572945e7b21ab93ba7', '00df43091a396166f1ba16159e595811cbf16f10d62d3ae18a06078d88bd95f0'], '3.10.md': ['a77eea01af2cafdc52f66f196c7e40f6d0265c9f281b22292ec985b51ca40eea', '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945'], '3.11.md': ['6bfbe98138fc09f63841225d9926e87ec3769deb891c5d9ec14294f872023835', '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945'], '3.12.md': ['a2d28ae5c11b99338f82806513bcf7640a8f7066c85cc942f67ded02c24fd8b9', '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945'], '3.13.md': ['b898a593a5d3acd976b28ed91e6dae46231a6a360d17bb57ec10d32a2ec222fb', 'cef16e79ece98bb6d0bd377874233bce02147dd16e8533d64ea9270dea44ef8b'], '3.14.md': ['17e89dadf10c90f2d28a2a2780a04f0681a7f04d9d40d84ccc28d37b367537d4', '336d083145f9041335cf0c7e98d210829152edf151c062ffd1fa062ab293b47f'], '3.15.md': ['076484846e9b0c22e81c59a8f6011c9fb1217cecf8e3ddbd8f359bccb2132eef', '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945'], '3.16.md': ['9b76904cfd27f4f8b438907f87a8c482852449ee55fcd04e273757ccda22117c', '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945'], '3.17.md': ['c6a2a085d03d3e9900e6e410c5258794ce5171dc11a89f8ab85893bf2e11dc15', '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945'], '3.18.md': ['ed8680d05a92b21f90692b6496802149a5e2970700b391f89a673ff4bc510732', '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945'], '3.19.md': ['e5a62f7fc50db612fbac07a00f9715f694cd5a287cf26dd5d18584eaac4684f0', '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945'], '3.2.md': ['49926168363d3c8d95b6fd25ee6b7e7a3f7a0f1850bd6972b67a58fb73089675', '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945'], '3.3.md': ['8861e1518ff48d15d834ac887f243a49104808852646054253771fc5036c9104', '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945'], '3.4.md': ['feeb8a808355e7eaef87c81374cbb88f4e670fdea7f8fc9ba4dcce3681a9521a', '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945'], '3.5.md': ['a7e8f03a1b9c1bf787d3e5cf7bf8d5a9e0e620d5ae34fcd972ddf35ad21648c9', 'be40b54a6feb234a5c2013b7ce921c9b7f389354c7cdfa775dc698dee1cb647c'], '3.6.md': ['fa0c5c3eaae916dab28acee5c940509d5ad9d52b7d6da85ae86f4864a79e0ffa', '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945'], '3.7.md': ['c2756bc6b70346e14fc4a4db52bb1fd3de7581192a9650b5b89fcb9f5391b455', '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945'], '3.8.md': ['835b1830fff6031f98eafd61a0ec95d2e72e0d81d43bf13474b0a2837d74108b', '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945'], '3.9.md': ['06ac4cd5755726a30ab87d20e9306044c3684184189a6adb027232bfc702e7cf', '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945']}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode("utf-8")).hexdigest()


def fingerprints(text):
    anchors = re.findall(r'\{#([^}\s]+)\}|\bid=[\'"]([^\'"]+)[\'"]', text)
    images = [image for image in re.findall(r'<svg\b[\s\S]*?</svg>|<img\b[^>]*>|!\[[^\]]*\]\([^)]+\)', text, re.I)
              if 'data-diagram=' not in image]
    return [digest(anchors), digest(images)]


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), CODE / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def definitions_only(name):
    """Read shared teaching definitions without executing their training demos."""
    path = SOURCE / "code" / name
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))]
    ns = {}
    exec(compile(tree, str(path), "exec"), ns)
    return ns


class Part3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_incoming_anchors_images_utf8_and_endings(self):
        files = sorted((SOURCE / "md" / "3").glob("*.md"))
        self.assertEqual({f.name for f in files}, {f"3.{n}.md" for n in range(1, 20)})
        self.assertEqual(set(PRESERVATION), {f.name for f in files})
        for f in files:
            with self.subTest(file=f.name):
                data = f.read_bytes()
                self.assertFalse(data.startswith(b"\xef\xbb\xbf"))
                text = data.decode("utf-8", errors="strict")
                self.assertNotIn("\ufffd", text)
                self.assertTrue(text.rstrip().endswith("---"))
                self.assertEqual(fingerprints(text), PRESERVATION[f.name])
                for relative in re.findall(r'\]\((source/[^)\s]+)\)', text):
                    self.assertTrue((SOURCE.parent / relative.split("#")[0]).is_file(), relative)

    def test_owned_imports_do_not_train_print_download_or_write(self):
        for path in sorted(CODE.glob("*.py")):
            output = io.StringIO()
            with self.subTest(file=path.name), contextlib.redirect_stdout(output), \
                    patch("socket.socket", side_effect=AssertionError("offline only")), \
                    patch("builtins.open", side_effect=AssertionError("no runtime file I/O")), \
                    patch.object(torch.optim.Optimizer, "step", side_effect=AssertionError("no training")):
                load(path.name)
            self.assertEqual(output.getvalue(), "")

    def test_backprop_against_independent_autograd_and_central_difference(self):
        m = load("3.5_backprop.py")
        for w, x, target, relu in [((2, 3, -1), 1., 0., True),
                                   ((1, 2, -1), 1., 5., True),
                                   ((-2, 3, -1), 1., 5., True),
                                   ((2, -3, -1), 1., 5., True),
                                   ((-2, 3, -1), .7, 5., False)]:
            weights = torch.tensor(w, dtype=torch.float64, requires_grad=True)
            a = weights[0] * x
            a = F.relu(a) if relu else a
            a = weights[1] * a
            a = F.relu(a) if relu else a
            loss = (weights[2] * a - target).square()
            oracle = torch.autograd.grad(loss, weights)[0].numpy()
            np.testing.assert_allclose(m.manual_grad(w, x, target, relu), oracle, atol=1e-10)
            np.testing.assert_allclose(m.numeric_gradient(w, x, target, relu), oracle, atol=1e-6)
        np.testing.assert_allclose(m.sgd_step((2, 3, -1), (36, 24, -72), .01), [1.64, 2.76, -.28])
        self.assertAlmostEqual(m.forward_loss((.72, 1.86, -.72), 1, 5), 35.571967922176)

    def test_shared_parameter_paths_add_gradients(self):
        w = torch.tensor(2., requires_grad=True)
        (3 * w + w.square()).backward()
        self.assertEqual(w.grad.item(), 7.)

    def test_softmax_ce_logits_gradient_reduction_and_ignore_index(self):
        z = torch.tensor([[800., 799., 798.], [1., -1., 2.], [9., 3., 0.]], dtype=torch.float64, requires_grad=True)
        y = torch.tensor([0, 2, -100])
        mean = F.cross_entropy(z, y, ignore_index=-100)
        maximum = z.detach().numpy()[:2].max(1, keepdims=True)
        shifted = z.detach().numpy()[:2] - maximum
        logsum = np.log(np.exp(shifted).sum(1))
        expected = (logsum - shifted[np.arange(2), [0, 2]]).mean()
        self.assertAlmostEqual(mean.item(), expected, places=12)
        g = torch.autograd.grad(mean, z, retain_graph=True)[0]
        p = np.exp(shifted) / np.exp(shifted).sum(1, keepdims=True)
        p[np.arange(2), [0, 2]] -= 1
        np.testing.assert_allclose(g[:2].numpy(), p / 2, atol=1e-13)
        self.assertTrue(torch.equal(g[2], torch.zeros(3, dtype=z.dtype)))
        summed = F.cross_entropy(z, y, reduction="sum")
        np.testing.assert_allclose(torch.autograd.grad(summed, z)[0].numpy(), 2 * g.numpy(), atol=1e-13)
        self.assertAlmostEqual(F.cross_entropy(z + 10000, y).item(), mean.item(), places=12)
        self.assertNotAlmostEqual(F.cross_entropy(z.softmax(-1), y).item(), mean.item(), places=4)

    def test_mse_mean_divides_by_all_elements_and_binary_uses_threshold(self):
        x = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
        F.mse_loss(x, torch.zeros_like(x)).backward()
        torch.testing.assert_close(x.grad, 2 * x.detach() / 4)
        logits = torch.tensor([[-2.], [2.]])
        self.assertEqual((logits[:, 0] >= 0).tolist(), [False, True])
        self.assertEqual(logits.argmax(-1).tolist(), [0, 0])

    def test_unequal_microbatches_equal_sample_mean_not_mean_of_means(self):
        x, y = torch.tensor([1., 2., 3.]), torch.tensor([0., 1., 2.])
        w = torch.tensor(.3, requires_grad=True)
        expected = torch.autograd.grad(F.mse_loss(w * x, y), w)[0]
        w = torch.tensor(.3, requires_grad=True)
        for sl in (slice(0, 2), slice(2, 3)):
            (F.mse_loss(w * x[sl], y[sl], reduction="sum") / len(x)).backward()
        torch.testing.assert_close(w.grad, expected)

    def test_adam_adamw_and_plain_sgd_decay(self):
        m = load("3.7_regularization.py")
        for wd in (.1, .01, .001):
            self.assertAlmostEqual(m.decay_without_data_gradient(torch.optim.AdamW, wd), (1 - .01 * wd) ** 100, places=5)
        w = torch.nn.Parameter(torch.tensor([2.], dtype=torch.float64))
        opt = torch.optim.SGD([w], lr=.1, weight_decay=.3)
        w.grad = torch.tensor([.4], dtype=torch.float64)
        opt.step()
        self.assertAlmostEqual(w.item(), (1 - .1 * .3) * 2 - .1 * .4)
        # Constant gradient scale is normalized away in Adam, not reversed.
        values = []
        for gradient in (.01, 100.):
            p = torch.nn.Parameter(torch.tensor([0.], dtype=torch.float64))
            opt = torch.optim.Adam([p], lr=.01)
            p.grad = torch.tensor([gradient], dtype=torch.float64)
            opt.step()
            values.append(p.item())
        self.assertAlmostEqual(*values, places=7)

    def test_bn_biased_batch_var_unbiased_running_var_and_eval_boundary(self):
        x = torch.tensor([[1.], [3.], [10.], [14.]], dtype=torch.float64)
        bn = torch.nn.BatchNorm1d(1, affine=False, momentum=.1, dtype=torch.float64)
        got = bn(x)
        torch.testing.assert_close(got, (x - 7) / math.sqrt(27.5 + bn.eps))
        self.assertAlmostEqual(bn.running_var.item(), .9 + .1 * 110 / 3)
        before = bn.running_mean.clone()
        with torch.no_grad():
            bn(x)  # no_grad does not switch BN to eval.
        self.assertFalse(torch.equal(before, bn.running_mean))
        bn.eval()
        stats = bn.running_mean.clone()
        torch.testing.assert_close(bn(x[:1]), bn(x)[:1])
        torch.testing.assert_close(stats, bn.running_mean)
        ln = torch.nn.LayerNorm(2, elementwise_affine=False, dtype=torch.float64)
        torch.testing.assert_close(ln(torch.tensor([[1., 3.], [10., 14.]], dtype=torch.float64)),
                                   torch.tensor([[-1., 1.], [-1., 1.]], dtype=torch.float64), atol=6e-6, rtol=0)

    def test_dropout_expectation_and_eval_identity(self):
        m = load("3.7_regularization.py")
        self.assertEqual(m.inverted_dropout([2, 4, 6, 8], [1, 0, 1, 0], .5), [4, 0, 12, 0])
        with torch.random.fork_rng():
            rows, evaluated = m.dropout_samples()
        self.assertEqual(evaluated, [2, 4, 6, 8])
        self.assertTrue(all(v in (0, 2 * x) for row in rows for v, x in zip(row, evaluated)))

    def test_plateau_patience_is_exceeded_not_reached(self):
        w = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.SGD([w], lr=.1)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=.5, patience=2)
        rates = []
        for loss in (1., 1.1, 1.1, 1.1):
            sched.step(loss)
            rates.append(opt.param_groups[0]["lr"])
        self.assertEqual(rates, [.1, .1, .1, .05])
        text = (SOURCE / "md/3/3.8.md").read_text(encoding="utf-8")
        self.assertIn("超过", text)
        self.assertIn("第 3 次", text)

    def test_schedule_values_against_closed_forms(self):
        m = load("3.8_lr_schedules.py")
        for name, formula in [("step", lambda t: .1 * .1 ** (t // 30)),
                              ("multistep", lambda t: .1 * .1 ** ((t >= 30) + (t >= 80))),
                              ("exponential", lambda t: .1 * .95 ** t),
                              ("cosine", lambda t: .05 * (1 + math.cos(math.pi * t / 100)))]:
            make, steps = m.SCHEDULES[name]
            np.testing.assert_allclose(m.trace(make, steps), [formula(t) for t in range(steps + 1)], atol=1e-12)
        self.assertEqual(m.warmup_cosine(0), .01)
        self.assertAlmostEqual(m.warmup_cosine(55), .05)
        self.assertAlmostEqual(m.warmup_cosine(100), 0.)

    def test_cnn_resnet_shapes_parameters_and_no_broadcast_shortcuts(self):
        m = load("3.9_resnet20.py")
        model = m.resnet20().eval()
        before = {n: b.clone() for n, b in model.named_buffers()}
        self.assertEqual(m.stage_shapes(model, batch=2), [(2, 16, 32, 32), (2, 16, 32, 32), (2, 32, 16, 16), (2, 64, 8, 8), (2, 10)])
        self.assertEqual(sum(p.numel() for p in model.parameters()), 272474)
        self.assertEqual(sum(p.numel() for p in m.BasicBlock(16, 32, 2).parameters()), 14528)
        for n, b in model.named_buffers():
            torch.testing.assert_close(b, before[n])
        for size, kernel, padding, stride, dilation in [(33, 3, 1, 2, 1), (224, 3, 0, 2, 1), (12, 3, 2, 2, 2)]:
            conv = torch.nn.Conv2d(1, 1, kernel, stride, padding, dilation=dilation)
            expected = (size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1
            self.assertEqual(conv(torch.zeros(1, 1, size, size)).shape[-1], expected)

    def test_scalar_recurrence_gradient_against_finite_difference(self):
        m = load("3.4_structure_calculations.py")
        states = m.rnn_states([1, 0, 0])
        expected = math.prod(.5 * (1 - h * h) for h in states)
        eps = 1e-5
        got = (m.rnn_states([1, 0, 0], initial=eps)[-1] - m.rnn_states([1, 0, 0], initial=-eps)[-1]) / (2 * eps)
        self.assertAlmostEqual(got, expected, places=10)

    def test_recall_dimensions_forget_bias_and_probe_denominator(self):
        m = load("3.11_delayed_recall.py")
        gen = torch.Generator().manual_seed(5)
        x, y = m.make_batch(4, 7, gen)
        self.assertTrue(torch.equal(x[:, 0], y))
        self.assertTrue(torch.all(x[:, -1] == m.QUERY))
        for kind, count in [("RNN", 2024), ("GRU", 5224), ("LSTM", 6824)]:
            model = m.Recall(kind)
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            self.assertEqual(tuple(model(x).shape), (4, 8))
            if kind == "LSTM":
                torch.testing.assert_close(model.rnn.bias_ih_l0[32:64] + model.rnn.bias_hh_l0[32:64], torch.ones(32))
        with patch.object(m, "make_batch", return_value=(x, y)):
            model = m.Recall("GRU")
            first, denominator = m.first_position_grad(model, length=7)
            model.zero_grad()
            logits, emb = model(x, return_emb=True)
            F.cross_entropy(logits, y).backward()
            self.assertAlmostEqual(first, emb.grad.norm(dim=-1).mean(0)[0].item())
            self.assertAlmostEqual(denominator, emb.grad.norm(dim=-1).mean(0)[-2].item())

    def test_seq2seq_shift_dimensions_greedy_not_teacher_forcing(self):
        m = load("3.12_copy_attention.py")
        src, inp, target = m.make_batch(3, 5, torch.Generator().manual_seed(0))
        torch.testing.assert_close(inp[:, 1:], src.flip(1))
        torch.testing.assert_close(target[:, :-1], src.flip(1))
        self.assertTrue(torch.all(inp[:, 0] == m.BOS))
        self.assertTrue(torch.all(target[:, -1] == m.EOS))
        for attn, count in [(False, 39309), (True, 40141)]:
            model = m.Seq2Seq(attn).eval()
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            self.assertEqual(tuple(model(src, inp).shape), (3, 6, m.VOCAB))
            # The parallel teacher-forced path must match explicitly unrolled GRU steps.
            with torch.no_grad():
                enc, h = model.encode(src)
                rows = []
                for t in range(inp.size(1)):
                    dec, h = model.decoder(model.tgt_emb(inp[:, t:t + 1]), h)
                    rows.append(model.step_logits(dec, enc))
                torch.testing.assert_close(model(src, inp), torch.cat(rows, 1))
            generated = model.generate(src, 6)
            self.assertEqual(tuple(generated.shape), (3, 6))
            self.assertFalse(generated.requires_grad)
            self.assertIsNone(next(model.parameters()).grad)

    def test_causal_attention_future_perturbation_and_rectangular_cross_attention(self):
        m = load("3.4_structure_calculations.py")
        vectors = [[1., 0.], [0., 1.], [1., 1.]]
        weights, out = m.self_attention(vectors, causal=True)
        _, changed = m.self_attention(vectors[:2] + [[999., -999.]], causal=True)
        np.testing.assert_allclose(out[:2], changed[:2], atol=0)
        for i, row in enumerate(weights):
            self.assertAlmostEqual(sum(row), 1.)
            self.assertTrue(all(v == 0 for v in row[i + 1:]))
        ns = definitions_only("c312_mini_transformer.py")
        q, k, v = torch.randn(2, 4), torch.randn(5, 4), torch.randn(5, 3)
        expected = F.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(ns["attention"](q, k, v), expected)
        self.assertEqual(tuple(expected.shape), (2, 3))
        q = torch.randn(4, 3)
        torch.testing.assert_close(ns["attention"](q, q, q, True), F.scaled_dot_product_attention(q, q, q, is_causal=True))

    def test_multihead_merge_matches_independent_head_loop(self):
        q, k, v = [torch.randn(2, 5, 8) for _ in range(3)]
        split = lambda x: x.reshape(2, 5, 2, 4).transpose(1, 2)
        qs, ks, vs = map(split, (q, k, v))
        out = (qs @ ks.transpose(-2, -1) / 2).softmax(-1) @ vs
        merged = out.transpose(1, 2).reshape(2, 5, 8)
        independent = torch.cat([F.scaled_dot_product_attention(q[:, :, i:i + 4], k[:, :, i:i + 4], v[:, :, i:i + 4]) for i in (0, 4)], -1)
        torch.testing.assert_close(merged, independent)
        self.assertFalse(torch.allclose(out.reshape(2, 5, 8), independent))

    def test_rope_relative_position_and_swiglu_parameter_arithmetic(self):
        rotate = lambda v, a: np.array([v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)])
        q, k, theta = np.array([1., .5]), np.array([-.3, 1.2]), .1
        for m, n in [(3, 1), (30, 28), (100, 98)]:
            self.assertAlmostEqual(rotate(q, m * theta) @ rotate(k, n * theta), q @ rotate(k, (n - m) * theta), places=12)
            self.assertAlmostEqual(np.linalg.norm(rotate(q, m * theta)), np.linalg.norm(q))
        self.assertEqual(3 * 512 * 1365, 2096640)
        self.assertEqual(2 * 512 * 2048, 2097152)
        self.assertAlmostEqual(4098 / 23512130 * 100, .017429301386, places=10)

    def test_sgns_single_step_gradient_against_autograd_and_large_logits(self):
        m = load("3.10_sgns.py")
        params = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in ([.1, .2], [.3, -.1], [-.2, .4])]
        v, pos, neg = params
        loss = F.softplus(-(v @ pos)) + F.softplus(v @ neg)
        grads = torch.autograd.grad(loss, params)
        got = m.one_step(*(p.detach().numpy() for p in params), lr=.5)
        np.testing.assert_allclose(got["grad_v"], grads[0].numpy(), atol=1e-13)
        self.assertAlmostEqual(got["loss"], loss.item(), places=12)
        nv, np_, nn_ = [p.detach() - .5 * g for p, g in zip(params, grads)]
        self.assertAlmostEqual(got["new_s_pos"], (nv @ np_).item())
        self.assertAlmostEqual(got["new_s_neg"], (nv @ nn_).item())
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            extreme = m.one_step(np.array([1000.]), np.array([-1.]), np.array([1.]), .01)
        self.assertTrue(math.isfinite(extreme["loss"]))
        self.assertAlmostEqual(extreme["loss"], 2000.)

    def test_sgns_repeated_negatives_use_one_frozen_parameter_state(self):
        m = load("3.10_sgns.py")
        # Duplicate negatives deliberately expose sequential/stale-vector updates.
        rng = np.random.default_rng(7)
        initial = rng.normal(0, .1, (3, 2))
        wi = torch.tensor(initial, dtype=torch.float64, requires_grad=True)
        wo = torch.zeros(3, 2, dtype=torch.float64, requires_grad=True)
        for c, o in [(0, 1), (0, 1), (2, 1)]:
            loss = F.softplus(-(wi[c] @ wo[o])) + 3 * F.softplus(wi[c] @ wo[2])
            gi, go = torch.autograd.grad(loss, (wi, wo))
            wi = (wi - .05 * gi).detach().requires_grad_()
            wo = (wo - .05 * go).detach().requires_grad_()
        class FixedRng:
            def normal(self, *args):
                return initial.copy()
            def integers(self, low, high, size):
                return np.full(size, 2)
        with patch.object(m, "pairs", return_value=(["a", "b", "c"], {}, [(0, 1), (0, 1), (2, 1)])), patch.object(m.np.random, "default_rng", return_value=FixedRng()):
            _, _, result = m.train(dim=2, epochs=1, lr=.05, k=3)
        np.testing.assert_allclose(result, wi.detach().numpy(), rtol=1e-12, atol=1e-12)

    def test_freezing_boundary_includes_stale_gradients(self):
        frozen = torch.nn.Parameter(torch.tensor([2.]))
        opt = torch.optim.SGD([frozen], lr=.1)
        frozen.grad = torch.ones_like(frozen)
        frozen.requires_grad_(False)
        opt.step()
        self.assertAlmostEqual(frozen.item(), 1.9, places=6)
        frozen.grad = None
        head = torch.nn.Parameter(torch.ones(1))
        before = frozen.detach().clone()
        opt = torch.optim.SGD([head], lr=.1)
        (head * frozen).sum().backward()
        opt.step()
        torch.testing.assert_close(frozen, before)
        self.assertIsNone(frozen.grad)

    def test_majority_baseline_uses_training_labels(self):
        m = load("3.17_circle_test.py")
        x = np.zeros((3, 2))
        train, test = np.array([1., 1., 0.]), np.array([0., 0., 1.])
        stub = lambda *a, **k: lambda inputs: np.zeros(len(inputs))
        with patch.object(m, "make", side_effect=[(x, train), (x, test)]), patch.object(m, "fit_logistic", side_effect=stub), patch.object(m, "fit_twonet", side_effect=stub):
            rows = m.compare(n_train=3, n_test=3)
        self.assertEqual(rows["多数类基线"], (2 / 3, 1 / 3))

    def test_circle_training_has_no_access_to_test_set(self):
        m = load("3.17_circle_test.py")
        x, y = m.make(12, 0)
        calls = []
        def fit(features, labels, **kwargs):
            calls.append((features.shape[0], labels.copy()))
            return lambda inputs: np.zeros(len(inputs))
        with patch.object(m, "fit_logistic", side_effect=fit), patch.object(m, "fit_twonet", side_effect=fit):
            rows = m.compare(n_train=12, n_test=23)
        self.assertEqual([n for n, _ in calls], [12, 12, 12])
        for _, labels in calls:
            np.testing.assert_array_equal(labels, y)
        self.assertEqual(len(rows), 4)
        self.assertEqual(x.shape, (12, 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
