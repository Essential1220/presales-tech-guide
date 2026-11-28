"""第九篇最终边界回归；不下载数据，不扩大训练预算。"""
import copy
import importlib.util
import math
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parent


def load(n):
    name = f"part9_final_{n}"
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / "9" / f"9.{n}_demo.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FinalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.a, cls.b, cls.c, cls.d, cls.e = [load(n) for n in range(1, 6)]

    def test_bpe_frequency_overlap_and_boundaries(self):
        t = self.a.train_byte_bpe(("aaaa",), 2)
        self.assertEqual(t.merges, ((b"a", b"a"), (b"aa", b"aa")))
        self.assertEqual(t.encode("aaaa"), [257])
        self.assertEqual(self.a.train_byte_bpe(("ab ab",), 8).encode("ab ab"), [256, 32, 256])
        byte = self.a.train_byte_bpe((), 0)
        self.assertEqual(byte.decode(byte.encode("汉🧪\n")), "汉🧪\n")
        with self.assertRaises(UnicodeDecodeError):
            byte.decode([0xe6])

    def test_parameter_formula_respects_mlp_width(self):
        for ratio in (2, 4):
            config = self.a.ModelConfig(vocab_size=22, mlp_ratio=ratio)
            model = self.a.TinyGPT(config)
            self.assertEqual(self.a.parameter_count(config), sum(p.numel() for p in model.parameters()))

    def test_fim_rejects_marker_collision_and_duplicate_markers(self):
        with self.assertRaises(ValueError):
            self.b.fim_transform("<MID>", "m", "s")
        with self.assertRaises(ValueError):
            self.b.restore_fim("<PRE>p<SUF>s<MID>m<MID>x")
        transformed, _, source = self.b.fim_transform("p", "m", "s")
        self.assertEqual(self.b.restore_fim(transformed), source)

    def test_rms_is_per_head_not_across_keys(self):
        x = torch.tensor([[3., 4.], [0., 1.]], dtype=torch.float64)
        expected = torch.stack([row / math.sqrt(sum(v*v for v in row.tolist()) / 2 + 1e-5) for row in x])
        torch.testing.assert_close(self.c.rms_norm(x), expected)
        torch.testing.assert_close(self.c.rms_norm(x)[0], self.c.rms_norm(x[:1])[0])
        q = [3 / math.sqrt(12.5 + 1e-5), 4 / math.sqrt(12.5 + 1e-5)]
        keys = [[3., 4.], [0., 1.], [-3., -4.]]
        scores = [sum(a*b for a, b in zip(q, [v / math.sqrt(sum(w*w for w in key)/2 + 1e-5) for v in key])) / math.sqrt(2) for key in keys]
        probabilities = [math.exp(s) / sum(math.exp(v) for v in scores) for s in scores]
        self.assertAlmostEqual(-sum(p*math.log(p) for p in probabilities), 0.804655, places=6)
        self.assertEqual(len(self.b.ngram_set("the cat sat on the mat.\n", 8)), 17)
        self.assertEqual(len(self.b.ngram_set("the cat sat on the mat!\n", 8)), 17)

    def test_evaluation_includes_exact_final_window_and_token_mean(self):
        windows = self.a.evaluation_windows(torch.arange(32), 16)
        self.assertEqual(windows.shape, (2, 16))
        self.assertEqual(windows[-1, -1].item(), 31)
        self.assertEqual(self.a.evaluation_windows(torch.arange(16), 16).shape, (1, 16))
        with self.assertRaises(ValueError):
            self.a.evaluation_windows(torch.arange(16), 1)
        logits = torch.tensor([[[2., 0.], [0., 0.], [0., 2.]]])
        expected = (math.log1p(math.exp(-2)) * 2 + math.log(2)) / 3
        self.assertAlmostEqual(self.a.cross_entropy(logits, torch.tensor([[0, 1, 1]])).item(), expected, places=7)

    def test_checkpoint_is_snapshot_not_live_reference(self):
        t = self.e.tiny
        tokenizer = t.build_tokenizer()
        model = t.TinyGPT(t.ModelConfig(vocab_size=22))
        config = self.e.TrainConfig(steps=2)
        optimizer = self.e.build_optimizer(model, config)
        generator = torch.Generator().manual_seed(42)
        train = t.encode_documents(tokenizer, t.TRAIN_DOCUMENTS)
        val = t.encode_documents(tokenizer, t.VALIDATION_DOCUMENTS)
        history = [{"step": 0}]
        cp = self.e.make_checkpoint(model, optimizer, generator, config, 0, history, 0, 3., copy.deepcopy(model.state_dict()), self.e.data_signature(tokenizer, train, val))
        saved = copy.deepcopy(cp)
        with torch.no_grad():
            next(model.parameters()).add_(1)
        history.append({"step": 1})
        self.assertEqual(self.e.max_parameter_error(cp["model"], saved["model"]), 0.)
        self.assertEqual(cp["history"], saved["history"])

    def test_gqa_bytes_and_roofline_independent_units(self):
        self.assertEqual(self.d.kv_cache_bytes(32, 4096, 32, 4096, 1, 2, kv_groups=8), 2**29)
        result = self.d.roofline_account(7264, 16, 4, 1e12, 1e12)
        self.assertEqual(result["lower_bound_seconds"], 232448 / 1e12)

    def test_short_resume_and_document_integrity(self):
        result = self.e.train_with_resume(self.e.TrainConfig(steps=4, eval_every=2, train_repeats=2, validation_repeats=2, test_repeats=1, max_seconds=30))
        self.assertEqual(result["resume_error"], 0.)
        self.assertEqual(result["completed_steps"], 4)
        import re
        ids = []
        for n in range(1, 6):
            data = (ROOT / "md" / "9" / f"9.{n}.md").read_bytes()
            self.assertFalse(data.startswith(b"\xef\xbb\xbf"))
            text = data.decode("utf-8")
            self.assertTrue(text.rstrip().endswith("---"))
            ids.extend(re.findall(r"\{#([^}]+)\}", text))
        self.assertEqual(len(ids), len(set(ids)))


if __name__ == "__main__":
    unittest.main()
