"""第 9 篇脚本、数值口径与正文契约的回归测试。"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import math
from pathlib import Path
import re
import sys
import unittest
from unittest import mock

import torch


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source"
CODE = SOURCE / "code" / "9"
MD = SOURCE / "md" / "9"


def load_demo(number: str):
    path = CODE / f"9.{number}_demo.py"
    name = f"part9_demo_{number.replace('.', '_')}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run_main(module, *arguments: str) -> str:
    output = io.StringIO()
    with mock.patch.object(sys, "argv", [module.__file__, *arguments]):
        with contextlib.redirect_stdout(output):
            module.main()
    return output.getvalue()


class Part9TokenizerAndModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.demo = load_demo("1")

    def test_bpe_default_numbers_are_reproducible(self):
        text = "".join(self.demo.BPE_CORPUS)
        tokenizer = self.demo.train_byte_bpe(self.demo.BPE_CORPUS, 12)
        encoded = tokenizer.encode(text)
        self.assertEqual(len(tokenizer.merges), 12)
        self.assertEqual(tokenizer.vocab_size, 268)
        self.assertEqual(len(text.encode("utf-8")), 255)
        self.assertEqual(len(encoded), 216)
        self.assertEqual(tokenizer.decode(encoded), text)

    def test_bpe_is_deterministic_and_has_byte_fallback(self):
        first = self.demo.train_byte_bpe(self.demo.BPE_CORPUS, 12)
        second = self.demo.train_byte_bpe(tuple(reversed(self.demo.BPE_CORPUS)), 12)
        self.assertEqual(first.merges, second.merges)
        for text in (self.demo.BPE_OOV_TEXT, "空格 换行\n\temoji 🧪", "café"):
            with self.subTest(text=text):
                self.assertEqual(first.decode(first.encode(text)), text)
        self.assertEqual(self.demo.pretokenize("中文_abc 123!\n🧪"), ["中", "文", "_", "abc", " ", "123", "!", "\n", "🧪"])

    def test_zero_merges_and_invalid_merge_count(self):
        tokenizer = self.demo.train_byte_bpe(("abc",), 0)
        self.assertEqual(tokenizer.vocab_size, 256)
        self.assertEqual(tokenizer.encode("abc"), [97, 98, 99])
        with self.assertRaises(ValueError):
            self.demo.train_byte_bpe(("abc",), -1)

    def test_character_tokenizer_is_fitted_only_on_training_text(self):
        tokenizer = self.demo.build_tokenizer()
        self.assertEqual(tokenizer.vocab_size, 22)
        self.assertEqual(tokenizer.decode(tokenizer.encode("the cat")), "the cat")
        with self.assertRaises(ValueError):
            tokenizer.encode("🧪")

    def test_shifted_window_and_model_shapes(self):
        tokenizer = self.demo.build_tokenizer()
        data = self.demo.encode_documents(tokenizer, self.demo.TRAIN_DOCUMENTS)
        inputs, targets = self.demo.shifted_window(data, 3, 16)
        torch.testing.assert_close(targets, data[4:20])
        self.assertEqual(tokenizer.decode(inputs.tolist()), " cat sat on the ")
        model = self.demo.TinyGPT(self.demo.ModelConfig(vocab_size=22)).eval()
        logits, trace, weights = model(inputs.unsqueeze(0), return_trace=True)
        self.assertEqual(tuple(logits.shape), (1, 16, 22))
        self.assertEqual(trace["token_embeddings"], (1, 16, 16))
        self.assertEqual(trace["position_embeddings"], (16, 16))
        self.assertEqual(tuple(weights[0].shape), (1, 2, 16, 16))
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 7264)
        self.assertEqual(self.demo.parameter_count(model.config), 7264)
        self.assertAlmostEqual(math.log(22), 3.091042, places=6)

    def test_causal_mask_blocks_future_and_preserves_prefix(self):
        torch.manual_seed(42)
        model = self.demo.TinyGPT(self.demo.ModelConfig(vocab_size=22)).eval()
        original = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]])
        changed = original.clone()
        changed[:, 4:] = 9
        with torch.no_grad():
            before, _, weights = model(original, return_trace=True)
            after = model(changed)
        torch.testing.assert_close(before[:, :4], after[:, :4], rtol=0, atol=0)
        for weight in weights:
            self.assertEqual(torch.triu(weight, diagonal=1).sum().item(), 0.0)

    def test_demo_cli_reports_verified_shapes(self):
        output = run_main(self.demo)
        self.assertIn("bpe: merges=12 base_bytes=256 vocab=268 bytes=255 tokens=216 compression=1.180556x", output)
        self.assertIn("parameters_total=7264 formula=7264 match=True", output)
        self.assertIn("causal_future_weight_sum=0.0", output)


class Part9CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_demo("1")
        cls.demo = load_demo("2")

    def test_exact_dedup_and_quality_rule_are_separate(self):
        raw = ("keep\n", "keep\n", "", "BUY NOW\n")
        unique = self.demo.exact_deduplicate(raw)
        self.assertEqual(unique, ["keep\n", "BUY NOW\n"])
        self.assertEqual(self.demo.quality_filter(unique), ["keep\n"])

    def test_ngram_overlap_is_a_review_signal(self):
        original = self.model.TRAIN_DOCUMENTS[0]
        variant = original[:-2] + "!\n"
        shared = self.demo.ngram_set(original, 8) & self.demo.ngram_set(variant, 8)
        self.assertNotEqual(original, variant)
        self.assertEqual(len(shared), 15)

    def test_fim_restores_exact_source(self):
        source = "def add(a, b):\n    return a + b\n\nprint(add(1, 2))\n"
        prefix = "def add(a, b):\n"
        middle = "    return a + b\n"
        suffix = "\nprint(add(1, 2))\n"
        transformed, parsed_prefix, restored = self.demo.fim_transform(prefix, middle, suffix)
        self.assertEqual(parsed_prefix, prefix)
        self.assertEqual(restored, source)
        self.assertEqual(self.demo.restore_fim(transformed), source)
        self.assertEqual(transformed, "<PRE>" + prefix + "<SUF>" + suffix + "<MID>" + middle)

    def test_demo_cli_counts_and_mixture(self):
        output = run_main(self.demo)
        self.assertIn("raw_documents=17 exact_nonempty_unique=15 exact_or_empty_removed=2", output)
        self.assertIn("quality_removed=1 final_documents=14", output)
        self.assertIn("split train: documents=8 chars=203 tokens=203 unknown=0", output)
        self.assertIn("train_validation_shared_ngrams=80 exact_document_overlap=0 exact_line_overlap=0", output)
        self.assertIn("one_long: documents=1 tokens=24 file_share=0.076923 token_share=0.400000", output)
        self.assertIn("fim_restored=True parser_restored=True", output)


class Part9GradientAndStabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = load_demo("3")

    def test_scalar_cross_entropy_gradient_matches_hand_and_numeric(self):
        logit = torch.tensor(-0.3, dtype=torch.float64, requires_grad=True)
        loss = self.demo.scalar_loss(logit)
        loss.backward()
        probability = torch.sigmoid(logit.detach())
        numeric = self.demo.numeric_gradient(self.demo.scalar_loss, logit.detach())
        self.assertAlmostEqual(loss.item(), 0.554355, places=6)
        self.assertAlmostEqual(logit.grad.item(), probability.item(), places=12)
        self.assertAlmostEqual(logit.grad.item(), numeric.item(), places=9)

    def test_warmup_cosine_values(self):
        points = [1, 10, 20, 50, 100]
        rates = [self.demo.cosine_with_warmup(step, 100, 10, 0.003, 0.0003) for step in points]
        for actual, expected in zip(rates, (0.0003, 0.003, 0.002918585, 0.001884425, 0.0003)):
            self.assertAlmostEqual(actual, expected, places=9)
        with self.assertRaises(ValueError):
            self.demo.cosine_with_warmup(0, 100, 10, 0.003)

    def test_z_loss_changes_when_logits_shift_but_cross_entropy_does_not(self):
        logits = torch.tensor([2.0, 1.0, 0.0], dtype=torch.float64)
        shifted = logits + 10
        target = torch.tensor([0])
        self.assertEqual(torch.nn.functional.cross_entropy(logits, target).item(), torch.nn.functional.cross_entropy(shifted, target).item())
        self.assertAlmostEqual(self.demo.z_loss(logits).item(), 0.000579657, places=9)
        self.assertAlmostEqual(self.demo.z_loss(shifted).item(), 0.015394869, places=9)
        self.assertGreater(self.demo.z_loss(shifted).item(), self.demo.z_loss(logits).item())

    def test_qk_norm_softens_controlled_attention(self):
        queries = torch.tensor([[3.0, 4.0]], dtype=torch.float64)
        keys = torch.tensor([[3.0, 4.0], [0.0, 1.0], [-3.0, -4.0]], dtype=torch.float64)
        raw = torch.nn.functional.softmax(queries @ keys.T / math.sqrt(2), dim=-1)
        normalized = torch.nn.functional.softmax(self.demo.rms_norm(queries) @ self.demo.rms_norm(keys).T / math.sqrt(2), dim=-1)
        self.assertLess(self.demo.entropy(raw).item(), 0.00001)
        self.assertAlmostEqual(self.demo.entropy(normalized).item(), 0.804655, places=6)
        self.assertGreater(normalized[0, 1].item(), raw[0, 1].item())

    def test_clipping_and_accumulation_cli(self):
        output = run_main(self.demo)
        self.assertIn("scalar: gradient_max_error=8.50e-12", output)
        self.assertIn("accumulation: full_loss=3.205014 accumulated_loss=3.205014 max_gradient_error=7.45e-09", output)
        self.assertIn("accumulation: micro_batch=4 accum_steps=2 effective_batch=8 block=16 targets_per_update=128 microtargets=64", output)
        self.assertIn("norm_before=5.000000", output)
        self.assertIn("norm_after=1.000000", output)
        self.assertIn("parameter_update_norm=0.141421", output)


class Part9InferenceAccountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = load_demo("4")

    def test_roofline_batch_shift(self):
        single = self.demo.roofline_account(7264, 1, 4, 1e12, 1e12)
        batched = self.demo.roofline_account(7264, 16, 4, 1e12, 1e12)
        self.assertEqual(single["weight_bytes"], 29056)
        self.assertEqual(single["arithmetic_intensity"], 0.5)
        self.assertEqual(single["bound"], "memory")
        self.assertEqual(batched["arithmetic_intensity"], 8.0)
        self.assertEqual(batched["bound"], "compute")

    def test_int4_weight_bytes_and_ratio(self):
        fp32 = self.demo.roofline_account(7264, 1, 4, 1e12, 1e12)
        int4 = self.demo.roofline_account(7264, 1, 0.5, 1e12, 1e12)
        self.assertEqual(int4["weight_bytes"], 3632)
        self.assertEqual(fp32["weight_bytes"] / int4["weight_bytes"], 8.0)

    def test_kv_cache_formula(self):
        self.assertEqual(self.demo.kv_cache_bytes(2, 16, 2, 1024, 1, 4), 262144)
        self.assertEqual(self.demo.kv_cache_bytes(32, 4096, 32, 4096, 1, 2), 2**31)
        with self.assertRaises(ValueError):
            self.demo.kv_cache_bytes(2, 16, 2, 16, 1, 4, kv_groups=3)

    def test_static_and_continuous_scheduling(self):
        lengths = [2, 8, 3, 4, 5]
        static = self.demo.static_batch_stats(lengths, 3)
        continuous = self.demo.continuous_batch_makespan(lengths, 3)
        self.assertEqual(static["makespan"], 13)
        self.assertEqual(static["active_slot_steps"], 22)
        self.assertEqual(static["idle_slot_steps"], 17)
        self.assertEqual(continuous, 8)
        self.assertLess(continuous, static["makespan"])

    def test_prefix_cache_only_saves_shared_prefill(self):
        self.assertEqual(self.demo.common_prefix_length([1, 2, 3, 4, 5], [1, 2, 3, 4, 9]), 4)
        self.assertEqual(self.demo.common_prefix_length([1, 2], [2, 1]), 0)


class Part9TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.demo = load_demo("5")

    def test_short_training_resume_is_bit_exact(self):
        config = self.demo.TrainConfig(
            steps=4, eval_every=2, train_repeats=2,
            validation_repeats=2, test_repeats=1, max_seconds=30,
        )
        result = self.demo.train_with_resume(config)
        self.assertEqual(result["completed_steps"], 4)
        self.assertEqual(result["uninterrupted_steps"], 4)
        self.assertEqual(result["resume_step"], 2)
        self.assertEqual(result["resume_error"], 0.0)
        self.assertEqual(result["parameter_count"], 7264)
        self.assertEqual(len(result["greedy"]), 64)
        self.assertEqual(len(result["sampled"]), 64)
        for key in ("initial_train_loss", "final_train_loss", "final_validation_loss", "final_test_loss", "best_validation_loss"):
            self.assertTrue(math.isfinite(result[key]), key)
        self.assertGreaterEqual(result["best_step"], 2)

    def test_data_signature_detects_changed_corpus(self):
        tokenizer = self.demo.tiny.build_tokenizer()
        train = self.demo.tiny.encode_documents(tokenizer, self.demo.tiny.TRAIN_DOCUMENTS)
        validation = self.demo.tiny.encode_documents(tokenizer, self.demo.tiny.VALIDATION_DOCUMENTS)
        first = self.demo.data_signature(tokenizer, train, validation)
        second = self.demo.data_signature(tokenizer, train + 1, validation)
        self.assertNotEqual(first, second)

    def test_longest_fragment_and_completion_probe_validation(self):
        self.assertEqual(self.demo.longest_common_fragment("xxabcdyy", "zzabcdqq"), 4)
        with self.assertRaises(ValueError):
            self.demo.completion_probe(None, None, (), prompt_characters=0)


class Part9DocumentTests(unittest.TestCase):
    def test_each_section_keeps_contract_and_scoped_links(self):
        required_anchors = {
            "201-bpe分词器", "201-三层表示", "201-训练合并表", "201-编码与解码", "201-切法对比", "201-动手实验", "recap-20.1",
            "202-预训练数据", "202-流水线", "202-配比", "202-中期训练", "202-fim", "202-判断表", "202-动手实验", "recap-20.2",
            "203-训练稳定性", "203-调度", "203-初始化", "203-归一化", "203-zloss", "203-qknorm", "203-判断表", "203-动手实验", "recap-20.3",
            "204-推理效率", "204-内存墙", "204-两阶段", "204-量化", "204-连续批处理", "204-前缀缓存", "204-判断表", "204-动手实验", "recap-20.4",
            "205-cpu训练小gpt", "205-训练链路", "205-loss口径", "205-数据划分", "205-曲线判断", "205-动手实验", "recap-20.5",
        }
        found = set()
        for number in range(1, 6):
            path = MD / f"9.{number}.md"
            text = path.read_text(encoding="utf-8")
            self.assertTrue(text.startswith(f"## 9.{number} "), path)
            self.assertTrue(text.rstrip().endswith("---"), path)
            self.assertIn("### 本节回顾", text, path)
            self.assertNotIn("读完可以试着回答", text, path)
            self.assertNotIn("合上书答两问", text, path)
            self.assertNotIn("\ufffd", text, path)
            found.update(re.findall(r"\{#([^}]+)\}", text))
            for link in re.findall(r"\]\((source/[^)]+)\)", text):
                self.assertTrue((ROOT / link).exists(), (path, link))
        self.assertTrue(required_anchors <= found, sorted(required_anchors - found))
        for number in range(1, 6):
            self.assertTrue((CODE / f"9.{number}_demo.py").exists())

    def test_new_anchors_use_d9x_prefix(self):
        for number in range(1, 6):
            text = (MD / f"9.{number}.md").read_text(encoding="utf-8")
            for anchor in re.findall(r"\{#(d9[^}]+)\}", text):
                self.assertTrue(anchor.startswith(f"d9{number}-"), anchor)


if __name__ == "__main__":
    unittest.main()
