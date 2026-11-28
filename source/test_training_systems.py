"""Offline numerical and resume contracts; no GPU, downloads or real services."""
import importlib.util
from itertools import chain
import json
import math
from pathlib import Path
import unittest

SOURCE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("training_systems_lab", SOURCE / "code/fde/training_systems_lab.py")
lab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lab)


class DataResumeTests(unittest.TestCase):
    def setUp(self):
        self.docs = [[10, 11, 12], [20, 21], [30]]

    def reader(self, **kwargs):
        return lab.PackedReader(self.docs, eos=99, block_size=4,
                                tokenizer_revision="tokenizer-v1", **kwargs)

    def test_packing_shift_and_no_extra_shift(self):
        reader = self.reader()
        first = reader.next_batch()
        self.assertEqual(first["input_ids"], [10, 11, 12, 99])
        self.assertEqual(first["labels"], [11, 12, 99, 20])
        self.assertEqual(first["loss_mask"], [True] * 4)
        self.assertEqual(reader.next_batch()["labels"], [21, 99, 30, 99])
        with self.assertRaises(StopIteration):
            reader.next_batch()

    def test_resume_equals_uninterrupted_next_window(self):
        reader = self.reader()
        reader.next_batch()
        saved = json.loads(json.dumps(reader.state_dict()))
        expected = reader.next_batch()
        restored = self.reader()
        restored.load_state_dict(saved)
        self.assertEqual(restored.next_batch(), expected)
        self.assertEqual(restored.state_dict(), reader.state_dict())

    def test_doc_isolation_masks_boundary_target_and_attention(self):
        reader = self.reader(isolate_documents=True)
        first, second = reader.next_batch(), reader.next_batch()
        self.assertEqual(first["loss_mask"], [True, True, True, False])
        self.assertEqual(second["loss_mask"], [True, True, False, True])
        self.assertEqual(second["position_ids"], [0, 1, 2, 0])
        self.assertFalse(second["attention_mask"][3][0])
        self.assertTrue(second["attention_mask"][3][3])
        self.assertTrue(second["attention_mask"][2][0])
        self.assertFalse(second["attention_mask"][0][1])

    def test_two_ranks_are_disjoint_and_cover_global_blocks(self):
        ranks = [self.reader(rank=rank, world_size=2) for rank in (0, 1)]
        batches = [reader.next_batch() for reader in ranks]
        self.assertEqual([b["global_block"] for b in batches], [0, 1])
        self.assertEqual(list(chain.from_iterable(b["labels"] for b in batches)),
                         [11, 12, 99, 20, 21, 99, 30, 99])
        for reader in ranks:
            with self.assertRaises(StopIteration):
                reader.next_batch()

    def test_resume_rejects_changed_corpus_tokenizer_world_size_or_packing(self):
        reader = self.reader()
        saved = reader.state_dict()
        variants = [lab.PackedReader(self.docs + [[40]], 99, 4, "tokenizer-v1"),
                    lab.PackedReader(self.docs, 99, 4, "tokenizer-v2"),
                    self.reader(world_size=2), self.reader(isolate_documents=True)]
        for variant in variants:
            with self.assertRaises(ValueError):
                variant.load_state_dict(saved)
        for cursor in (-1, True, 99):
            with self.assertRaises(ValueError):
                reader.load_state_dict({**saved, "cursor": cursor})


class DistributedArithmeticTests(unittest.TestCase):
    def test_unequal_token_ddp_matches_autograd_not_mean_of_means(self):
        import torch
        w = torch.tensor(1., dtype=torch.float64, requires_grad=True)
        x = torch.tensor([1., 2., 3.], dtype=torch.float64)
        ((w * x) ** 2).mean().backward()
        self.assertAlmostEqual(lab.global_mean_gradient([10., 18.], [2, 1]), w.grad.item())
        self.assertAlmostEqual(lab.ddp_scaled_gradients([10., 18.], [2, 1])[0], 20 / 3)
        self.assertAlmostEqual(sum(lab.ddp_scaled_gradients([10., 18.], [2, 1])) / 2, w.grad.item())
        self.assertNotAlmostEqual((10 / 2 + 18) / 2, w.grad.item())

    def test_zero_memory_is_explicit_in_bytes_and_not_total_peak(self):
        result = lab.zero_state_bytes(7_000_000_000, 4)
        self.assertEqual(result, {"replicated": 112_000_000_000, "zero1": 49_000_000_000,
                                  "zero2": 38_500_000_000, "zero3": 28_000_000_000})
        self.assertEqual(lab.zero_state_bytes(7, 1), dict.fromkeys(result, 112))

    def test_ring_volume_counts_sent_bytes_per_rank(self):
        self.assertEqual(lab.ring_allreduce_send_bytes(14_000_000_000, 4), 21_000_000_000)
        self.assertEqual(lab.ring_allreduce_send_bytes(14, 1), 0)
        self.assertAlmostEqual(lab.pipeline_utilization(8, 4), 8 / 11)

    def test_speculative_one_step_recovers_target_distribution(self):
        result = lab.speculative_one_step([.6, .4], [.8, .2])
        self.assertAlmostEqual(result["acceptance_probability"], .8)
        self.assertEqual(result["residual"], [0., 1.])
        for actual, expected in zip(result["final"], [.6, .4]):
            self.assertAlmostEqual(actual, expected)
        self.assertIsNone(lab.speculative_one_step([.5, .5], [.5, .5])["residual"])
        self.assertEqual(lab.speculative_one_step([0., 1.], [1., 0.])["final"], [0., 1.])
        for p, q in (([.5], [.5]), ([math.nan, 1], [.5, .5]), ([1], [.5, .5])):
            with self.assertRaises(ValueError):
                lab.speculative_one_step(p, q)

    def test_invalid_distributed_counts(self):
        for sums, counts in (([1], [0]), ([1, 2], [1]), ([math.nan], [1]), ([1], [True])):
            with self.assertRaises(ValueError):
                lab.global_mean_gradient(sums, counts)
        with self.assertRaises(ValueError):
            lab.zero_state_bytes(10, 0)


class ProfilingAndTransferTests(unittest.TestCase):
    def test_overlap_uses_critical_path_not_sum_of_durations(self):
        intervals = [(0, 20), (10, 60), (50, 100), (110, 120)]
        self.assertEqual(lab.covered_time(intervals), 110)
        self.assertEqual(sum(end - start for start, end in intervals), 130)
        self.assertEqual(lab.covered_time([]), 0)
        with self.assertRaises(ValueError):
            lab.covered_time([(20, 10)])

    def test_valid_tokens_per_step_uses_all_padding_masks(self):
        self.assertEqual(lab.valid_token_throughput(2048, 160), 12800)
        self.assertAlmostEqual(160 / 145, 1.103448275862069)
        with self.assertRaises(ValueError):
            lab.valid_token_throughput(100, 0)

    def test_loss_scaling_must_be_undone_before_clipping(self):
        raw, scale = .001, 1024
        correct = (raw * scale) / scale
        incorrectly_clipped = min(raw * scale, 1) / scale
        self.assertEqual(correct, raw)
        self.assertAlmostEqual(incorrectly_clipped, .0009765625)
        self.assertNotEqual(correct, incorrectly_clipped)

    def test_activation_checkpoint_matches_pure_forward_and_gradients(self):
        import torch
        from torch.utils.checkpoint import checkpoint
        x = torch.tensor([.2, -.5, 1.], dtype=torch.float64, requires_grad=True)
        plain = (x.sin().square()).sum()
        expected, = torch.autograd.grad(plain, x)
        replayed = checkpoint(lambda value: value.sin().square(), x, use_reentrant=False).sum()
        actual, = torch.autograd.grad(replayed, x)
        torch.testing.assert_close(replayed, plain)
        torch.testing.assert_close(actual, expected)

    def test_handoff_requires_same_base_tokenizer_template_and_parent_weights(self):
        source = {"base_revision": "base-commit", "tokenizer_revision": "tok-commit",
                  "template_digest": "template-sha", "artifact_digest": "sft-sha"}
        target = {"base_revision": "base-commit", "tokenizer_revision": "tok-commit",
                  "template_digest": "template-sha", "parent_artifact_digest": "sft-sha"}
        self.assertEqual(lab.verify_stage_transfer(source, target), "compatible_manifest")
        for key in target:
            with self.subTest(key=key), self.assertRaises(ValueError):
                lab.verify_stage_transfer(source, {**target, key: "other"})

    def test_reload_logits_tolerance_and_shape_or_nan_failures(self):
        self.assertEqual(lab.verify_logits([[1., 2.]], [[1., 2. + 1e-7]], atol=1e-6), "within_tolerance")
        for actual in ([[1.]], [[1., math.nan]], [[1., 3.]]):
            with self.assertRaises(ValueError):
                lab.verify_logits([[1., 2.]], actual, atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
