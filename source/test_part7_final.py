"""Part 7 final offline regressions and strict, in-memory Markdown contract checks.

Run with python -B; does not modify the shared checker or test_part7.py.
The baseline imports reuse existing immutable first-line and original-anchor contracts.
"""
import math
from pathlib import Path
import re
import statistics
import unittest

import torch
from torch.nn import functional as F

from test_part7 import FIRST_LINES, FORBIDDEN, ORIGINAL_ANCHORS, load_script


SOURCE = Path(__file__).resolve().parent
MD = SOURCE / "md" / "7"
EXPECTED_FILES = {f"7.{number}.md" for number in range(1, 9)}
ID_RE = re.compile(r"\{#([^}\s]+)\}|\bid\s*=\s*['\"]([^'\"]+)['\"]")
PREEXISTING_ADDITIONAL_ANCHORS = {
    "d7x-71-acceptance",
    *(f"d7x-72-{suffix}" for suffix in ("zero-start", "parameter-count", "rank-alpha", "memory", "merge")),
    *(f"d7x-73-{suffix}" for suffix in ("sft-mask", "sft-number", "bradley-terry", "ppo-kl", "dpo-number")),
    "d7x-74-counts",
    *(f"d7x-75-{suffix}" for suffix in ("chat-template", "cleaning", "split-number", "contamination")),
    *(f"d7x-76-{suffix}" for suffix in ("gates", "pilot", "record")),
    *(f"d7x-77-{suffix}" for suffix in ("define", "data", "base", "config", "smoke", "train", "export", "batch-number", "record")),
    *(f"d7x-78-{suffix}" for suffix in ("metrics", "paired", "task-metrics", "win-rate", "error-analysis", "regression", "statistics", "release")),
}
BASELINE_ANCHORS = ORIGINAL_ANCHORS | PREEXISTING_ADDITIONAL_ANCHORS
WORKLOG_PHRASES = (
    "本地未找到", "本地课程资料目录", "三个外部工作目录", "三个工作资料目录",
    "backups/md/", "原稿称参考《售前技术宝典》", "本机工作记录", "本轮修订记录",
)
QUESTION_PHRASES = ("自测", "读完可以试着回答", "合上书答两问", "学完本章自检", "课后问答")
LOCAL_SOURCE_RE = re.compile(r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]|file://|/Users/|本机|本地课程|工作目录|工作记录)")


def check_chapter(documents):
    """Return errors for filename->UTF-8 bytes; no temp baseline or filesystem writes.

    Unlike deriving a range from max(existing section), require all 7.1--7.8,
    count EVERY ID occurrence, reject BOM anywhere, and scan source notes even
    beyond the first 12 lines. Shared check_part.py remains a separate gate.
    """
    errors, seen = [], {}
    actual_files = set(documents)
    if actual_files != EXPECTED_FILES:
        errors.append(f"section set mismatch: missing={sorted(EXPECTED_FILES - actual_files)}, "
                      f"extra={sorted(actual_files - EXPECTED_FILES)}")
    for filename in sorted(actual_files & EXPECTED_FILES):
        raw = documents[filename]
        if b"\xef\xbb\xbf" in raw:
            errors.append(f"{filename}: BOM")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            errors.append(f"{filename}: invalid UTF-8")
            continue
        if "\ufffd" in text:
            errors.append(f"{filename}: replacement character")
        number = int(filename.split(".")[1])
        lines = text.splitlines()
        if not lines or lines[0] != FIRST_LINES[number]:
            errors.append(f"{filename}: first line changed")
        if not text.rstrip().endswith("---"):
            errors.append(f"{filename}: missing terminal separator")
        if text.count("### 本节回顾") != 1:
            errors.append(f"{filename}: recap count")
        for phrase in (*FORBIDDEN, *QUESTION_PHRASES, *WORKLOG_PHRASES):
            if phrase in text:
                errors.append(f"{filename}: forbidden text {phrase}")
        in_sources = False
        for line in lines:
            if re.match(r"^#{1,6}\s", line):
                in_sources = bool(re.search(r"来源|资料|参考", line))
            if ((in_sources or re.search(r"来源|资料|参考", line))
                    and LOCAL_SOURCE_RE.search(line)):
                errors.append(f"{filename}: local/worklog source")
        for left, right in ID_RE.findall(text):
            identifier = left or right
            if identifier in seen:
                errors.append(f"duplicate ID {identifier}: {seen[identifier]} and {filename}")
            seen[identifier] = filename
    missing_anchors = BASELINE_ANCHORS - set(seen)
    if missing_anchors:
        errors.append(f"missing baseline anchors: {sorted(missing_anchors)}")
    image = '<img src="images/peft_three_branches.png" referrerpolicy="no-referrer" alt="PEFT 三大分支">'
    if "7.4.md" in documents and image.encode("utf-8") not in documents["7.4.md"]:
        errors.append("7.4.md: original image changed")
    return errors


class ChapterContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.documents = {path.name: path.read_bytes() for path in MD.glob("7.*.md")}

    def changed(self, filename, old, new):
        documents = dict(self.documents)
        documents[filename] = documents[filename].replace(old.encode("utf-8"), new.encode("utf-8"), 1)
        return documents

    def test_actual_chapter_and_104_preexisting_anchors(self):
        self.assertEqual(len(BASELINE_ANCHORS), 104)
        self.assertEqual(check_chapter(self.documents), [])

    def test_missing_first_middle_and_last_section(self):
        for name in ("7.1.md", "7.4.md", "7.8.md"):
            with self.subTest(name=name):
                documents = dict(self.documents)
                del documents[name]
                self.assertTrue(any("section set mismatch" in error for error in check_chapter(documents)))

    def test_extra_section(self):
        documents = dict(self.documents)
        documents["7.9.md"] = b"---"
        self.assertTrue(any("section set mismatch" in error for error in check_chapter(documents)))

    def test_duplicate_ids_in_same_file_cross_file_and_html(self):
        for filename, suffix in (
            ("7.1.md", "\n### duplicate {#什么是微调}\n\n---\n"),
            ("7.8.md", "\n### duplicate {#什么是微调}\n\n---\n"),
            ("7.8.md", '\n<span id = "什么是微调"></span>\n\n---\n'),
        ):
            with self.subTest(filename=filename, suffix=suffix):
                documents = dict(self.documents)
                documents[filename] += suffix.encode("utf-8")
                self.assertTrue(any("duplicate ID" in error for error in check_chapter(documents)))

    def test_bom_at_start_and_interior(self):
        for position in (0, 200):
            documents = dict(self.documents)
            raw = documents["7.1.md"]
            documents["7.1.md"] = raw[:position] + b"\xef\xbb\xbf" + raw[position:]
            self.assertTrue(any("BOM" in error for error in check_chapter(documents)))

    def test_invalid_encoding_and_replacement_character(self):
        for data, expected in ((b"\xff", "UTF-8"), ("\ufffd".encode("utf-8"), "replacement character")):
            documents = dict(self.documents)
            documents["7.8.md"] += data
            self.assertTrue(any(expected in error for error in check_chapter(documents)))

    def test_terminal_separator_and_old_anchor(self):
        documents = dict(self.documents)
        documents["7.8.md"] = documents["7.8.md"].rstrip()[:-3]
        self.assertTrue(any("terminal separator" in error for error in check_chapter(documents)))
        documents = self.changed("7.1.md", "{#什么是微调}", "{#renamed-anchor}")
        self.assertTrue(any("missing baseline anchors" in error for error in check_chapter(documents)))

    def test_first_line_image_and_recap(self):
        for filename, old, new, expected in (
            ("7.1.md", "## 7.1 ", "## 7.0 ", "first line"),
            ("7.4.md", "images/peft_three_branches.png", "images/replaced.png", "original image"),
            ("7.8.md", "### 本节回顾", "### 结语", "recap count"),
        ):
            with self.subTest(expected=expected):
                errors = check_chapter(self.changed(filename, old, new))
                self.assertTrue(any(expected in error for error in errors))

    def test_no_self_questions_or_editor_worklog_anywhere(self):
        for suffix in ("### 自测问答", "> 来源：本地课程资料目录", "> 本轮修订记录：完成"):
            documents = dict(self.documents)
            documents["7.8.md"] += ("\n" * 20 + suffix + "\n\n---\n").encode("utf-8")
            self.assertTrue(any("forbidden text" in error for error in check_chapter(documents)))

    def test_official_https_is_not_a_windows_drive_path(self):
        for source in ("参考 https://arxiv.org/html/2305.18290", "资料 https://huggingface.co/docs/trl/en/sft_trainer"):
            self.assertIsNone(LOCAL_SOURCE_RE.search(source))
        self.assertIsNotNone(LOCAL_SOURCE_RE.search("来源 C:/Users/course.pdf"))
        self.assertIsNotNone(LOCAL_SOURCE_RE.search("来源 D:\\course\\notes.pdf"))

    def test_local_source_notes_beyond_line_twelve(self):
        for suffix in (
            "> 来源：C:/Users/Administrator/course.pdf",
            "### 参考资料\n\n- D:\\课程\\notes.pdf",
            "> 资料来自本机工作目录",
        ):
            documents = dict(self.documents)
            documents["7.8.md"] += ("\n" * 20 + suffix + "\n\n---\n").encode("utf-8")
            self.assertTrue(any("local/worklog source" in error for error in check_chapter(documents)))


class FinalNumericTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lora = load_script("7.2_lora_memory.py")
        cls.alignment = load_script("7.3_alignment_losses.py")
        cls.peft = load_script("7.4_peft_counts.py")
        cls.data = load_script("7.5_data_pipeline.py")
        cls.training = load_script("7.7_training_plan.py")
        cls.evaluation = load_script("7.8_evaluation.py")

    def test_memory_ratios_keep_frozen_base_in_denominator(self):
        result = self.lora.memory_comparison()
        self.assertAlmostEqual(result["full_over_lora"], 7.936507936507937)
        self.assertAlmostEqual(result["full_over_qlora"], 31.007751937984496)
        result = self.lora.memory_comparison(8_000_000_000)
        self.assertEqual(result["totals"]["full"], 120_000_000_000)
        self.assertAlmostEqual(result["full_over_lora"], 5.426917510853835)
        self.assertAlmostEqual(result["full_over_qlora"], 10.334137099552187)
        for value in (-1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                self.lora.memory_comparison(value)

    def test_quantization_constants_use_bits_to_bytes_conversion(self):
        result = self.lora.quantization_scale_bytes(7_000_000_000)
        self.assertEqual(result["single"], 437_500_000)
        self.assertEqual(result["double"], 111_083_984.375)
        self.assertEqual(self.lora.memory_totals()["qlora_ideal"] + result["double"], 3_723_083_984.375)
        with self.assertRaises(ValueError):
            self.lora.quantization_scale_bytes(7, 0)

    def test_lora_zero_gradient_formula_and_both_zero_failure(self):
        x = torch.tensor([2.0, -1.0], dtype=torch.float64)
        a = torch.tensor([[0.3, 0.4]], dtype=torch.float64, requires_grad=True)
        b = torch.zeros(2, 1, dtype=torch.float64, requires_grad=True)
        g = torch.tensor([1.0, -2.0], dtype=torch.float64)
        (g @ (2 * b @ a @ x)).backward()
        torch.testing.assert_close(b.grad, 2 * g[:, None] * (a.detach() @ x)[None, :])
        self.assertEqual(torch.count_nonzero(a.grad).item(), 0)
        for parameter in (a, b):
            parameter.grad = None
        with torch.no_grad():
            a.zero_()
        (g @ (2 * b @ a @ x)).backward()
        self.assertEqual(torch.count_nonzero(a.grad).item(), 0)
        self.assertEqual(torch.count_nonzero(b.grad).item(), 0)

    def test_adamw_can_change_a_despite_zero_task_gradient(self):
        a = torch.tensor([1.0], requires_grad=True)
        a.grad = torch.zeros_like(a)
        optimizer = torch.optim.AdamW([a], lr=0.1, weight_decay=0.1)
        optimizer.step()
        self.assertAlmostEqual(a.item(), 0.99, places=7)

    def test_variable_length_token_and_sample_reductions(self):
        result = self.alignment.reduction_example()
        self.assertAlmostEqual(result["token_mean"], 1.6 / 3, places=12)
        self.assertAlmostEqual(result["sample_mean"], 0.65, places=12)

    def test_sft_shift_masks_gradients_and_matches_independent_ce(self):
        logits = torch.arange(30, dtype=torch.float64).reshape(1, 5, 6).div(13).requires_grad_()
        labels = torch.tensor([[-100, -100, 2, 3, -100]])
        loss = self.alignment.causal_sft_loss(logits, labels)
        expected = F.cross_entropy(logits[0, 1:3], torch.tensor([2, 3]))
        torch.testing.assert_close(loss, expected)
        loss.backward()
        for position in (0, 3, 4):
            self.assertEqual(torch.count_nonzero(logits.grad[0, position]).item(), 0)
        self.assertGreater(torch.count_nonzero(logits.grad[0, 1:3]).item(), 0)

    def test_microbatch_weighting_recovers_full_token_gradient(self):
        logits = torch.arange(36, dtype=torch.float64).reshape(2, 3, 6).div(17).requires_grad_()
        labels = torch.tensor([[-100, 0, 1], [-100, 2, -100]])
        full = self.alignment.causal_sft_loss(logits, labels)
        first = self.alignment.causal_sft_loss(logits[:1], labels[:1])
        second = self.alignment.causal_sft_loss(logits[1:], labels[1:])
        weighted = (2 * first + second) / 3
        torch.testing.assert_close(full, weighted)
        full_gradient, = torch.autograd.grad(full, logits, retain_graph=True)
        weighted_gradient, = torch.autograd.grad(weighted, logits)
        torch.testing.assert_close(full_gradient, weighted_gradient)

    def test_sft_rejects_all_masked_truncated_and_wrong_shapes(self):
        logits = torch.zeros(2, 3, 6, dtype=torch.float64)
        for labels, reduction in (
            (torch.full((2, 3), -100), "token"),
            (torch.tensor([[-100, 1, -100], [-100, -100, -100]]), "sample"),
            (torch.zeros((2, 2), dtype=torch.long), "token"),
            (torch.zeros((2, 3), dtype=torch.long), "unknown"),
        ):
            with self.assertRaises(ValueError):
                self.alignment.causal_sft_loss(logits, labels, reduction)
        with self.assertRaises(ValueError):
            self.alignment.causal_sft_loss(logits[:, :1], torch.zeros((2, 1), dtype=torch.long))

    def test_dpo_sequence_log_probs_are_sums_and_mask_prompt_padding(self):
        logits = torch.zeros(2, 4, 3, dtype=torch.float64, requires_grad=True)
        labels = torch.tensor([[-100, -100, 1, 2], [-100, -100, 1, -100]])
        sums = self.alignment.answer_sequence_log_probs(logits, labels)
        torch.testing.assert_close(sums, torch.tensor([-2 * math.log(3), -math.log(3)], dtype=torch.float64))
        sums.sum().backward()
        self.assertEqual(torch.count_nonzero(logits.grad[:, 0]).item(), 0)
        self.assertEqual(torch.count_nonzero(logits.grad[:, -1]).item(), 0)
        with self.assertRaises(ValueError):
            self.alignment.answer_sequence_log_probs(logits, torch.full_like(labels, -100))

    def test_dpo_local_gradient_direction_and_stable_extreme_margin(self):
        ratios = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        beta = 0.5
        F.softplus(-beta * (ratios[0] - ratios[1])).backward()
        torch.testing.assert_close(ratios.grad, torch.tensor([-0.25, 0.25], dtype=torch.float64))
        for chosen, rejected in ((1000.0, -1000.0), (-1000.0, 1000.0)):
            self.assertTrue(math.isfinite(self.alignment.dpo_loss(beta, chosen, rejected)["loss"]))
        for beta in (0, -0.1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                self.alignment.dpo_loss(beta, 0, 0)

    def test_kl_sampling_direction_and_nonnegative_estimator(self):
        result = self.alignment.kl_direction_example()
        self.assertAlmostEqual(result["forward"], 0.1927447570217575, places=12)
        self.assertAlmostEqual(result["reverse"], 0.2231435513142097, places=12)
        self.assertAlmostEqual(result["wrong_sampling"], -result["reverse"], places=12)
        self.assertAlmostEqual(result["nonnegative_estimator"], result["forward"], places=12)

    def test_ppo_clips_positive_and_negative_advantages_correctly(self):
        self.assertAlmostEqual(self.alignment.ppo_clip_term(1.3, 2), 2.4)
        self.assertAlmostEqual(self.alignment.ppo_clip_term(1.3, -2), -2.6)
        self.assertAlmostEqual(self.alignment.ppo_clip_term(0.7, -2), -1.6)
        with self.assertRaises(ValueError):
            self.alignment.ppo_clip_term(math.nan, 2)

    def test_grpo_variance_conventions_and_equal_reward_group(self):
        torch.testing.assert_close(self.alignment.group_advantages([1, 1, 0, 0]),
                                   torch.tensor([1, 1, -1, -1], dtype=torch.float64))
        torch.testing.assert_close(self.alignment.group_advantages([1, 1, 0, 0], sample_std=True),
                                   torch.tensor([1, 1, -1, -1], dtype=torch.float64) * math.sqrt(3 / 4))
        for rewards in ([0, 0], [1, 1, 1, 1]):
            self.assertEqual(torch.count_nonzero(self.alignment.group_advantages(rewards)).item(), 0)
        for rewards in ([], [1], [1, math.nan], [1, math.inf]):
            with self.assertRaises(ValueError):
                self.alignment.group_advantages(rewards)

    def test_exact_injection_counts_and_gqa_changes_denominator(self):
        result = self.peft.injection_example()
        for name, count, modules in (("qv", 4_194_304, 64), ("attention", 8_388_608, 128),
                                     ("all_block_linear", 19_988_480, 224)):
            self.assertEqual(result[name]["parameters"], count)
            self.assertEqual(len(result[name]["modules"]), modules)
        self.assertEqual(19_988_480 / 4_194_304, 4.765625)
        gqa = self.peft.projection_manifest(kv_dim=1024)
        self.assertEqual(self.peft.target_parameter_count(gqa, ("q_proj", "v_proj"))["parameters"], 3_407_872)

    def test_fused_qkv_and_accidental_substring_matching_are_rejected(self):
        for manifest, targets in (({"layer.qkv_proj": (4096, 12288)}, ("q_proj", "v_proj")),
                                  ({"layer.q_proj_extra": (4, 4)}, ("q_proj",)),
                                  ({"layer.q_proj": (4, 4)}, ("q_proj", "q_proj"))):
            with self.assertRaises(ValueError):
                self.peft.target_parameter_count(manifest, targets)

    def test_dedup_conflicting_labels_and_cross_source_duplicates_fail_closed(self):
        first = {"group": "A", "prompt": "Q", "context": "v1", "answer": "yes"}
        for second in ({**first, "answer": "no"}, {**first, "group": "B"}, {**first, "label": 2}):
            with self.assertRaises(ValueError):
                self.data.deduplicate([first, second])
        different_context = {**first, "context": "v2", "answer": "no"}
        self.assertEqual(self.data.deduplicate([first, different_context])[1], 0)
        versioned = {**first, "context_version": "v1"}
        next_version = {**versioned, "context_version": "v2", "answer": "no"}
        unique, duplicates = self.data.deduplicate([versioned, next_version])
        self.assertEqual((len(unique), duplicates), (2, 0))
        self.assertEqual(self.data.deduplicate([first, {**first, "prompt": " q "}])[1], 1)

    def test_synthetic_audit_denominators_and_invalid_counts(self):
        result = self.data.synthetic_audit_counts()
        self.assertEqual(result, {"reviewed": 80, "retained": 68,
                                  "human_error_rate": 0.15, "retention_rate": 0.68})
        for args in ((0, 0, 0), (10, 11, 0), (10, 2, 9), (10, 10, 0), (True, 0, 0)):
            with self.assertRaises(ValueError):
                self.data.synthetic_audit_counts(*args)

    def test_checkpoint_restores_optimizer_scheduler_and_data_cursor(self):
        result = self.training.checkpoint_resume_example()
        self.assertEqual(result["continuous"], result["resumed"])
        self.assertEqual(result["resume_abs_error"], 0)
        self.assertGreater(result["weights_only_abs_error"], 1e-5)

    def test_scalar_checkpoint_numbers_match_independent_adamw_recurrence(self):
        def reference(targets, initial=0.0):
            weight, first_moment, second_moment, rate = initial, 0.0, 0.0, 0.1
            for step, target in enumerate(targets, 1):
                gradient = 2 * (weight - target)
                first_moment = 0.9 * first_moment + 0.1 * gradient
                second_moment = 0.999 * second_moment + 0.001 * gradient ** 2
                weight *= 1 - rate * 0.01
                weight -= rate * (first_moment / (1 - 0.9 ** step)) / (
                    math.sqrt(second_moment / (1 - 0.999 ** step)) + 1e-8)
                rate *= 0.8
            return weight

        targets = (1.0, -0.5, 2.0, -1.0)
        result = self.training.checkpoint_resume_example()
        self.assertAlmostEqual(result["continuous"], reference(targets), places=14)
        self.assertAlmostEqual(result["weights_only"], reference(targets[2:], reference(targets[:2])), places=14)

    def test_early_stop_patience_min_delta_mode_and_ties(self):
        select = self.training.select_checkpoint
        result = select([0.9, 0.7, 0.6, 0.62, 0.58, 0.61, 0.63])
        self.assertEqual((result["best_event"], result["stopped_event"]), (5, 7))
        result = select([0.60, 0.595, 0.594, 0.5], min_delta=0.01)
        self.assertEqual((result["best_event"], result["stopped_event"]), (1, 3))
        self.assertEqual(select([1, 1, 1])["best_event"], 1)
        self.assertEqual(select([0.2, 0.3, 0.29], mode="max", patience=1)["best_event"], 2)
        self.assertEqual(select([0.2])["stopped_event"], 1)
        for metrics in ([], [0.5, math.nan], [0.5, math.inf]):
            with self.assertRaises(ValueError):
                select(metrics)
        for kwargs in ({"patience": 0}, {"min_delta": -1}, {"mode": "other"}):
            with self.assertRaises(ValueError):
                select([1], **kwargs)

    def test_half_tie_uncertainty_matches_independent_statistics_library(self):
        result = self.evaluation.half_tie_summary(70, 50, 80)
        scores = [1] * 70 + [0] * 50 + [0.5] * 80
        variance = statistics.variance(scores)
        self.assertAlmostEqual(result["sample_variance"], variance, places=14)
        self.assertAlmostEqual(result["standard_error"], math.sqrt(variance / 200), places=14)
        low, high = result["normal_95"]
        self.assertAlmostEqual(low, 0.49663978595925345, places=12)
        self.assertAlmostEqual(high, 0.6033602140407466, places=12)
        wrong = self.evaluation.wilson_interval(110, 200)
        self.assertNotAlmostEqual(low, wrong[0], places=3)

    def test_all_ties_zero_observations_single_observation_and_integer_counts(self):
        result = self.evaluation.half_tie_summary(0, 0, 10)
        self.assertEqual(result["half_tie_score"], 0.5)
        with self.assertRaises(ValueError):
            self.evaluation.pairwise_summary(0, 0, 10)
        self.assertIsNone(self.evaluation.half_tie_summary(1, 0, 0)["normal_95"])
        for args in ((0, 0, 0), (-1, 2, 1), (1.5, 2, 1), (True, 2, 1)):
            with self.assertRaises(ValueError):
                self.evaluation.half_tie_summary(*args)
        for args in ((1.5, 10), (True, 10), (1, 0)):
            with self.assertRaises(ValueError):
                self.evaluation.wilson_interval(*args)


if __name__ == "__main__":
    unittest.main(verbosity=2)
