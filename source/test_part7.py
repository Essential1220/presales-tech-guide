"""Offline regression tests for the rewritten Part 7 teaching examples."""
import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch


SOURCE = Path(__file__).resolve().parent
MD = SOURCE / "md" / "7"
SCRIPTS = SOURCE / "code" / "7"
SCRIPT_NAMES = (
    "7.2_lora_memory.py",
    "7.3_alignment_losses.py",
    "7.4_peft_counts.py",
    "7.5_data_pipeline.py",
    "7.7_training_plan.py",
    "7.8_evaluation.py",
)
FIRST_LINES = {
    1: "## 7.1 什么是微调？为什么微调？哪些场景适用？ {#71-什么是微调为什么微调哪些场景适用}",
    2: "## 7.2 全量微调 vs LoRA：怎么选？ {#72-全量微调-vs-lora怎么选}",
    3: "## 7.3 SFT vs RLHF vs DPO：训练方法怎么选？ {#73-sft-vs-rlhf-vs-dpo训练方法怎么选}",
    4: "## 7.4 PEFT 参数高效微调技术详解 {#74-peft-参数高效微调技术详解}",
    5: "## 7.5 微调的数据是如何收集的？ {#75-微调的数据是如何收集的}",
    6: "## 7.6 微调工具选型 {#76-微调工具选型}",
    7: "## 7.7 微调的原则和步骤 {#77-微调的原则和步骤}",
    8: "## 7.8 如何验证微调效果？ {#78-如何验证微调效果}",
}
ORIGINAL_ANCHORS = set("""
71-什么是微调为什么微调哪些场景适用
什么是微调
为什么需要微调
微调的适用场景先试更便宜的路径
微调真正能发挥价值的四类场景
场景一需要特定的风格或语气
场景二需要处理复杂任务
场景三需要提高输出可靠性
场景四新任务难以通过提示解释
recap-7.1
72-全量微调-vs-lora怎么选
全量微调full-fine-tuning）
lora-微调
qloralora-的量化升级版
决策矩阵该选哪个
recap-7.2
73-sft-vs-rlhf-vs-dpo训练方法怎么选
sftsupervised-fine-tuning监督微调）
rlhfreinforcement-learning-from-human-feedback基于人类反馈的强化学习）
dpodirect-preference-optimization直接偏好优化）
d73-grpo
grpo照实说
grpo本节回顾
训练方法决策矩阵
按训练阶段拆cpt--sft--dpo附-rlhfppo
微调选型决策框架为什么选这个不选那个
1继续预训练阶段-cpt
2有监督微调训练阶段-sft
3直接偏好对齐-dpo
recap-7.3
74-peft-参数高效微调技术详解
peft-的三大分支
1）lora最常用）
2）qlora极致低成本方案）
3）prefix-tuning前缀调优）
4）prompt-tuning--p-tuning提示词调优）
5）adapter-tuning适配器调优）
全维度对比表
微调选型决策框架
recap-7.4
75-微调的数据是如何收集的
微调数据问题引入效果一大半由数据决定
微调数据数据长什么样
微调数据数据从哪来
1）优先挖掘自有存量数据
2）合成数据扩量
3）核心原则
微调数据要多少条
微调数据为什么要混入通用数据
微调数据评测集为什么不能泄漏
微调数据本节回顾
76-微调工具选型
1阿里云百炼
2-llama-factory
3unsloth
4ms-swiftmodelscope-魔搭开源框架
5colossal-ai
d76-pitfall
recap-7.6
77-微调的原则和步骤
d77-when
d77-steps
d77-code
d77-res
recap-77
78-如何验证微调效果
微调评测器反例
recap-7.8
""".strip().splitlines())
FORBIDDEN = (
    "面试真题", "p-exam", "售前最值钱", "客户追问", "一句话总结", "客户会议室",
    "三视角", "客户最关心", "拿下订单", "赢得客户", "降本增效话术", "谦行",
)


def load_script(filename):
    path = SCRIPTS / filename
    spec = importlib.util.spec_from_file_location("part7_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ImportAndCliTests(unittest.TestCase):
    def test_imports_are_quiet_and_do_not_change_rng_or_write_files(self):
        for filename in SCRIPT_NAMES:
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as tmp:
                torch_state = torch.random.get_rng_state().clone()
                numpy_state = np.random.get_state()
                output = io.StringIO()
                original_stdout = sys.stdout
                with contextlib.redirect_stdout(output):
                    redirected_stdout = sys.stdout
                    module = load_script(filename)
                    self.assertIs(sys.stdout, redirected_stdout)
                self.assertEqual(output.getvalue(), "")
                self.assertTrue(torch.equal(torch_state, torch.random.get_rng_state()))
                current_numpy = np.random.get_state()
                self.assertEqual(current_numpy[0], numpy_state[0])
                np.testing.assert_array_equal(current_numpy[1], numpy_state[1])
                self.assertEqual(current_numpy[2:], numpy_state[2:])
                self.assertEqual(list(Path(tmp).iterdir()), [])
                self.assertTrue(any(callable(value) for value in vars(module).values()))

    def test_cli_is_deterministic_and_writes_nothing(self):
        for filename in SCRIPT_NAMES:
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as tmp:
                command = [sys.executable, "-B", str(SCRIPTS / filename)]
                first = subprocess.run(command, cwd=tmp, capture_output=True, text=True,
                                       encoding="utf-8")
                second = subprocess.run(command, cwd=tmp, capture_output=True, text=True,
                                        encoding="utf-8")
                self.assertEqual(first.returncode, 0, first.stderr)
                self.assertEqual(second.returncode, 0, second.stderr)
                self.assertEqual(first.stdout, second.stdout)
                self.assertEqual(first.stderr, second.stderr)
                self.assertTrue(first.stdout.strip())
                self.assertEqual(list(Path(tmp).iterdir()), [])


class LoRAAndMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = load_script("7.2_lora_memory.py")

    def test_rank_eight_parameter_count_and_fraction(self):
        self.assertEqual(self.example.lora_parameter_count(4096, 4096, 8), 65_536)
        self.assertEqual(self.example.lora_fraction(4096, 4096, 8), 0.00390625)
        self.assertEqual(self.example.lora_parameter_count(16, 12, 4), 112)

    def test_seven_b_memory_totals_match_explicit_assumptions(self):
        totals = self.example.memory_totals()
        self.assertEqual(totals["full"], 112_000_000_000)
        self.assertEqual(totals["lora"], 14_112_000_000)
        self.assertEqual(totals["qlora_ideal"], 3_612_000_000)
        self.assertEqual(totals["full"] - totals["lora"], 97_888_000_000)
        self.assertEqual(self.example.training_state_bytes(1), 16)

    def test_zero_initialization_and_two_step_merge(self):
        result = self.example.zero_initialization_and_merge()
        self.assertEqual(result["alpha_over_rank"], 2.0)
        self.assertEqual(result["a_grad_nonzero"], 0)
        self.assertGreater(result["b_grad_nonzero"], 0)
        self.assertTrue(result["a_moved_on_second_step"])
        self.assertLess(result["merge_max_abs_error"], 1e-12)

    def test_invalid_dimensions_and_rank_are_rejected(self):
        for dimensions in ((0, 4, 2), (4, -1, 2), (4, 4, 0)):
            with self.subTest(dimensions=dimensions), self.assertRaises(ValueError):
                self.example.lora_parameter_count(*dimensions)


class AlignmentLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = load_script("7.3_alignment_losses.py")

    def test_masked_sft_loss_uses_only_answer_positions(self):
        result = self.example.masked_sft_example()
        self.assertEqual(result["labels"], [-100, 1, 2])
        self.assertEqual(result["position_losses"][0], 0.0)
        self.assertAlmostEqual(result["position_losses"][1], -math.log(0.7), places=12)
        self.assertAlmostEqual(result["position_losses"][2], -math.log(0.6), places=12)
        self.assertAlmostEqual(result["answer_loss"], 0.433750, places=6)
        self.assertAlmostEqual(result["unmasked_loss"], 0.825646, places=6)

    def test_bradley_terry_numeric_example(self):
        result = self.example.bradley_terry_example()
        self.assertEqual(result["difference"], 1.5)
        self.assertAlmostEqual(result["preference_probability"], 0.817574, places=6)
        self.assertAlmostEqual(result["loss"], 0.201413, places=6)
        self.assertEqual(result["zero_difference_probability"], 0.5)
        self.assertAlmostEqual(result["zero_difference_loss"], math.log(2), places=12)

    def test_ppo_kl_shaped_reward(self):
        result = self.example.ppo_kl_example()
        self.assertAlmostEqual(result["kl_penalty"], 0.04, places=12)
        self.assertAlmostEqual(result["shaped_reward"], 1.16, places=12)

    def test_dpo_chosen_preference_improves(self):
        result = self.example.dpo_example()
        initial, updated = result["initial"], result["updated"]
        self.assertEqual(initial["margin"], 0.0)
        self.assertEqual(initial["chosen_probability"], 0.5)
        self.assertAlmostEqual(initial["loss"], math.log(2), places=12)
        self.assertAlmostEqual(updated["margin"], 0.6, places=12)
        self.assertAlmostEqual(updated["chosen_probability"], 0.645656, places=6)
        self.assertAlmostEqual(updated["loss"], 0.437488, places=6)
        self.assertEqual(updated["chosen_implicit_reward"], 0.4)
        self.assertEqual(updated["rejected_implicit_reward"], -0.2)
        self.assertGreater(updated["chosen_probability"], initial["chosen_probability"])
        self.assertLess(updated["loss"], initial["loss"])

    def test_invalid_probabilities_are_rejected(self):
        for probability in (0.0, 1.0, -0.1, 1.1):
            with self.subTest(probability=probability), self.assertRaises(ValueError):
                self.example.logits_for_targets([1], [probability])


class PEFTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = load_script("7.4_peft_counts.py")

    def test_parameter_counts_under_stated_assumptions(self):
        counts = self.example.peft_counts()
        self.assertEqual(counts, {
            "prompt_tuning": 65_536,
            "prefix_one_layer": 131_072,
            "prefix_all_layers": 4_194_304,
            "adapter_one": 528_448,
            "adapter_all_layers": 16_910_336,
            "lora_one_square_matrix": 65_536,
        })

    def test_two_adapter_merge_matches_separate_paths(self):
        self.assertLess(self.example.merge_two_adapters(), 1e-12)


class DataPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = load_script("7.5_data_pipeline.py")

    def test_jsonl_is_one_complete_utf8_object_per_line(self):
        for sample in (self.example.SFT_SAMPLE, self.example.DPO_SAMPLE):
            line = self.example.jsonl_line(sample)
            self.assertNotIn("\n", line)
            self.assertEqual(json.loads(line), sample)
            self.assertIn("500", line)
            if "messages" in sample:
                self.assertIn("虚构", line)

    def test_chat_template_contains_each_role_once(self):
        rendered = self.example.render_chat(self.example.SFT_SAMPLE["messages"])
        for role in ("system", "user", "assistant"):
            self.assertEqual(rendered.count(f"<{role}>"), 1)
            self.assertEqual(rendered.count(f"</{role}>"), 1)

    def test_deduplication_and_grouped_split(self):
        raw = self.example.records_example()
        unique, duplicates = self.example.deduplicate(raw)
        self.assertEqual((len(raw), duplicates, len(unique)), (12, 2, 10))
        splits = self.example.grouped_split(unique)
        self.assertEqual({name: len(rows) for name, rows in splits.items()},
                         {"train": 5, "validation": 2, "test": 3})
        self.assertEqual({row["group"] for row in splits["train"]}, {"A", "B"})
        self.assertEqual({row["group"] for row in splits["validation"]}, {"C"})
        self.assertEqual({row["group"] for row in splits["test"]}, {"D"})

    def test_grouped_split_rejects_unknown_groups(self):
        with self.assertRaises(ValueError):
            self.example.grouped_split([{"group": "Z", "prompt": "x"}])


class TrainingPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = load_script("7.7_training_plan.py")

    def test_effective_batch_and_optimizer_steps(self):
        self.assertEqual(self.example.optimizer_steps(1000, 4, 8, 2), (64, 16))
        self.assertEqual(self.example.optimizer_steps(65, 4, 8, 2), (64, 2))

    def test_early_stop_restores_best_not_last(self):
        result = self.example.early_stop_example()
        self.assertEqual(result["best_epoch"], 5)
        self.assertEqual(result["stopped_epoch"], 7)
        self.assertEqual(result["best_loss"], 0.58)
        self.assertEqual(result["restored_weight"], 5.0)
        self.assertEqual(result["last_weight"], 7.0)

    def test_invalid_batch_settings_are_rejected(self):
        for values in ((0, 4, 8, 2), (1000, 0, 8, 2), (1000, 4, 0, 2), (1000, 4, 8, 0)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.example.optimizer_steps(*values)


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = load_script("7.8_evaluation.py")

    def test_win_rate_tie_conventions(self):
        result = self.example.pairwise_summary(70, 50, 80)
        self.assertEqual(result["total"], 200)
        self.assertEqual(result["decisive_trials"], 120)
        self.assertAlmostEqual(result["decisive_win_rate"], 70 / 120, places=12)
        self.assertEqual(result["half_tie_score"], 0.55)
        self.assertEqual(result["wins_over_all"], 0.35)
        low, high = result["wilson_95"]
        self.assertAlmostEqual(low, 0.493880, places=6)
        self.assertAlmostEqual(high, 0.667616, places=6)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)

    def test_wilson_interval_rejects_invalid_counts(self):
        for successes, trials in ((0, 0), (-1, 10), (11, 10)):
            with self.subTest(successes=successes, trials=trials), self.assertRaises(ValueError):
                self.example.wilson_interval(successes, trials)

    def test_evaluator_substring_and_condition_counterexamples(self):
        keyword_count, strict_count, total = self.example.evaluator_summary()
        self.assertEqual((keyword_count, strict_count, total), (3, 1, 3))
        self.assertTrue(self.example.keyword_hit("5000", ("500",)))
        self.assertFalse(self.example.strict_field_match(
            {"一线城市每晚限额": 500, "其他城市每晚限额": 350},
            {"一线城市每晚限额": 5000, "其他城市每晚限额": 3500},
        ))

    def test_strict_fields_require_exact_keys_values_and_types(self):
        expected = {"一线城市每晚限额": 500, "其他城市每晚限额": 350}
        self.assertTrue(self.example.strict_field_match(expected, dict(expected)))
        self.assertFalse(self.example.strict_field_match(expected, {"一线城市每晚限额": 500}))
        self.assertFalse(self.example.strict_field_match(
            expected, {"一线城市每晚限额": "500", "其他城市每晚限额": 350}))
        self.assertFalse(self.example.strict_field_match({"天数": 1}, {"天数": True}))


class MarkdownContractTests(unittest.TestCase):
    def test_eight_sections_keep_first_lines_and_end_marker(self):
        paths = sorted(MD.glob("7.*.md"), key=lambda path: int(path.stem.split(".")[1]))
        self.assertEqual([path.stem for path in paths], [f"7.{number}" for number in range(1, 9)])
        for number, path in enumerate(paths, 1):
            text = path.read_text(encoding="utf-8")
            with self.subTest(section=number):
                self.assertEqual(text.splitlines()[0], FIRST_LINES[number])
                self.assertTrue(text.rstrip().endswith("---"))
                self.assertNotIn("\ufffd", text)
                for word in FORBIDDEN:
                    self.assertNotIn(word, text)

    def test_all_original_anchors_survive_and_new_anchors_are_unique(self):
        current = set()
        new = []
        for path in MD.glob("7.*.md"):
            text = path.read_text(encoding="utf-8")
            anchors = re.findall(r"\{#([^}]+)\}", text)
            current.update(anchors)
            new.extend(anchor for anchor in anchors if anchor.startswith("d7x-"))
        self.assertTrue(ORIGINAL_ANCHORS <= current)
        self.assertEqual(len(new), len(set(new)))
        repository_new = []
        for path in (SOURCE / "md").rglob("*.md"):
            repository_new.extend(re.findall(r"\{#(d7x-[^}]+)\}", path.read_text(encoding="utf-8")))
        self.assertEqual(len(repository_new), len(set(repository_new)))

    def test_each_section_has_recap_without_end_questions(self):
        for number in range(1, 9):
            text = (MD / f"7.{number}.md").read_text(encoding="utf-8")
            with self.subTest(section=number):
                self.assertEqual(text.count("### 本节回顾"), 1)
                self.assertNotIn("读完可以试着回答", text)
                self.assertNotIn("合上书答两问", text)

    def test_scripts_and_verified_arxiv_sources_are_linked(self):
        joined = "\n".join((MD / f"7.{number}.md").read_text(encoding="utf-8")
                           for number in range(1, 9))
        for filename in SCRIPT_NAMES:
            self.assertIn(f"source/code/7/{filename}", joined)
            self.assertTrue((SCRIPTS / filename).is_file())
        sources = set(re.findall(r"https://arxiv\.org/abs/([0-9.]+)", joined))
        self.assertEqual(sources, {"2106.09685", "2305.14314", "2305.18290", "2203.02155"})


if __name__ == "__main__":
    unittest.main()
