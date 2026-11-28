"""第十篇最终修订回归：纯标准库算例、离线预览与边界，不加载训练模型。"""
from __future__ import annotations

import ast
import importlib.util
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent
CODE = SOURCE / "code" / "10"


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), CODE / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReturnsAndBootstrapTests(unittest.TestCase):
    def test_original_returns_and_bootstrapped_prefix_agree(self):
        demo = load("10.1_demo.py")
        full = demo.discounted_returns([-0.1, -0.1, 1], 0.9)
        self.assertAlmostEqual(full[0], 0.62)
        prefix = demo.discounted_returns([-0.1], 0.9, bootstrap_value=0.8)
        self.assertAlmostEqual(prefix[0], full[0])
        self.assertAlmostEqual(demo.discounted_returns([-0.1], 0.9)[0], -0.1)
        self.assertEqual(demo.discounted_returns([], 0.9), [])

    def test_terminal_dominates_even_if_time_limit_also_fires(self):
        demo = load("10.2_demo.py")
        for terminated, truncated, expected in (
            (False, False, 2.8), (False, True, 2.8),
            (True, False, 1.0), (True, True, 1.0),
        ):
            with self.subTest(terminated=terminated, truncated=truncated):
                target, updated = demo.q_learning_update(
                    0, 1, 0.9, [2], terminated, 0.5, truncated=truncated
                )
                self.assertAlmostEqual(target, expected)
                self.assertAlmostEqual(updated, expected / 2)
        with self.assertRaises(ValueError):
            demo.q_learning_update(0, 1, 0.9, [], False, 0.5, truncated=True)

    def test_gae_three_step_arithmetic(self):
        demo = load("10.2_demo.py")
        actual = demo.gae_advantages(
            [-0.1, -0.1, 1], [0.5, 0.7, 0.9], [0.7, 0.9, 0],
            [False, False, True], [False] * 3, gamma=0.9, lam=0.8,
        )
        for value, expected in zip(actual, [0.08904, 0.082, 0.1]):
            self.assertAlmostEqual(value, expected)

    def test_gae_bootstraps_truncation_but_does_not_cross_reset(self):
        demo = load("10.2_demo.py")
        values = demo.gae_advantages(
            [-0.1, 10], [0.5, 0], [0.7, 0], [False, True], [True, False],
            gamma=0.9, lam=0.8,
        )
        self.assertAlmostEqual(values[0], 0.03)
        self.assertAlmostEqual(values[1], 10)
        terminal = demo.gae_advantages([1], [0.9], [999], [True], [True])
        self.assertAlmostEqual(terminal[0], 0.1)
        with self.assertRaises(ValueError):
            demo.gae_advantages([1], [], [0], [True], [False])


class PolicyAndGroupTests(unittest.TestCase):
    def test_discounted_policy_gradient_matches_exact_enumeration(self):
        demo = load("10.2_demo.py")
        # 两次独立动作共享 theta；第一步奖励 0，第二步甲=0、乙=3。
        # J(theta)=gamma*3*(1-sigmoid(theta))，精确导数为 -0.648。
        probabilities = [0.6, 0.4]
        scores = [0.4, -0.6]
        expectation = 0.0
        for first in range(2):
            for second in range(2):
                reward = [0, 3][second]
                estimate = demo.reinforce_gradient(
                    [scores[first], scores[second]], [0.9 * reward, reward], 0.9
                )
                expectation += probabilities[first] * probabilities[second] * estimate
        self.assertAlmostEqual(expectation, -0.648)
        self.assertAlmostEqual(demo.reinforce_gradient([0.4, -0.6], [0.8, 1], 0.9), -0.22)
        with self.assertRaises(ValueError):
            demo.reinforce_gradient([0.4], [1, 2], 0.9)

    def test_clip_four_branches_and_local_slopes(self):
        for name in ("10.2_ppo_clip.py", "10.3_ppo_calculator.py"):
            demo = load(name)
            for advantage, ratio, objective, slope in (
                (2, 1.3, 2.4, 0), (2, 0.7, 1.4, 2),
                (-2, 0.7, -1.6, 0), (-2, 1.3, -2.6, -2),
            ):
                with self.subTest(script=name, advantage=advantage, ratio=ratio):
                    self.assertAlmostEqual(demo.clip_objective(ratio, advantage), objective)
                    h = 1e-6
                    numerical = (demo.clip_objective(ratio + h, advantage)
                                 - demo.clip_objective(ratio - h, advantage)) / (2 * h)
                    self.assertAlmostEqual(numerical, slope, places=6)
            self.assertEqual(demo.clip_objective(1.0, 0), 0)

    def test_group_population_and_sample_statistics_are_explicit(self):
        demo = load("10.3_ppo_calculator.py")
        center, spread, population = demo.group_advantages([0, 0, 1, 1])
        self.assertEqual(center, 0.5)
        self.assertEqual(spread, 0.5)
        self.assertAlmostEqual(population[-1], 1, places=6)
        _, sample_spread, sample = demo.group_advantages([0, 0, 1, 1], ddof=1)
        self.assertAlmostEqual(sample_spread, math.sqrt(1 / 3))
        self.assertAlmostEqual(sample[-1], math.sqrt(3) / 2, places=6)
        for flat in ([1] * 4, [0] * 4):
            self.assertEqual(demo.group_advantages(flat)[2], [0] * 4)
        with self.assertRaises(ValueError):
            demo.group_advantages([1], ddof=1)
        with self.assertRaises(ValueError):
            demo.group_advantages([0, float("nan")])

    def test_group_mean_includes_self_and_is_not_independent_baseline(self):
        # 不做标准化：组均值包含当前样本，期望 score*(r-mean) 缩为 (G-1)/G。
        probability = [0.6, 0.4]
        score, reward = [0.4, -0.6], [0, 3]
        expected = 0.0
        for a in range(2):
            for b in range(2):
                center = (reward[a] + reward[b]) / 2
                estimate = (score[a] * (reward[a] - center)
                            + score[b] * (reward[b] - center)) / 2
                expected += probability[a] * probability[b] * estimate
        self.assertAlmostEqual(expected, -0.36)  # 原始策略梯度 -0.72 的一半。

    def test_signed_log_ratio_and_nonnegative_estimator_expectations(self):
        demo = load("10.3_ppo_calculator.py")
        p, q = [0.6, 0.3, 0.1], [0.5, 0.3, 0.2]
        signed, nonnegative = zip(*(demo.kl_estimators(a, b) for a, b in zip(p, q)))
        divergence = demo.kl_divergence(p, q)
        self.assertLess(signed[-1], 0)
        self.assertTrue(all(value >= -1e-15 for value in nonnegative))
        self.assertAlmostEqual(sum(a * k for a, k in zip(p, signed)), divergence)
        self.assertAlmostEqual(sum(a * k for a, k in zip(p, nonnegative)), divergence)
        self.assertAlmostEqual(sum(a * k for a, k in zip(q, signed)), -demo.kl_divergence(q, p))
        self.assertEqual(demo.kl_estimators(0.5, 0.5), (0.0, 0.0))
        with self.assertRaises(ValueError):
            demo.kl_estimators(0, 0.5)


class RewardAuditTests(unittest.TestCase):
    def test_training_reward_rejects_mismatched_batch_lengths(self):
        import runpy
        reward = runpy.run_path(str(SOURCE / "code/fde/trl_grpo_qwen05b.py"))["numeric_reward"]
        for completions, answers in ((["5", "3"], ["5"]), (["5"], ["5", "3"])):
            with self.subTest(completions=completions, answers=answers), self.assertRaises(ValueError):
                reward(completions, answers)
        self.assertEqual(reward(["5", "6"], ["5", "5"]), [1.0, 0.0])

    def test_proxy_can_rise_while_task_contract_falls(self):
        demo = load("10.4_numeric_reward_audit.py")
        before = demo.audit_scores(["5", "6", "", " +5 "], ["5"] * 4)
        after = demo.audit_scores(["-3.5", "2+3=6，所以答案5", "5 5 5", "５"], ["5"] * 4)
        self.assertEqual((before["proxy_mean"], before["contract_mean"]), (0.5, 0.5))
        self.assertEqual((after["proxy_mean"], after["contract_mean"]), (1.0, 0.0))
        self.assertEqual(after["false_accepts"], 4)
        with self.assertRaises(ValueError):
            demo.audit_scores([], [])
        with self.assertRaises(ValueError):
            demo.audit_scores(["5"], [])

    def test_contract_acceptance_and_resource_boundary(self):
        demo = load("10.4_numeric_reward_audit.py")
        for text in ("5", " +5 ", "0005", "\n5\t"):
            self.assertEqual(demo.whole_integer_reward(text, "5"), 1)
        for text in ("5\n6", "−5", "٥", "５", "5.0", "5\u200b", "0" * 65):
            self.assertEqual(demo.whole_integer_reward(text, "5"), 0)
        self.assertEqual(demo.whole_integer_reward("0" * 64, "0"), 1)


class OfflineAndDocumentTests(unittest.TestCase):
    def test_sft_mask_and_lora_arithmetic_without_tokenizer(self):
        # 假设性 token IDs，不冒充 Qwen 分词或 TRL collator 实测。
        labels = [-100] * 6 + [101, 102, 103] + [-100] * 2
        self.assertEqual(sum(label != -100 for label in labels), 3)
        self.assertAlmostEqual(-sum(math.log(p) for p in [0.5, 0.25, 0.8]) / 3, 0.7675283643313485)
        self.assertEqual(8 * (1024 + 1024), 16384)
        self.assertAlmostEqual(16384 / 1024**2, 0.015625)
        self.assertEqual(4 // 4, 1)  # 单卡 batch 4 是四份 completion，而不是四道题。

    def test_all_examples_are_small_offline_programs(self):
        for path in sorted(CODE.glob("*.py")):
            with self.subTest(script=path.name):
                result = subprocess.run(
                    [sys.executable, "-B", str(path)], cwd=ROOT,
                    env={**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"},
                    capture_output=True, text=True, encoding="utf-8", timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotIn("\ufffd", result.stdout)

    def test_existing_preview_does_not_import_training_dependencies(self):
        # 在子进程用 import blocker 证明 dry-run 路径不触及训练依赖。
        runner = '''import importlib.abc, runpy, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'trl', 'transformers', 'datasets', 'peft'}:
            raise RuntimeError('preview imported training dependency: ' + fullname)
sys.meta_path.insert(0, Block())
sys.argv = [sys.argv[1], '--dry-run']
runpy.run_path(sys.argv[0], run_name='__main__')
'''
        for name in ("trl_sft_lora.py", "trl_grpo_qwen05b.py"):
            result = subprocess.run(
                [sys.executable, "-B", "-c", runner, str(SOURCE / "code" / "fde" / name)],
                cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"},
                capture_output=True, text=True, encoding="utf-8", timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('"network": "not-used"', result.stdout)

    def test_documents_keep_legacy_anchors_figure_and_utf8_endings(self):
        old = set('''211-mdp状态动作回报价值策略 211-五元组 211-回报 d101-grid 211-策略
211-价值 211-bellman优势 211-概念表 d101-bandit d101-vs-sft 211-动手实验 recap-21.1
212-策略梯度优势ppo-clip d102-qlearning d102-on-off d102-dqn 212-策略梯度 d102-pg-number
212-优势 212-ppo比率 212-clip直觉 212-ppo循环 212-判断表 212-动手实验 recap-21.2
213-rlhf-grpo-rlvr-kl 213-rlhf 213-kl d103-ppo-number 213-grpo 213-长度偏差 213-rlvr
213-路线表 d103-posttraining 213-动手实验 recap-21.3 214-奖励作弊与治理 214-代理奖励
214-作弊类型 d104-defense 214-奖励契约 214-训练监控 d104-evaluation 214-治理表
214-动手实验 recap-21.4 215-trl-lora-sft-qwen-grpo 215-lora-sft 215-grpo 215-默认值
215-动手实验 d105-choice 215-验收表 recap-21.5'''.split())
        anchors = set()
        for number in range(1, 6):
            path = SOURCE / "md" / "10" / f"10.{number}.md"
            text = path.read_text(encoding="utf-8")
            self.assertFalse(text.startswith("\ufeff"))
            self.assertNotIn("\ufffd", text)
            self.assertTrue(text.rstrip().endswith("---"))
            anchors.update(re.findall(r"\{#([^}]+)\}", text))
        self.assertTrue(old <= anchors, old - anchors)
        self.assertIn("<svg", (SOURCE / "md" / "10" / "10.2.md").read_text(encoding="utf-8"))

    def test_revised_scripts_parse_without_writing_bytecode(self):
        for path in CODE.glob("*.py"):
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
