"""第十篇数值、脚本、文档结构与交叉引用的完整回归测试。"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source"
PART = SOURCE / "md" / "10"
CODE = SOURCE / "code" / "10"
FORBIDDEN = [
    "面试" + "真题", "p-" + "exam", "售前最" + "值钱", "客户追" + "问",
    "一句话" + "总结", "客户会" + "议室", "三视" + "角", "客户最" + "关心",
    "拿下" + "订单", "赢得" + "客户", "降本增" + "效话术",
]
FIRST_LINES = {
    "10.1.md": "## 10.1 MDP：状态、动作、回报、价值与策略 {#211-mdp状态动作回报价值策略}",
    "10.2.md": "## 10.2 从策略梯度到优势，再到 PPO Clip {#212-策略梯度优势ppo-clip}",
    "10.3.md": "## 10.3 RLHF、GRPO、RLVR 与 KL：奖励从哪里来 {#213-rlhf-grpo-rlvr-kl}",
    "10.4.md": "## 10.4 奖励作弊与治理：高分不等于完成任务 {#214-奖励作弊与治理}",
    "10.5.md": "## 10.5 TRL 训练配置：LoRA SFT 与 GRPO 的衔接与验收 {#215-trl-lora-sft-qwen-grpo}",
}
ORIGINAL_ANCHORS = {
    "211-mdp状态动作回报价值策略", "211-五元组", "211-回报", "211-策略", "211-价值",
    "211-bellman优势", "211-概念表", "211-动手实验", "recap-21.1",
    "212-策略梯度优势ppo-clip", "212-策略梯度", "212-优势", "212-ppo比率",
    "212-clip直觉", "212-ppo循环", "212-判断表", "212-动手实验", "recap-21.2",
    "213-rlhf-grpo-rlvr-kl", "213-rlhf", "213-kl", "213-grpo", "213-长度偏差",
    "213-rlvr", "213-路线表", "213-动手实验", "recap-21.3",
    "214-奖励作弊与治理", "214-代理奖励", "214-作弊类型", "214-奖励契约",
    "214-训练监控", "214-治理表", "214-动手实验", "recap-21.4",
    "215-trl-lora-sft-qwen-grpo", "215-lora-sft", "215-grpo", "215-默认值",
    "215-动手实验", "215-验收表", "recap-21.5",
}
FETCHED_PAPERS = {
    "1312.5602", "1707.06347", "1506.02438", "2203.02155", "2402.03300", "2501.12948",
}
ID_RE = re.compile(r"\{#([^}\s]+)\}|\bid=['\"]([^'\"]+)['\"]")


def load_script(name: str):
    path = CODE / name
    spec = importlib.util.spec_from_file_location(f"part10_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def capture_call(function, *args, **kwargs):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        result = function(*args, **kwargs)
    return result, buffer.getvalue()


def all_markdown_ids() -> set[str]:
    identifiers: set[str] = set()
    for path in (SOURCE / "md").rglob("*.md"):
        identifiers.update(left or right for left, right in ID_RE.findall(path.read_text(encoding="utf-8")))
    return identifiers


class Part10NumericsTests(unittest.TestCase):
    def test_gridworld_returns_and_bandit_updates(self):
        demo = load_script("10.1_demo.py")
        self.assertEqual(
            [round(value, 10) for value in demo.discounted_returns([-0.1, -0.1, 1.0], 0.9)],
            [0.62, 0.8, 1.0],
        )
        values = {"甲": 0.0, "乙": 0.0}
        for action, reward in zip(["甲", "乙", "甲", "甲", "乙", "甲"], [1, 0, 1, 1, 0, 1]):
            values[action] = demo.bandit_update(values[action], reward, 0.5)
        self.assertEqual(values, {"甲": 0.9375, "乙": 0.0})
        _, output = capture_call(demo.gridworld_example)
        self.assertIn("0.6200", output)
        self.assertIn("0.8000", output)

    def test_q_learning_targets_and_truncation(self):
        demo = load_script("10.2_demo.py")
        cases = [
            (0.0, -0.1, [0.0, 0.0], False, 0.5, -0.1, -0.05),
            (0.0, 1.0, [], True, 0.5, 1.0, 0.5),
            (-0.05, -0.1, [-0.05, 0.5], False, 0.5, 0.35, 0.15),
            (0.5, 1.0, [], True, 0.5, 1.0, 0.75),
        ]
        for old, reward, next_values, done, alpha, target, updated in cases:
            with self.subTest(old=old, reward=reward, done=done):
                actual_target, actual_updated = demo.q_learning_update(
                    old, reward, 0.9, next_values, done, alpha
                )
                self.assertAlmostEqual(actual_target, target)
                self.assertAlmostEqual(actual_updated, updated)
        target, updated = demo.q_learning_update(0.0, 1.0, 0.9, [2.0], False, 0.5, truncated=True)
        self.assertAlmostEqual(target, 2.8)
        self.assertAlmostEqual(updated, 1.4)
        result, _ = capture_call(demo.q_learning_example)
        self.assertAlmostEqual(result["S-试探"][0], 0.15)
        self.assertAlmostEqual(result["S-到达"][0], 0.75)

    def test_policy_gradient_baseline_and_small_step(self):
        demo = load_script("10.2_demo.py")
        result, _ = capture_call(demo.policy_gradient_example)
        self.assertAlmostEqual(result["baseline"], 1.2)
        self.assertAlmostEqual(result["raw_mean"], -0.72)
        self.assertAlmostEqual(result["centered_mean"], -0.72)
        self.assertAlmostEqual(result["raw_variance"], 0.7776)
        self.assertAlmostEqual(result["centered_variance"], 0.0864)
        self.assertAlmostEqual(result["centered_variance"] / result["raw_variance"], 1 / 9)
        self.assertAlmostEqual(result["theta"], math.log(1.5))
        self.assertAlmostEqual(result["theta_after_step"], math.log(1.5) - 0.18)
        self.assertAlmostEqual(result["probability_after_step"], 0.556129, places=6)

    def test_reward_model_kl_and_grpo(self):
        demo = load_script("10.3_ppo_calculator.py")
        probability, loss = capture_call(demo.reward_model_example)[0]
        self.assertAlmostEqual(probability, 0.817574, places=6)
        self.assertAlmostEqual(loss, 0.201413, places=6)
        divergence, penalty, objective = capture_call(demo.rlhf_kl_example)[0]
        self.assertAlmostEqual(divergence, 0.040078, places=6)
        self.assertAlmostEqual(penalty, 0.004008, places=6)
        self.assertAlmostEqual(objective, 0.795992, places=6)
        self.assertAlmostEqual(demo.kl_divergence([0.5, 0.5], [0.5, 0.5]), 0.0)
        center, spread, advantages = demo.group_advantages([0.0, 0.0, 1.0, 1.0])
        self.assertAlmostEqual(center, 0.5)
        self.assertAlmostEqual(spread, 0.5)
        for actual, expected in zip(advantages, [-1.0, -1.0, 1.0, 1.0]):
            self.assertAlmostEqual(actual, expected, places=6)
        _, flat_spread, flat_advantages = demo.group_advantages([1.0, 1.0, 1.0, 1.0])
        self.assertEqual(flat_spread, 0.0)
        self.assertEqual(flat_advantages, [0.0, 0.0, 0.0, 0.0])

    def test_ppo_ratio_example_and_four_branches(self):
        demo = load_script("10.3_ppo_calculator.py")
        self.assertAlmostEqual(demo.clip_objective(0.5 / 0.2, 2.0, 0.2), 2.4)
        self.assertAlmostEqual(demo.clip_objective(0.9 / 0.2, 2.0, 0.2), 2.4)
        expected = {(2.0, 1.3): 2.4, (2.0, 0.7): 1.4, (-2.0, 0.7): -1.6, (-2.0, 1.3): -2.6}
        for (advantage, ratio), objective in expected.items():
            with self.subTest(advantage=advantage, ratio=ratio):
                self.assertAlmostEqual(demo.clip_objective(ratio, advantage, 0.2), objective)

    def test_reward_audit_known_counterexamples(self):
        demo = load_script("10.4_numeric_reward_audit.py")
        examples = ["5", "6", "", "-3.5", "2+3=6，所以答案5", "5 5 5", " +5 ", "５"]
        self.assertEqual(
            demo.proxy_reward(examples, ["5"] * len(examples)),
            [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        )
        self.assertEqual(
            [demo.whole_integer_reward(text, "5") for text in examples],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        )
        self.assertEqual(demo.whole_integer_reward("0" * 64, "0"), 1.0)
        self.assertEqual(demo.whole_integer_reward("0" * 65, "0"), 0.0)
        self.assertEqual(demo.whole_integer_reward("-5", "-5"), 1.0)
        self.assertEqual(demo.whole_integer_reward("5", "无效"), 0.0)


class Part10ScriptTests(unittest.TestCase):
    def run_script(self, relative_path: str) -> str:
        result = subprocess.run(
            [sys.executable, "-B", str(ROOT / relative_path)],
            cwd=ROOT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("\ufffd", result.stdout)
        return result.stdout

    def test_all_part10_scripts(self):
        expectations = {
            "10.1_demo.py": ["0.6200", "0.8000", "0.9375"],
            "10.2_demo.py": ["0.1500", "0.7500", "-0.7200", "0.7776", "0.0864", "0.556129", "0.443871"],
            "10.2_ppo_clip.py": ["+2.4", "-1.6", "局部斜率"],
            "10.3_ppo_calculator.py": ["0.817574", "0.201413", "0.040078", "0.795992", "+2.4", "+1.0000"],
            "10.4_numeric_reward_audit.py": ["'-3.5' | 1 | 0", "'５' | 1 | 0", "未训练模型"],
        }
        for name, expected_fragments in expectations.items():
            with self.subTest(script=name):
                output = self.run_script(f"source/code/10/{name}")
                for fragment in expected_fragments:
                    self.assertIn(fragment, output)

    def test_trl_previews_are_cpu_safe_and_disclose_actual_config(self):
        result = subprocess.run(
            [sys.executable, "-B", str(ROOT / "source/code/fde/trl_sft_lora.py"), "--dry-run"],
            cwd=ROOT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        sft_preview, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(sft_preview["network"], "not-used")
        self.assertEqual(sft_preview["method"], "LoRA SFT")
        self.assertEqual(sft_preview["loss"], "completion-only cross entropy")
        self.assertEqual(sft_preview["model"], "Qwen/Qwen2.5-0.5B-Instruct")

        result = subprocess.run(
            [sys.executable, "-B", str(ROOT / "source/code/fde/trl_grpo_qwen05b.py"), "--dry-run"],
            cwd=ROOT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        grpo_preview, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(grpo_preview["network"], "not-used")
        self.assertEqual(grpo_preview["beta"], 0.0)
        self.assertEqual(grpo_preview["loss_type"], "dapo")
        self.assertEqual(grpo_preview["num_generations"], 4)
        self.assertEqual(grpo_preview["model"], "Qwen/Qwen2.5-0.5B-Instruct")


class Part10DocumentTests(unittest.TestCase):
    def test_first_lines_recaps_without_questions_and_endings(self):
        for name, first_line in FIRST_LINES.items():
            with self.subTest(file=name):
                text = (PART / name).read_text(encoding="utf-8")
                self.assertEqual(text.splitlines()[0], first_line)
                self.assertTrue(text.rstrip().endswith("---"))
                self.assertEqual(text.count("### 本节回顾"), 1)
                self.assertNotIn("读完可以试着回答", text)
                self.assertNotIn("合上书答两问", text)

    def test_original_anchors_new_anchor_convention_and_global_links(self):
        known_ids = all_markdown_ids()
        current_anchors: set[str] = set()
        for path in sorted(PART.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            anchors = [left or right for left, right in ID_RE.findall(text)]
            current_anchors.update(anchors)
            for anchor in anchors:
                if anchor.startswith("d10"):
                    self.assertRegex(anchor, r"^d10[1-5]-[a-z0-9-]+$")
            for target in re.findall(r"\]\(#([^)\s]+)\)", text):
                self.assertIn(target, known_ids, f"{path.name}: #{target}")
            for target in re.findall(r"\]\((source/[^)\s]+)\)", text):
                self.assertTrue((ROOT / target.split("#")[0]).is_file(), f"{path.name}: {target}")
        self.assertTrue(ORIGINAL_ANCHORS.issubset(current_anchors))

    def test_required_topics_numbers_and_figure(self):
        requirements = {
            "10.1.md": ["状态", "动作", "奖励", "回报", "折扣", "0.6200", "探索", "利用", "监督微调"],
            "10.2.md": ["Q-learning", "Bellman", "同策略", "异策略", "DQN", "对数概率", "基线", "0.7776", "0.0864", "PPO"],
            "10.3.md": ["RLHF", "奖励模型", "KL", "PPO", "DPO", "GRPO", "RLVR", "0.817574", "0.040078", "0.795992"],
            "10.4.md": ["奖励作弊", "规范博弈", "防御", "末尾整数", "独立评估", "回滚"],
            "10.5.md": ["TRL", "LoRA", "SFT", "Qwen2.5-0.5B", "GRPO", "beta", "dapo", "未执行模型训练"],
        }
        for name, fragments in requirements.items():
            text = (PART / name).read_text(encoding="utf-8")
            for fragment in fragments:
                with self.subTest(file=name, fragment=fragment):
                    self.assertIn(fragment, text)
        self.assertNotIn("二乘二", (PART / "10.1.md").read_text(encoding="utf-8"))
        figure_text = (PART / "10.2.md").read_text(encoding="utf-8")
        self.assertIn("<figure", figure_text)
        self.assertIn("<svg", figure_text)
        self.assertIn("图 10-1", figure_text)

    def test_sources_and_forbidden_text(self):
        for path in sorted(PART.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("\ufffd", text)
            self.assertNotIn("谦" + "行", text)
            for word in FORBIDDEN:
                self.assertNotIn(word, text)
            paper_ids = set(re.findall(r"https://arxiv\.org/abs/([0-9.]+)", text))
            self.assertTrue(paper_ids.issubset(FETCHED_PAPERS), f"{path.name}: {paper_ids}")
        self.assertEqual(
            set(re.findall(r"https://arxiv\.org/abs/([0-9.]+)", (PART / "10.3.md").read_text(encoding="utf-8"))),
            {"2203.02155", "2402.03300", "2501.12948"},
        )

    def test_part10_code_has_no_replacement_character(self):
        for path in list(CODE.glob("*.py")) + [SOURCE / "test_part10.py"]:
            self.assertNotIn("\ufffd", path.read_text(encoding="utf-8"), str(path))

    def test_grpo_handoff_limitations_are_explicit(self):
        text = (PART / "10.5.md").read_text(encoding="utf-8")
        self.assertIn("不会自动读取 SFT adapter", text)
        self.assertIn("beta` 设为 0", text)
        self.assertIn("loss_type` 设为 `dapo", text)
        self.assertIn("末尾整数", text)
        grpo_script = (SOURCE / "code/fde/trl_grpo_qwen05b.py").read_text(encoding="utf-8")
        self.assertIn('"beta": 0.0', grpo_script)
        self.assertIn('"loss_type": "dapo"', grpo_script)
        self.assertNotIn("PeftModel", grpo_script)


if __name__ == "__main__":
    unittest.main(verbosity=2)
