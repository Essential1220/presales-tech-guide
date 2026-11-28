"""第 12 篇回归测试：机制、教学计算、证据门控、文档契约与离线 CLI。"""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parent
CODE = SOURCE / "code" / "12"
MD = SOURCE / "md" / "12"

ORIGINAL_ANCHORS = {
    "91-什么是多模态-ai",
    "多模态问题引入只认字的模型丢了什么",
    "多模态定义什么叫模态",
    "多模态核心思想所有东西都变成-token",
    "多模态为什么需要三个理由",
    "多模态照实说",
    "多模态本节回顾",
    "93-多模态-ai-的核心技术",
    "1）视觉理解vision）",
    "2）语音处理speech）",
    "3）多模态融合",
    "原理补充vitclip-与扩散模型",
    "多模态问题引入模型只认-token它怎么看见一张图",
    "第一问图怎么变成词vit-把图切成小方块",
    "第二问图和文怎么对上clip-的对角线游戏",
    "接上大模型视觉编码器--一个翻译层",
    "第三问图怎么生出来扩散模型先学弄脏再学擦干净",
    "多模态原理照实说",
    "多模态原理本节回顾",
    "recap-9.2",
    "94-主流多模态模型",
    "1）gpt-4oopenai）",
    "2）通义千问阿里）",
    "3）claude-35anthropic）",
    "recap-9.3",
    "95-多模态-ai-的应用场景",
    "多模态场景问题引入",
    "多模态场景四个典型场景",
    "1）智能客服",
    "2）文档智能处理",
    "3）内容审核",
    "4）医疗影像分析",
    "多模态场景拆开看",
    "多模态场景本节回顾",
    "96-多模态落地实战选型成本与常见坑",
    "recap-9.5",
    "97-数字人视频生成技术",
    "1三个发展阶段",
    "2主流技术路线与代表模型",
    "2d-数字人生成路线",
    "3d-数字人建模渲染路线",
    "3提升数字人视频效果的配套关键技术",
    "4市面上可直接下载使用的主流数字人产品",
    "5落地选型总结",
    "recap-9.6",
}


def load_script(name: str):
    module_name = "part12_" + name.replace(".", "_")
    spec = importlib.util.spec_from_file_location(module_name, CODE / name)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class VisionMechanismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = load_script("vision_mechanisms.py")

    def test_classic_vit_shape_and_quadratic_attention(self):
        base = self.demo.vit_layout()
        self.assertEqual((base["grid_height"], base["grid_width"]), (14, 14))
        self.assertEqual((base["patches"], base["values_per_patch"]), (196, 768))
        self.assertEqual(base["projected_shape"], [197, 768])
        self.assertEqual(base["attention_entries"], 38_809)
        self.assertEqual(base["qkvo_multiply_adds"], 4 * 197 * 768 * 768)
        larger = self.demo.vit_layout(height=448, width=448)
        self.assertEqual((larger["patches"], larger["attention_entries"]), (784, 616_225))
        self.assertAlmostEqual(larger["attention_entries"] / base["attention_entries"], 15.8784044938)
        with self.assertRaises(ValueError):
            self.demo.vit_layout(height=225, width=224)
        without_cls = self.demo.vit_layout(with_class_token=False)
        self.assertEqual(without_cls["sequence_length"], 196)

    def test_clip_probabilities_and_symmetric_loss(self):
        images = [(1, 0), (0, 1)]
        perfect = self.demo.clip_contrastive(images, images)
        expected = math.log1p(math.exp(-2))
        self.assertAlmostEqual(perfect["symmetric_loss"], expected)
        self.assertAlmostEqual(perfect["image_to_text_probabilities"][0][0], 0.8807970779778823)
        for row in perfect["image_to_text_probabilities"]:
            self.assertAlmostEqual(sum(row), 1.0)
        swapped = self.demo.clip_contrastive(images, list(reversed(images)))
        self.assertAlmostEqual(swapped["symmetric_loss"], expected + 2.0)
        self.assertGreater(swapped["symmetric_loss"], perfect["symmetric_loss"])
        with self.assertRaises(ValueError):
            self.demo.clip_contrastive([(1, 0)], [(1, 0)])
        with self.assertRaises(ValueError):
            self.demo.l2_normalize((0, 0))

    def test_ddpm_forward_loss_and_reverse_step(self):
        forward = self.demo.ddpm_forward(2.0, 1.0, 0.75)
        self.assertAlmostEqual(forward["x_t"], math.sqrt(0.75) * 2 + math.sqrt(0.25))
        self.assertEqual((1.0 - 0.5) ** 2, 0.25)
        reverse = self.demo.ddpm_reverse_mean(
            forward["x_t"], 0.5, alpha_t=0.9, alpha_bar_t=0.75, noise=0.0,
        )
        expected = (forward["x_t"] - 0.1 / math.sqrt(0.25) * 0.5) / math.sqrt(0.9)
        self.assertAlmostEqual(reverse["reverse_mean"], expected)
        with self.assertRaises(ValueError):
            self.demo.ddpm_reverse_mean(1.0, 0.0, alpha_t=0.9, alpha_bar_t=0.95)
        self.assertEqual(self.demo.latent_positions(), {
            "image_side": 512,
            "image_positions": 262_144,
            "latent_side": 64,
            "latent_positions": 4_096,
        })


class DeploymentCalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = load_script("deployment_calculations.py")

    def test_wer_and_evidence_gate(self):
        result = self.demo.word_error_rate(
            ["昨晚", "八点", "红灯", "一直", "闪"],
            ["昨晚", "八点", "黄灯", "一直", "闪"],
        )
        self.assertEqual(result, {"errors": 1, "reference_words": 5, "wer": 0.2})
        clear = self.demo.repair_draft("left_red_steady", "昨晚八点开始，红灯一直闪")
        self.assertEqual(clear["status"], "ready_for_user_confirmation")
        self.assertFalse(clear["ticket_created"])
        self.assertIsNone(clear["draft"]["device_id"])
        for photo, transcript in ((None, "红灯"), ("left_red_steady", None),
                                  ("left_red_steady", "照片里是黄灯"), ("unreadable", "红灯")):
            with self.subTest(photo=photo, transcript=transcript):
                blocked = self.demo.repair_draft(photo, transcript)
                self.assertIn(blocked["status"], ("missing_input", "needs_confirmation"))
                self.assertIsNone(blocked["draft"])
                self.assertFalse(blocked["ticket_created"])

    def test_image_token_and_monthly_cost_arithmetic(self):
        tokens = self.demo.image_token_example()
        self.assertEqual((tokens["tiles_x"], tokens["tiles_y"], tokens["tiles"]), (3, 2, 6))
        self.assertEqual((tokens["image_tokens"], tokens["total_tokens"]), (1105, 1405))
        rows = [self.demo.monthly_image_cost(count) for count in (100, 1000, 10000)]
        self.assertEqual([row["monthly_tokens"] for row in rows], [4_215_000, 42_150_000, 421_500_000])
        self.assertEqual([row["monthly_usd"] for row in rows], [10.5375, 105.375, 1053.75])
        accepted = 10_000 * 30 * 0.7
        self.assertAlmostEqual(self.demo.accepted_unit_cost(1053.75, accepted), 0.0050178571428571425)
        with self.assertRaises(ValueError):
            self.demo.image_token_example(width=0)

    def test_sampling_video_formula_and_metric_examples(self):
        sparse = self.demo.sample_event(interval=10)
        dense = self.demo.sample_event(interval=5)
        self.assertFalse(sparse["event_covered"])
        self.assertEqual(dense["hit_times"], [15.0])
        self.assertEqual(self.demo.video_token_formula(6, 100, 50), 650)
        self.assertEqual(self.demo.video_token_formula(12, 100, 50), 1250)
        moderation = self.demo.classification_metrics(180, 40, 20, 760)
        self.assertEqual(moderation["flagged"], 220)
        self.assertAlmostEqual(moderation["recall"], 0.9)
        self.assertAlmostEqual(moderation["precision"], 180 / 220)
        self.assertAlmostEqual(moderation["false_positive_rate"], 0.05)
        document = self.demo.document_metrics()
        self.assertEqual(document["total_fields"], 1000)
        self.assertAlmostEqual(document["field_accuracy"], 0.99)
        self.assertAlmostEqual(document["document_exact_accuracy"], 0.9)
        with self.assertRaises(ValueError):
            self.demo.document_metrics(correct_fields=990, fully_correct_documents=80)
        with self.assertRaises(ValueError):
            self.demo.classification_metrics(-1, 0, 0, 1)

    def test_latency_and_talking_head_unit_cost(self):
        latency = self.demo.latency_profile()
        self.assertEqual(latency["ttft_seconds"], 0.9)
        self.assertEqual(latency["first_audible_seconds"], 1.4)
        self.assertEqual(latency["first_visible_mouth_seconds"], 2.0)
        cost = self.demo.talking_head_unit_cost()
        self.assertEqual(cost["total_cost"], 45.0)
        self.assertEqual(cost["cost_per_finished_minute"], 9.0)
        with self.assertRaises(ValueError):
            self.demo.talking_head_unit_cost(finished_minutes=0)


class DocumentContractTests(unittest.TestCase):
    def test_sections_anchors_utf8_and_end_marker(self):
        paths = sorted(MD.glob("12.*.md"), key=lambda path: int(path.stem.split(".")[1]))
        self.assertEqual([path.name for path in paths], [f"12.{index}.md" for index in range(1, 7)])
        seen: list[str] = []
        for index, path in enumerate(paths, 1):
            text = path.read_text(encoding="utf-8")
            with self.subTest(section=index):
                self.assertTrue(text.startswith(f"## 12.{index} "))
                self.assertTrue(text.rstrip().endswith("---"))
                self.assertNotIn("\ufffd", text)
                for forbidden in ("自测与追问", "读完可以试着回答", "合上书答两问", "谦行"):
                    self.assertNotIn(forbidden, text)
                seen.extend(re.findall(r"\{#([^}]+)\}", text))
        self.assertEqual(len(seen), 45)
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(set(seen), ORIGINAL_ANCHORS)

    def test_code_links_and_verified_numbers_are_present(self):
        texts = {path.name: path.read_text(encoding="utf-8") for path in MD.glob("12.*.md")}
        linked: set[str] = set()
        for name, text in texts.items():
            for href in re.findall(r"\]\((source/[^)\s]+\.py)\)", text):
                with self.subTest(section=name, href=href):
                    self.assertTrue((REPO / href).is_file(), href)
                    linked.add(Path(href).name)
        self.assertEqual(linked, {"vision_mechanisms.py", "deployment_calculations.py"})
        required = {
            "12.2.md": ("196", "768", "38809", "616225", "0.126928", "2.126928", "2.232051"),
            "12.4.md": ("99%", "90%", "5%", "15.0", "15.9"),
            "12.5.md": ("1536×1024", "1405", "10.54", "105.38", "1053.75", "0.00502"),
            "12.6.md": ("0.9 秒", "1.4 秒", "2.0 秒", "9 元/分钟"),
        }
        for name, snippets in required.items():
            for snippet in snippets:
                with self.subTest(section=name, snippet=snippet):
                    self.assertIn(snippet, texts[name])

    def test_each_section_has_traceable_sources(self):
        for path in MD.glob("12.*.md"):
            text = path.read_text(encoding="utf-8")
            with self.subTest(section=path.name):
                self.assertIn("https://", text)


class CliTests(unittest.TestCase):
    def test_both_scripts_emit_valid_json_without_network(self):
        for name in ("vision_mechanisms.py", "deployment_calculations.py"):
            with self.subTest(script=name):
                result = subprocess.run(
                    [sys.executable, "-B", str(CODE / name)],
                    cwd=REPO,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=15,
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                payload = json.loads(result.stdout)
                self.assertIsInstance(payload, dict)
                self.assertTrue(payload)


if __name__ == "__main__":
    unittest.main()
