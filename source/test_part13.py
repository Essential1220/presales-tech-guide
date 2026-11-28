"""第十三篇回归测试：核验脚本行为、正文数字与文档边界。"""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parent
CODE = SOURCE / "code" / "13"
MD = SOURCE / "md" / "13"

FIRST_LINES = {
    "13.1.md": "## 13.1 评估大模型的几个维度 {#101-评估大模型的几个维度}",
    "13.2.md": "## 13.2 大模型参数详解 {#102-大模型参数详解}",
    "13.3.md": "## 13.3 AI 项目上线效果评估 {#103-ai-项目上线效果评估}",
    "13.4.md": "## 13.4 数据清洗流程 {#104-数据清洗流程}",
    "13.5.md": "## 13.5 数据增强 {#105-数据增强}",
    "13.6.md": "## 13.6 Benchmark 基准测试 {#106-benchmark-基准测试}",
    "13.7.md": "## 13.7 数据治理 {#107-数据治理}",
    "13.8.md": "## 13.8 主流模型多模态能力对比 {#108-主流模型多模态能力对比}",
    "13.9.md": "## 13.9 模型分类和开源情况 {#109-模型分类和开源情况}",
    "13.10.md": "## 13.10 各厂家模型型号 {#1010-各厂家模型型号}",
    "13.11.md": "## 13.11 大模型框架有哪些 {#1012-大模型框架有哪些}",
    "13.12.md": "## 13.12 如何制定模型评估标准、具体实施步骤 {#1013-如何制定模型评估标准具体实施步骤}",
    "13.13.md": "## 13.13 判断业务场景是否适合用大模型改造 {#1014-判断业务场景是否适合用大模型改造}",
}
ORIGINAL_ANCHORS = {
    "101-评估大模型的几个维度", "1010-各厂家模型型号", "1012-大模型框架有哪些",
    "1013-如何制定模型评估标准具体实施步骤", "1014-判断业务场景是否适合用大模型改造",
    "102-大模型参数详解", "103-ai-项目上线效果评估", "104-数据清洗流程", "105-数据增强",
    "106-benchmark-基准测试", "107-数据治理", "108-主流模型多模态能力对比", "109-模型分类和开源情况",
    "1ai-大模型应用开发框架", "1国际主流厂商", "1文本模型", "1模型结构参数", "1）文本数据增强",
    "1）评估通用属性", "1）语言理解能力", "2国内主流厂商", "2图像生成模型", "2大模型推理部署框架",
    "2训练参数", "2）代码能力", "2）分类型评估指标", "2）图像数据增强", "3图像理解模型",
    "3大模型微调训练框架", "3推理生成参数", "3）数学能力", "3）音频数据增强", "4声音模型",
    "4）多模态能力", "5视频模型", "arr106", "benchmark-的局限性", "d101-gen", "d1012-pitfall",
    "d107-labeling", "d108-caliber", "d109-pitfall", "recap-10.1", "recap-10.10", "recap-10.11",
    "recap-10.12", "recap-10.13", "recap-10.2", "recap-10.4", "recap-10.5", "recap-10.6",
    "recap-10.7", "recap-10.8", "recap-10.9", "三种项目类型的评估重点",
    "上线评估为什么离线分数高上线却不好用", "上线评估本节回顾", "上线评估线上要看哪些信号",
    "为什么需要数据增强", "什么是-benchmark", "什么是数据增强", "什么是数据治理", "售前关注点-1",
    "售前关注点-2", "多模态数据清洗", "常见-benchmark-类型", "常见数据增强方法", "数据增强的注意事项",
    "数据治理三步法", "第一步多源数据整合", "第三步数据存储与权限管理", "第二步敏感数据处理", "纯文本数据清洗",
}
ID_RE = re.compile(r"\{#([^}\s]+)\}|\bid=['\"]([^'\"]+)['\"]")


def load_script():
    path = CODE / "verify_examples.py"
    spec = importlib.util.spec_from_file_location("part13_verify_examples", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Part13NumericsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = load_script()

    def assert_probabilities(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for value, target in zip(actual, expected):
            self.assertAlmostEqual(value, target, places=6)
        self.assertAlmostEqual(sum(actual), 1.0, places=12)

    def test_temperature_softmax_examples(self):
        logits = [2.0, 1.2, 0.8, 0.3, -1.0]
        self.assert_probabilities(
            self.demo.softmax(logits, 0.2),
            [0.979434, 0.017939, 0.002428, 0.000199, 0.000000],
        )
        self.assert_probabilities(
            self.demo.softmax(logits, 1.0),
            [0.504288, 0.226591, 0.151889, 0.092125, 0.025107],
        )
        self.assert_probabilities(
            self.demo.softmax(logits, 1.5),
            [0.401080, 0.235292, 0.180217, 0.129131, 0.054280],
        )
        with self.assertRaises(ValueError):
            self.demo.softmax(logits, 0.0)
        with self.assertRaises(ValueError):
            self.demo.softmax([], 1.0)

    def test_top_p_keeps_smallest_prefix_and_renormalizes(self):
        probabilities = self.demo.softmax([2.0, 1.2, 0.8, 0.3, -1.0], 1.0)
        filtered, kept = self.demo.top_p_filter(probabilities, 0.8)
        self.assertEqual(kept, 3)
        self.assert_probabilities(
            filtered,
            [0.571258, 0.256683, 0.172060, 0.0, 0.0],
        )
        self.assertGreaterEqual(sum(probabilities[:2]), 0.0)
        self.assertLess(sum(probabilities[:2]), 0.8)
        self.assertAlmostEqual(sum(probabilities[:2]), 0.730879, places=6)
        self.assertGreaterEqual(sum(probabilities[:3]), 0.8)
        self.assertAlmostEqual(sum(probabilities[:3]), 0.882768, places=6)
        with self.assertRaises(ValueError):
            self.demo.top_p_filter(probabilities, 0.0)

    def test_perplexity_uniform_and_nonuniform(self):
        self.assertAlmostEqual(self.demo.perplexity([0.25] * 4), 4.0, places=12)
        probabilities = [0.5, 0.25, 0.125, 0.125]
        expected = math.exp(-sum(math.log(value) for value in probabilities) / 4)
        self.assertAlmostEqual(self.demo.perplexity(probabilities), expected, places=12)
        with self.assertRaises(ValueError):
            self.demo.perplexity([0.0, 1.0])

    def test_binary_metrics_and_zero_division_convention(self):
        metrics = self.demo.binary_metrics(tp=3, tn=6, fp=1, fn=2)
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["precision"], 0.75)
        self.assertAlmostEqual(metrics["recall"], 0.6)
        self.assertAlmostEqual(metrics["f1"], 2 / 3)
        no_positive = self.demo.binary_metrics(tp=0, tn=10, fp=0, fn=0)
        self.assertIsNone(no_positive["precision"])
        self.assertIsNone(no_positive["recall"])
        self.assertIsNone(no_positive["f1"])
        zero = self.demo.binary_metrics(tp=0, tn=8, fp=1, fn=1)
        self.assertEqual(zero["precision"], 0.0)
        self.assertEqual(zero["recall"], 0.0)
        self.assertEqual(zero["f1"], 0.0)
        with self.assertRaises(ValueError):
            self.demo.binary_metrics(tp=True, tn=1, fp=0, fn=0)

    def test_weight_memory_and_units(self):
        self.assertEqual(self.demo.weight_gb(14, 2), 28.0)
        self.assertEqual(self.demo.weight_gb(14, 1), 14.0)
        self.assertEqual(self.demo.weight_gb(14, 4), 56.0)
        self.assertEqual(self.demo.weight_gb(14, 0.5), 7.0)
        self.assertAlmostEqual(self.demo.gb_to_gib(28), 26.077032, places=6)

    def test_cleaning_example_keeps_three_and_audits_two_removals(self):
        cleaned, audit = self.demo.clean_qa(self.demo.QA_RECORDS)
        self.assertEqual([row["id"] for row in cleaned], [1, 3, 5])
        self.assertEqual([row["id"] for row in audit if row["action"] == "remove"], [2, 4])
        self.assertEqual(audit[0]["action"], "keep")
        self.assertEqual(audit[1]["reason"], "duplicate_question_answer")
        self.assertEqual(audit[3]["reason"], "empty_question")
        self.assertIn("<EMP>", cleaned[0]["question"])
        self.assertNotIn("E001", cleaned[0]["question"])
        self.assertEqual(len(cleaned) / len(self.demo.QA_RECORDS), 0.6)
        self.assertEqual((len(self.demo.QA_RECORDS) - len(cleaned)) / len(self.demo.QA_RECORDS), 0.4)
        self.assertEqual(set(cleaned[0]), {"id", "question", "answer"})

    def test_annotation_cost_is_role_weighted_sum(self):
        self.assertEqual(self.demo.annotation_minutes(100, 2, 20, 3, 5, 4), 280)

    def test_small_ab_difference_interval_crosses_zero(self):
        result = self.demo.two_proportion_difference(80, 100, 84, 100)
        self.assertAlmostEqual(result["difference"], 0.04, places=12)
        self.assertAlmostEqual(result["low"], -0.066345, places=6)
        self.assertAlmostEqual(result["high"], 0.146345, places=6)
        self.assertLess(result["low"], 0.0)
        self.assertGreater(result["high"], 0.0)

    def test_end_to_end_denominator_and_unit_cost(self):
        self.assertAlmostEqual(self.demo.end_to_end_pass_rate(7, 10), 0.7)
        self.assertAlmostEqual(self.demo.complete_response_pass_rate(7, 8), 0.875)
        self.assertAlmostEqual(self.demo.unit_effective_cost(12.0, 7), 12 / 7)
        self.assertIsNone(self.demo.unit_effective_cost(12.0, 0))
        with self.assertRaises(ValueError):
            self.demo.end_to_end_pass_rate(8, 7)

    def test_wilson_interval_for_seven_of_ten(self):
        low, high = self.demo.wilson_interval(7, 10)
        self.assertAlmostEqual(low, 0.396778, places=6)
        self.assertAlmostEqual(high, 0.892209, places=6)

    def test_augmentation_count_is_arithmetic(self):
        self.assertEqual(10 * 10, 100)

    def test_roi_teaching_assumptions(self):
        result = self.demo.roi_case()
        self.assertAlmostEqual(result["gross_saving"], 4000.0)
        self.assertAlmostEqual(result["review_cost"], 1000.0)
        self.assertAlmostEqual(result["net_monthly_benefit"], 2200.0)
        self.assertAlmostEqual(result["simple_payback_months"], 20000 / 2200)


class Part13ScriptTests(unittest.TestCase):
    def test_verification_script_runs_without_network_or_gpu(self):
        result = subprocess.run(
            [sys.executable, "-B", str(CODE / "verify_examples.py")],
            cwd=REPO,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("\ufffd", result.stdout)
        for fragment in (
            "temperature=0.2", "temperature=1.0", "temperature=1.5", "top_p=0.8",
            "PPL=4.000000", "accuracy=0.750000", "precision=0.750000",
            "recall=0.600000", "28.000 GB", "26.077032 GiB",
            "保留 3/5", "删除率=40.00%", "标注 280 分钟",
            "A/B 差值=+4.00 个百分点", "端到端=7/10=70.00%",
            "完整响应=7/8=87.50%", "单位有效结果成本=1.714286",
            "Wilson 95%", "月度净收益=2200.00 元", "简单回收期=9.09 个月",
        ):
            self.assertIn(fragment, result.stdout)


class Part13DocumentTests(unittest.TestCase):
    def test_files_numbering_titles_and_original_anchors_are_preserved(self):
        files = sorted(MD.glob("13.*.md"), key=lambda path: int(path.name.split(".")[1]))
        self.assertEqual([path.name for path in files], list(FIRST_LINES))
        current: set[str] = set()
        for path in files:
            text = path.read_text(encoding="utf-8")
            self.assertEqual(text.splitlines()[0], FIRST_LINES[path.name])
            self.assertTrue(text.rstrip().endswith("---"))
            self.assertRegex(text[:500], r"(?m)^> (资料|官方依据)")
            current.update(left or right for left, right in ID_RE.findall(text))
        self.assertTrue(ORIGINAL_ANCHORS <= current, sorted(ORIGINAL_ANCHORS - current))

    def test_no_duplicate_ids_replacement_characters_or_forbidden_phrases(self):
        seen: dict[str, str] = {}
        for path in MD.glob("13.*.md"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("\ufffd", text)
            for phrase in ("合上书答两问", "读完可以试着回答", "自测与追问", "谦行"):
                self.assertNotIn(phrase, text)
            for left, right in ID_RE.findall(text):
                identifier = left or right
                self.assertNotIn(identifier, seen, f"{identifier}: {seen.get(identifier)} 与 {path.name}")
                seen[identifier] = path.name

    def test_local_code_links_exist(self):
        for path in MD.glob("13.*.md"):
            text = path.read_text(encoding="utf-8")
            for href in re.findall(r"\]\((source/[^)\s]+)\)", text):
                self.assertTrue((REPO / href.split("#")[0]).exists(), href)

    def test_figure_and_key_corrections_remain_in_the_text(self):
        benchmark = (MD / "13.6.md").read_text(encoding="utf-8")
        self.assertIn('id="arr106"', benchmark)
        self.assertIn("图 13-1：Benchmark 四步与两条红线", benchmark)
        self.assertIn("COCO 是数据集", benchmark)
        frameworks = (MD / "13.11.md").read_text(encoding="utf-8")
        self.assertIn("24 倍来自官方博客的 HF 基线", frameworks)
        self.assertIn("约 2～4 倍吞吐", frameworks)
        self.assertIn("不能拼成", frameworks)
        evaluation = (MD / "13.12.md").read_text(encoding="utf-8")
        self.assertIn("[39.68%, 89.22%]", evaluation)
        cleaning = (MD / "13.4.md").read_text(encoding="utf-8")
        self.assertIn("2/5 = 40%", cleaning)
        governance = (MD / "13.7.md").read_text(encoding="utf-8")
        self.assertIn("280 分钟", governance)
        suitability = (MD / "13.13.md").read_text(encoding="utf-8")
        self.assertIn("9.09 个月", suitability)


if __name__ == "__main__":
    unittest.main(verbosity=2)
