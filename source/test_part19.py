"""第19篇独立算术与边界测试；仅标准库、合成数据，无业务连接。"""
import importlib.util
import math
import re
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path
import unittest


SOURCE = Path(__file__).resolve().parent
MODULE = SOURCE / "code" / "19" / "industry_arithmetic.py"
spec = importlib.util.spec_from_file_location("industry_arithmetic", MODULE)
calc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calc)


class DocumentContractTests(unittest.TestCase):
    def test_all_36_original_anchors_are_retained(self):
        cases = [
            (1, "教育行业", "教育", "个性化学习路径推荐", "智能作业批改与反馈"),
            (2, "金融行业", "金融", "智能风控与信贷审核", "智能投顾与量化交易"),
            (3, "制造业", "制造", "预测性维护与设备管理", "ai-视觉质量检测"),
            (4, "医疗健康", "医疗", "医学影像智能诊断", "ai-辅助药物研发"),
            (5, "零售电商", "零售", "个性化商品推荐", "智能供应链与库存优化"),
            (6, "政务行业", "政务", "智能政务服务", "城市安全与应急响应"),
        ]
        for number, title, sector, scene1, scene2 in cases:
            with self.subTest(section=number):
                text = (SOURCE / "md" / "19" / f"19.{number}.md").read_text(encoding="utf-8")
                found = {a or b for a, b in re.findall(r'\{#([^}\s]+)\}|\bid=[\'"]([^\'"]+)[\'"]', text)}
                expected = {f"16{number}-{title}", f"{sector}行业卡",
                            f"{sector}技术路线合规红线与准确率门槛", f"recap-16.{number}",
                            f"场景-1{scene1}", f"场景-2{scene2}"}
                self.assertTrue(expected <= found, expected - found)
                self.assertEqual(len(expected), 6)

    def test_utf8_without_bom_and_markdown_terminators(self):
        chapters = sorted((SOURCE / "md" / "19").glob("19.*.md"))
        self.assertEqual(len(chapters), 6)
        for path in chapters + [MODULE, Path(__file__).resolve()]:
            with self.subTest(path=path.name):
                raw = path.read_bytes()
                self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
                text = raw.decode("utf-8")
                self.assertNotIn("\ufffd", text)
                if path.suffix == ".md":
                    self.assertTrue(text.rstrip().endswith("---"))
                    self.assertIn("source/code/19/industry_arithmetic.py", text)
                    self.assertIn("source/test_part19.py", text)


class EducationTests(unittest.TestCase):
    def test_wrong_answer_is_not_certain_non_mastery(self):
        result = calc.mastery_update(.4, .1, .2, False, .1)
        # 独立枚举100人的条件频数：40名已掌握者错4人，60名未掌握者错48人。
        self.assertAlmostEqual(result["posterior"], float(Fraction(4, 52)))
        self.assertAlmostEqual(result["next_mastery"], float(Fraction(11, 65)))
        self.assertAlmostEqual(result["next_correct"], float(Fraction(207, 650)))

    def test_correct_answer_and_no_learning(self):
        result = calc.mastery_update(.4, .1, .2, True, 0)
        self.assertAlmostEqual(result["posterior"], .75)  # 36/(36+12)
        self.assertEqual(result["posterior"], result["next_mastery"])

    def test_impossible_observation_and_invalid_probability(self):
        with self.assertRaises(ValueError):
            calc.mastery_update(1, 0, 0, False, 0)
        for value in (-.1, 1.1, math.nan, math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                calc.mastery_update(value, .1, .2, True, .1)
        with self.assertRaises(ValueError):
            calc.mastery_update(.4, .1, .2, "错", .1)


class TimeAndCreditTests(unittest.TestCase):
    def test_full_cohort_maturity_boundary(self):
        start = date(2024, 1, 1)
        end = start + timedelta(days=365)
        self.assertIsNone(calc.credit_label(start, end - timedelta(days=1)))
        self.assertEqual(calc.credit_label(start, end), 0)
        self.assertEqual(calc.credit_label(start, end, end), 1)
        self.assertEqual(calc.credit_label(start, end + timedelta(days=2),
                                          end + timedelta(days=1)), 0)
        # 即使已知早期违约，本例也统一等待同批次窗口成熟，避免只纳入早期正例。
        self.assertIsNone(calc.credit_label(start, start + timedelta(days=20),
                                           start + timedelta(days=10)))

    def test_invalid_label_dates_and_horizon(self):
        start = date(2024, 1, 1)
        for observed, default, horizon in (
            (start - timedelta(days=1), None, 365),
            (start, start - timedelta(days=1), 365),
            (start, start + timedelta(days=1), 365),
            (start, None, 0),
        ):
            with self.subTest(observed=observed, default=default, horizon=horizon):
                with self.assertRaises(ValueError):
                    calc.credit_label(start, observed, default, horizon)

    def test_available_time_not_only_event_time(self):
        self.assertTrue(calc.feature_visible(8, 10, 10))
        self.assertFalse(calc.feature_visible(8, 11, 10))
        self.assertFalse(calc.feature_visible(11, 11, 10))
        with self.assertRaises(ValueError):
            calc.feature_visible(10, 9, 10)

    def test_credit_loss_and_threshold_cost(self):
        self.assertAlmostEqual(calc.expected_credit_loss(.02, .6, 100000), 1200)
        self.assertEqual(calc.error_cost(5, 45, 20000, 1000), 145000)
        self.assertEqual(calc.error_cost(2, 196, 20000, 1000), 236000)
        # 单独核算复核资源，不把高召回率当作低成本。
        self.assertEqual(calc.error_cost(5, 45, 20000, 1000, 60 * 20), 146200)

    def test_negative_cost_and_invalid_pd_rejected(self):
        with self.assertRaises(ValueError):
            calc.error_cost(-1, 2, 20000, 1000)
        with self.assertRaises(ValueError):
            calc.expected_credit_loss(.1, 1.1, 100000)
        with self.assertRaises(ValueError):
            calc.error_cost(1, 2, math.inf, 1000)


class ManufacturingTests(unittest.TestCase):
    def test_event_lead_not_point_accuracy(self):
        result = calc.maintenance_metrics([12, 1, None], 5, 20)
        self.assertEqual(result["actionable_events"], 1)
        self.assertAlmostEqual(result["event_recall"], 1 / 3)
        self.assertEqual(result["false_alarms_per_device_day"], .25)
        self.assertEqual(result["valid_leads"], (12,))

    def test_inspection_cost_and_rare_defect_denominators(self):
        self.assertEqual(calc.error_cost(2, 5, 20000, 300), 41500)
        visual = calc.confusion_metrics(8, 100, 2, 9890)
        self.assertEqual(visual["sensitivity"], .8)
        self.assertAlmostEqual(visual["ppv"], float(Fraction(2, 27)))
        self.assertAlmostEqual(Fraction(8 + 9890, 10000), .9898)

    def test_inclusive_lead_boundaries(self):
        result = calc.maintenance_metrics([2, 24, 1.99, 24.01, None], 0, 1)
        self.assertEqual(result["actionable_events"], 2)
        self.assertEqual(result["valid_leads"], (2, 24))

    def test_no_failure_is_not_perfect_recall(self):
        result = calc.maintenance_metrics([], 0, 1)
        self.assertIsNone(result["event_recall"])
        self.assertEqual(result["false_alarms_per_device_day"], 0)
        for leads, false_alarms, days in (([1], 0, 0), ([-1], 0, 1),
                                          ([math.nan], 0, 1), ([], -1, 1)):
            with self.assertRaises(ValueError):
                calc.maintenance_metrics(leads, false_alarms, days)


class MedicalTests(unittest.TestCase):
    def test_original_screening_table(self):
        result = calc.confusion_metrics(90, 90, 10, 810)
        self.assertEqual(result["sensitivity"], .9)
        self.assertEqual(result["specificity"], .9)
        self.assertEqual(result["ppv"], .5)

    def test_low_prevalence_and_no_positive_predictions(self):
        result = calc.confusion_metrics(90, 990, 10, 8910)
        self.assertAlmostEqual(result["ppv"], float(Fraction(1, 12)))
        self.assertEqual(calc.confusion_metrics(0, 0, 10, 90)["ppv"], None)
        self.assertIsNone(calc.confusion_metrics(0, 0, 0, 0)["sensitivity"])
        self.assertIsNone(calc.confusion_metrics(0, 0, 0, 0)["specificity"])
        with self.assertRaises(ValueError):
            calc.confusion_metrics(1.5, 0, 0, 0)

    def test_zero_miss_is_not_zero_population_risk(self):
        upper = calc.zero_event_upper(100)
        self.assertAlmostEqual(upper, .0295130496070399)
        self.assertAlmostEqual((1 - upper) ** 100, .05)
        with self.assertRaises(ValueError):
            calc.zero_event_upper(0)


class RetailTests(unittest.TestCase):
    def test_error_denominators_and_training_only_scale(self):
        result = calc.forecast_errors([0, 10, 20], [2, 8, 15], [8, 10, 12, 10])
        self.assertEqual(result["mae"], 3)
        self.assertEqual(result["wape"], .3)
        self.assertEqual(result["mase"], 1.5)
        seasonal = calc.forecast_errors([12], [10], [1, 3, 2, 4], season=2)
        self.assertEqual(seasonal["mase"], 2)

    def test_zero_denominators_not_zero_error(self):
        result = calc.forecast_errors([0, 0], [1, 1], [2, 2, 2])
        self.assertEqual(result["mae"], 1)
        self.assertIsNone(result["wape"])
        self.assertIsNone(result["mase"])
        for actual, forecast, train in (([], [], [1, 2]), ([1], [], [1, 2]),
                                        ([1], [1], [1]), ([math.nan], [1], [1, 2])):
            with self.assertRaises(ValueError):
                calc.forecast_errors(actual, forecast, train)

    def test_inventory_cost_by_explicit_scenario_enumeration(self):
        scenarios = [(10, .2), (20, .5), (30, .3)]
        costs = [calc.inventory_cost(q, scenarios, 8, 2) for q in (10, 20, 21, 30)]
        self.assertEqual(costs, [88, 28, 27, 18])
        # 独立列举三种需求下订30件的损失：40、20、0元。
        self.assertEqual(costs[-1], .2 * 40 + .5 * 20 + .3 * 0)

    def test_invalid_inventory_distribution(self):
        for scenarios in ([], [(10, .5)], [(10, -.1), (20, 1.1)]):
            with self.assertRaises(ValueError):
                calc.inventory_cost(20, scenarios, 8, 2)
        with self.assertRaises(ValueError):
            calc.inventory_cost(-1, [(10, 1)], 8, 2)


class GovernmentTests(unittest.TestCase):
    def policy(self, **changes):
        record = dict(version="旧版", region="甲区", item="居住证首次申领",
                      published=date(2024, 1, 1), effective=date(2024, 1, 1),
                      expires=date(2024, 7, 1), ingested=date(2024, 1, 2))
        record.update(changes)
        return record

    def test_effective_and_expiry_dates_are_half_open(self):
        old = self.policy()
        new = self.policy(version="新版", published=date(2024, 6, 15),
                          effective=date(2024, 7, 1), expires=None,
                          ingested=date(2024, 6, 16))
        args = ("甲区", "居住证首次申领")
        self.assertEqual(calc.eligible_policies([old, new], *args, date(2024, 6, 30),
                                              date(2024, 6, 30)), [old])
        self.assertEqual(calc.eligible_policies([old, new], *args, date(2024, 7, 1),
                                              date(2024, 7, 1)), [new])

    def test_wrong_region_item_and_unavailable_documents_excluded(self):
        good = self.policy()
        records = [good, self.policy(region="乙区"), self.policy(item="居住证补领"),
                   self.policy(published=date(2024, 8, 1), ingested=date(2024, 8, 2)),
                   self.policy(ingested=date(2024, 8, 1))]
        self.assertEqual(calc.eligible_policies(records, "甲区", "居住证首次申领",
                                              date(2024, 6, 30), date(2024, 6, 30)), [good])

    def test_future_service_date_differs_from_knowledge_cutoff(self):
        old = self.policy()
        new = self.policy(version="新版", published=date(2024, 6, 15),
                          ingested=date(2024, 6, 16), effective=date(2024, 7, 1),
                          expires=None)
        result = calc.eligible_policies([old, new], "甲区", "居住证首次申领",
                                        date(2024, 7, 1), date(2024, 6, 30))
        self.assertEqual(result, [new])
        # 新版后来入库，历史答复不能借用；旧版在拟办日也已不适用。
        late = self.policy(version="晚入库新版", published=date(2024, 6, 15),
                           ingested=date(2024, 7, 2), effective=date(2024, 7, 1),
                           expires=None)
        self.assertEqual(calc.eligible_policies([old, late], "甲区", "居住证首次申领",
                                               date(2024, 7, 1), date(2024, 6, 30)), [])

    def test_conflicting_sources_are_not_silently_ranked(self):
        first = self.policy()
        other = self.policy(version="重叠版本")
        self.assertEqual(len(calc.eligible_policies([first, other], "甲区", "居住证首次申领",
                                                   date(2024, 5, 1), date(2024, 5, 1))), 2)
        with self.assertRaises(ValueError):
            calc.eligible_policies([self.policy(expires=date(2023, 1, 1))], "甲区",
                                   "居住证首次申领", date(2024, 5, 1), date(2024, 5, 1))

    def test_answer_coverage_wrong_answer_and_review_budget(self):
        result = calc.answer_metrics(100, 80, 4, 20)
        self.assertEqual(result["coverage"], .8)
        self.assertEqual(result["answered_accuracy"], .95)
        self.assertEqual(result["overall_wrong_rate"], .04)
        self.assertIsNone(calc.answer_metrics(0, 0, 0, 0)["coverage"])
        self.assertEqual(calc.error_cost(0, 4, 0, 100, 20 * 10 + 100 * .2), 620)
        with self.assertRaises(ValueError):
            calc.answer_metrics(100, 80, 4, 19)


if __name__ == "__main__":
    unittest.main(verbosity=2)
