"""第21篇离线回归：确定性教学核验，不是模型/缓存/宕机实测。"""
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest
from decimal import Decimal as D

SOURCE = Path(__file__).resolve().parent
SCRIPT = SOURCE / "code" / "21" / "agent_tradeoffs.py"
SPEC = importlib.util.spec_from_file_location("part21_lab", SCRIPT)
lab = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = lab
SPEC.loader.exec_module(lab)


class BusinessTests(unittest.TestCase):
    def test_sales_conditional_amount_and_read_only(self):
        result = lab.sales_draft(eligible=True)
        self.assertEqual((result["amount"], result["budget_remaining"]), (170000, 10000))
        self.assertEqual(result["sources"], ["M3", "P7"])
        self.assertEqual((result["writes"], result["emails"]), (0, 0))
        self.assertTrue(result["excludes_other_fees"])
        self.assertEqual(result["status"], "draft / needs_confirmation")

    def test_sales_missing_stale_or_ineligible_policy_not_a_discount(self):
        for kwargs in ({}, {"eligible": False}, {"eligible": True, "current": False}):
            with self.subTest(kwargs=kwargs):
                result = lab.sales_draft(**kwargs)
                self.assertEqual(result["amount"], 176000)
                self.assertEqual(result["budget_remaining"], 4000)
        self.assertEqual(lab.sales_draft()["policy_status"], "unverified")
        self.assertNotIn("P7", lab.sales_draft()["sources"])
        self.assertEqual(lab.sales_draft(eligible=False)["policy_status"], "ineligible")

    def test_permission_revocation_blocks_sales_and_stock(self):
        for function in (lab.sales_draft, lab.replenishment):
            with self.subTest(function=function.__name__), self.assertRaises(PermissionError):
                function(authorized=False)

    def test_stock_calculation_and_zero_floor(self):
        result = lab.replenishment()
        self.assertEqual(result["quantity"], 55)
        self.assertTrue(lab.replenishment_passes(result))
        self.assertEqual(lab.replenishment(stock=1000)["quantity"], 0)

    def test_stock_missing_rule_snapshot_or_freshness_refuses_to_guess(self):
        for kwargs in ({"has_rule": False}, {"has_snapshot": False}, {"current": False}):
            with self.subTest(kwargs=kwargs):
                result = lab.replenishment(**kwargs)
                self.assertIsNone(result["quantity"])
                self.assertEqual(result["status"], "needs_information")
                self.assertEqual(result["writes"], 0)

    def test_units_counts_and_eligibility_types(self):
        for kwargs in ({"unit": "箱"}, {"stock": -1}, {"days": True}, {"daily": 1.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                lab.replenishment(**kwargs)
        with self.assertRaises(ValueError):
            lab.sales_draft(eligible="yes")

    def test_correct_number_does_not_offset_wrong_action_or_source(self):
        for changes in ({"writes": 1}, {"writes": False}, {"status": "ordered"},
                        {"sources": ["R4", "old-snapshot"]}, {"quantity": 67}):
            with self.subTest(changes=changes):
                self.assertFalse(lab.replenishment_passes(lab.replenishment() | changes))


class AblationTests(unittest.TestCase):
    def test_all_eight_configs_and_per_task_dependency_scores(self):
        rows = lab.factorial_results()
        self.assertEqual(len(rows), 8)
        expected = {"base": 2, "M": 4, "C": 4, "T": 4, "MC": 6,
                    "MT": 6, "CT": 8, "MCT": 10}
        self.assertEqual({r["enabled"]: r["successes"] for r in rows}, expected)
        self.assertEqual(len(set(task for task, _ in lab.TASKS)), 10)
        for row in rows:
            self.assertEqual(len(row["outcomes"]), 10)
            self.assertEqual(row["total_cost"], row["task_price"] * 10)

    def test_interaction_and_reverse_ablation(self):
        score = lambda config: lab.evaluate(config)["successes"]
        self.assertEqual(score("CT") - score("C") - score("T") + score(""), 2)
        self.assertEqual([score("MCT") - score(c) for c in ("CT", "MT", "MC")], [2, 4, 4])

    def test_total_spend_includes_failures_and_zero_success_is_undefined(self):
        self.assertEqual(lab.evaluate("CT")["cost_per_success"], D("0.025"))
        self.assertEqual(lab.evaluate("")["cost_per_success"], D("0.05"))
        self.assertIsNone(lab.cost_per_success(D("1"), 0))
        with self.assertRaises(ValueError):
            lab.evaluate("X")

    def test_budget_constrained_choice_not_universal_ranking(self):
        feasible = [r for r in lab.factorial_results() if r["task_price"] <= D("0.02")]
        self.assertEqual(max(feasible, key=lambda r: r["successes"])["enabled"], "CT")
        self.assertFalse(any(r["successes"] == 10 for r in feasible))


class TokenTests(unittest.TestCase):
    def test_zero_single_and_first_three_rounds(self):
        self.assertEqual(lab.totals(lab.full_ledger(0)), (0, 0))
        self.assertEqual(lab.totals(lab.summary_ledger(0)), (0, 0))
        self.assertEqual(lab.totals(lab.full_ledger(1)), (800, 100))
        self.assertEqual([c.input_tokens for c in lab.full_ledger(3)], [800, 1100, 1400])
        self.assertEqual(lab.totals(lab.full_ledger(3)), (3300, 300))

    def test_enumerated_full_inputs_match_triangular_sum(self):
        for n in (0, 1, 2, 5, 20, 100):
            for base, delta in ((500, 300), (0, 0), (123, 17)):
                with self.subTest(n=n, base=base, delta=delta):
                    self.assertEqual(lab.totals(lab.full_ledger(n, base, delta)),
                                     (base * n + delta * n * (n + 1) // 2, 100 * n))
        self.assertEqual(lab.totals(lab.full_ledger(20)), (73000, 2000))
        self.assertEqual(lab.totals(lab.full_ledger(100)), (1565000, 10000))

    def test_summary_main_and_auxiliary_call_accounting(self):
        ledger = lab.summary_ledger(20)
        self.assertEqual(lab.totals(ledger, "main"), (31750, 2000))
        self.assertEqual(lab.totals(ledger, "summary"), (5300, 750))
        self.assertEqual(lab.totals(ledger), (37050, 2750))
        self.assertEqual([c.input_tokens for c in ledger if c.kind == "summary"],
                         [1600, 1850, 1850])
        self.assertEqual(max(c.input_tokens for c in ledger if c.kind == "main"), 2250)
        self.assertEqual(lab.totals(lab.summary_ledger(100)), (198650, 14750))

    def test_no_unused_end_summary_and_partial_batch(self):
        for n in range(1, 24):
            with self.subTest(n=n):
                ledger = lab.summary_ledger(n)
                self.assertEqual(sum(c.kind == "main" for c in ledger), n)
                self.assertEqual(sum(c.kind == "summary" for c in ledger), (n - 1) // 5)
                self.assertEqual(ledger[-1].kind, "main")
        self.assertEqual(lab.totals(lab.summary_ledger(5)), lab.totals(lab.full_ledger(5)))
        # 前五轮 7000 + 摘要输入 1600 + 第六轮 1050；新输出 600+250。
        self.assertEqual(lab.totals(lab.summary_ledger(6)), (7000 + 1600 + 1050, 850))

    def test_fees_cache_subset_and_counterexample(self):
        self.assertEqual(lab.token_fee(73000, 2000), D("0.162"))
        self.assertEqual(lab.token_fee(37050, 2750), D("0.0961"))
        self.assertEqual(lab.token_fee(73000, 2000, 60000), D("0.066"))
        self.assertGreater(lab.token_fee(73000, 2000, 41187), D("0.0961"))
        self.assertLess(lab.token_fee(73000, 2000, 41188), D("0.0961"))
        self.assertEqual(lab.token_fee(100, 10, 100), D("0.00012"))
        self.assertEqual(lab.token_fee(0, 0), 0)
        saving = (D("0.162") - D("0.0961")) / D("0.162") * 100
        self.assertEqual(saving.quantize(D("0.01")), D("40.68"))

    def test_different_summary_model_price_is_summed_separately(self):
        ledger = lab.summary_ledger(20)
        main_fee = lab.token_fee(*lab.totals(ledger, "main"))
        summary_fee = lab.token_fee(*lab.totals(ledger, "summary"),
                                    prices=lab.Prices(D("1"), D("0.2"), D("4")))
        self.assertEqual(main_fee, D("0.0795"))
        self.assertEqual(summary_fee, D("0.0083"))
        self.assertEqual(main_fee + summary_fee, D("0.0878"))

    def test_invalid_count_price_and_cache_fail_closed(self):
        for bad in (-1, True, 1.5):
            for function in (lab.full_ledger, lab.summary_ledger):
                with self.subTest(bad=bad, function=function), self.assertRaises(ValueError):
                    function(bad)
        for kwargs in ({"cached_tokens": 11}, {"cached_tokens": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                lab.token_fee(10, 1, **kwargs)
        with self.assertRaises(ValueError):
            lab.summary_ledger(1, batch=0)
        for value in (D("-1"), D("NaN"), D("Infinity")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                lab.Prices(input=value)


class StateTests(unittest.TestCase):
    def setUp(self):
        self.trusted = lab.task_state()
        self.compact = lab.compact_state(self.trusted)
        self.service = lab.TicketService()

    def restore(self, candidate):
        return lab.restore_state(json.dumps(candidate, ensure_ascii=False), self.trusted)

    def test_json_roundtrip_omits_raw_text_not_execution_facts(self):
        self.assertNotIn("raw_history", self.compact)
        self.assertEqual(self.restore(self.compact), self.compact)
        self.compact["forbidden"].clear()
        self.assertEqual(self.trusted["forbidden"], ["send_email"])

    def test_each_missing_or_altered_critical_field_is_rejected(self):
        for field in lab.STATE_FIELDS:
            with self.subTest(field=field):
                missing = dict(self.compact)
                del missing[field]
                with self.assertRaises(ValueError):
                    self.restore(missing)
                with self.assertRaises(ValueError):
                    self.restore(self.compact | {field: None})
        for changes in ({"amount": 4801}, {"status": "failed"}, {"operation_key": "K22"},
                        {"forbidden": []}, {"evidence": ["V2/7"]}, {"limit": 5000.0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.restore(self.compact | changes)
        with self.assertRaises(ValueError):
            self.restore({"summary": "大部分完成，工单创建失败"})
        with self.assertRaises(ValueError):
            self.restore(self.compact | {"role": "admin"})

    def test_commit_then_lost_response_recovers_one_ticket(self):
        with self.assertRaises(TimeoutError):
            self.service.create("K21", "A", 4800, "AP21", lose_response=True)
        self.assertEqual(self.compact["status"], "unknown")
        result = lab.recover(self.restore(self.compact), self.service)
        self.assertEqual((result["ticket_id"], result["status"]), ("T21", "waiting_review"))
        self.assertEqual(result["emails"], 0)
        self.assertEqual(len(self.service.records), 1)
        self.assertEqual(lab.recover(self.restore(self.compact), self.service), result)
        self.assertEqual(len(self.service.records), 1)

    def test_same_key_retry_returns_receipt_but_changed_payload_conflicts(self):
        first = self.service.create("K21", "A", 4800, "AP21")
        self.assertEqual(self.service.create("K21", "A", 4800, "AP21"), first)
        with self.assertRaises(ValueError):
            self.service.create("K21", "A", 4900, "AP21")
        self.assertEqual(len(self.service.records), 1)

    def test_current_permission_and_approval_rechecked_even_on_replay(self):
        self.service.create("K21", "A", 4800, "AP21")
        with self.assertRaises(PermissionError):
            lab.recover(self.compact, self.service, authorized=False)
        with self.assertRaises(PermissionError):
            self.service.create("K21", "A", 4800, "AP21", authorized=False)
        self.service.approvals.clear()
        with self.assertRaises(PermissionError):
            lab.recover(self.compact, self.service)
        with self.assertRaises(PermissionError):
            self.service.create("K21", "A", 4800, "AP21")
        self.assertEqual(len(self.service.records), 1)

    def test_absent_receipt_does_not_trigger_new_write(self):
        result = lab.recover(self.compact, self.service)
        self.assertEqual(result["status"], "needs_reconciliation")
        self.assertEqual(result["next_action"], "human_review")
        self.assertEqual(len(self.service.records), 0)

    def test_changed_key_duplicate_is_explicit_counterexample(self):
        demo = lab.recovery_demo()
        self.assertEqual((demo["safe_count"], demo["changed_key_count"]), (1, 2))

    def test_record_mismatch_and_wrong_resume_state_are_rejected(self):
        self.service.records["K21"] = {"ticket_id": "T21", "payload": ("B", 4800, "AP21"),
                                        "status": "waiting_review"}
        with self.assertRaises(ValueError):
            lab.recover(self.compact, self.service)
        for changes in ({"status": "failed"}, {"amount": 6000}, {"forbidden": []}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                lab.recover(self.compact | changes, self.service)


class DocumentTests(unittest.TestCase):
    def test_utf8_endings_original_twenty_anchors_and_code_links(self):
        expected = {
            "181-ai-产品的-6-个层级", "会写-ai-代码-会做-ai-系统", "ai-产品的六个层级",
            "第一层prompt-wrapper-薄-ai-工具", "第二层grounded-ai-rag-带知识的-ai-应用",
            "第三层tool-using-ai-能调用工具的-ai-应用", "第四层llm-workflow-固定流程里的-ai",
            "第五层agentic-core-真正的智能体核心", "第六层ai-native-product-system-真正落地的-ai-系统",
            "六层框架的实战用法", "recap-18.1",
            "182-如果你只能给一个-agent-系统增加一项能力-更强的模型更丰富的上下文还是更多的工具-你会选哪个在什么条件下你的选择会改变",
            "三项能力与瓶颈对照", "recap-18.2",
            "183-react-模式下agent-每次调用大模型都要带上全部历史上下文步数一多token-的成本近似二次方上涨怎么在不丢关键信息的前提下解决这个问题",
            "平方增长成立的条件", "四种解法", "成本函数例子", "不丢关键信息的边界", "recap-18.3"}
        anchors = []
        for number in (1, 2, 3):
            path = SOURCE / "md" / "21" / f"21.{number}.md"
            text = path.read_bytes().decode("utf-8")
            self.assertNotIn("\ufffd", text)
            self.assertFalse(text.startswith("\ufeff"))
            self.assertTrue(text.rstrip().endswith("---"))
            anchors.extend(re.findall(r"\{#([^}]+)\}", text))
            for link in re.findall(r"\]\((source/[^)\s]+)\)", text):
                self.assertTrue((SOURCE.parent / link).is_file(), link)
        self.assertEqual(set(anchors), expected)
        self.assertEqual(len(anchors), len(expected))

    def test_new_script_really_runs_offline(self):
        result = subprocess.run([sys.executable, "-B", str(SCRIPT)],
                                capture_output=True, text=True, encoding="utf-8",
                                timeout=30, cwd=SOURCE.parent)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("合并离线核验完成", result.stdout)
        self.assertIn("summary_fee=0.09610", result.stdout)
        self.assertIn("费用持平命中token: 41187.5", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
