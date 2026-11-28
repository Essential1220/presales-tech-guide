"""第22篇离线回归：仅标准库、合成数据，不调用模型或执行工具。

运行：PYTHONIOENCODING=utf-8 D:/python/python.exe -B source/test_part22.py -v
"""
from __future__ import annotations

import contextlib
from dataclasses import replace
from fractions import Fraction
import importlib.util
import io
from pathlib import Path
import re
import socket
import sys
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

SOURCE = Path(__file__).resolve().parent
CODE = SOURCE / "code" / "22"
sys.path.insert(0, str(CODE))
import delivery_examples as examples


EXPECTED_ANCHORS = {
    1: {"191-生成式-ai-备案与算法备案大模型上线的合规门槛", "三个概念别混为一谈",
        "售前的第一刀面向公众还是企业内部", "容易漏掉的义务生成内容标识", "recap-19.1"},
    2: {"192-数据安全与隐私保护上线前必须回答的五个问题", "五个必答问题",
        "供应商与-acl-边界", "法规底座", "recap-19.2"},
    3: {"193-poc-测试怎么做才能赢", "poc-五要素", "阶段与产物", "验收与失败记录", "recap-19.3"},
    4: {"194-技术投标技术分怎么拿", "先做评分点映射", "技术标五件套", "d194-pitfall", "recap-19.4"},
    5: {"195-等保与信创政企项目的两道门槛", "等保-20定级备案整改测评", "关基与采购审查",
        "信创国产化清单与大模型落地的真实难点", "recap-19.5"},
    6: {"196-ai-安全与内容风控提示词注入越狱与护栏", "攻击面三类典型手法",
        "分层防御假设模型一定会被骗", "异议防线", "recap-19.6"},
    7: {"197-上线之后llmops-与持续运营", "运营四件事", "灰度与回滚", "商务包", "recap-19.7"},
    8: {"198-售前能力地图与面试考察维度", "d198-six-dimensions", "d198-interview-update",
        "d198-project-story", "d198-career-transfer", "d198-self-check", "recap-19.8"},
}


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.expected = {f"q{i}": "normal" for i in range(12)}
        self.rows = [examples.Observation(f"q{i}", i < 10, i < 11,
                                         5000 if i == 11 else 1000, False)
                     for i in range(12)]

    def test_timeout_remains_in_denominator(self):
        report = examples.poc_report(self.expected, self.rows)
        self.assertEqual(report["total"], 12)
        self.assertEqual(report["completed"], 11)
        self.assertAlmostEqual(report["success_rate"], 10 / 12)
        self.assertEqual(report["p95_terminal_ms"], 5000)
        self.assertEqual(report["decision"], "fail")

    def test_missing_duplicate_and_unexpected_rows_are_rejected(self):
        for rows in (self.rows[:-1], self.rows + [self.rows[0]],
                     self.rows[:-1] + [replace(self.rows[-1], case_id="unknown")]):
            with self.subTest(rows=len(rows)), self.assertRaises(ValueError):
                examples.poc_report(self.expected, rows)

    def test_unreviewed_is_inconclusive_not_pass(self):
        rows = [examples.Observation("q0", None, True, 100, False)]
        report = examples.poc_report({"q0": "normal"}, rows, min_success=0)
        self.assertEqual(report["unknown"], 1)
        self.assertEqual(report["decision"], "inconclusive")

    def test_critical_failure_overrides_perfect_average(self):
        rows = [examples.Observation("q0", True, True, 100, True)]
        report = examples.poc_report({"q0": "normal"}, rows)
        self.assertEqual(report["success_rate"], 1)
        self.assertEqual(report["decision"], "fail")

    def test_strata_and_success_case(self):
        expected = {"q0": "answer", "q1": "refusal"}
        rows = [examples.Observation(q, True, True, 100, False) for q in expected]
        report = examples.poc_report(expected, rows)
        self.assertEqual(report["decision"], "pass")
        self.assertEqual(report["by_slice"]["refusal"]["total"], 1)
        self.assertEqual(report["by_slice"]["answer"]["success_rate"], 1)

    def test_invalid_data_is_not_silently_accepted(self):
        invalid = [replace(self.rows[0], terminal_ms=float("nan")),
                   replace(self.rows[0], terminal_ms=-1),
                   replace(self.rows[0], terminal_ms=True),
                   replace(self.rows[0], passed="yes"),
                   replace(self.rows[0], completed=False),
                   replace(self.rows[0], critical_failure=None)]
        for row in invalid:
            with self.subTest(row=row), self.assertRaises(ValueError):
                examples.poc_report({row.case_id: "normal"}, [row])
        with self.assertRaises(ValueError):
            examples.poc_report({}, [])
        with self.assertRaises(ValueError):
            examples.poc_report(self.expected, self.rows, min_success=float("nan"))

    def test_nearest_rank_and_invalid_inputs(self):
        self.assertEqual(examples.nearest_rank(list(range(1, 21)), .95), 19)
        self.assertEqual(examples.nearest_rank([5], .95), 5)
        for values, p in (([], .95), ([1], 0), ([1], 1.1), ([float("inf")], .95)):
            with self.subTest(values=values, p=p), self.assertRaises(ValueError):
                examples.nearest_rank(values, p)

    def test_bid_arithmetic_uses_exact_rationals(self):
        self.assertEqual(examples.bid_score(60, 100, 90), Fraction(87))
        self.assertEqual(examples.bid_score(57, 90, 90), Fraction(87))
        self.assertEqual(examples.bid_score(62, 110, 90), Fraction(952, 11))
        with self.assertRaises(ValueError):
            examples.bid_score(60, 0, 90)
        with self.assertRaises(ValueError):
            examples.bid_score(60, 80, 90)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.identity = ("tenant-a", "user-a")
        self.entry = examples.CacheEntry("tenant-a", (("policy", 2), ("appendix", 1)), "合成答案")
        self.grants = {self.identity: {"policy", "appendix"}}
        self.revisions = {("tenant-a", "policy"): 2, ("tenant-a", "appendix"): 1}

    def test_current_authorized_hit(self):
        self.assertEqual(examples.cached_answer(self.identity, self.entry,
                                               self.grants, self.revisions), "合成答案")

    def test_revocation_cross_tenant_stale_or_missing_reference_denies(self):
        variants = [(("tenant-b", "user-a"), self.entry, self.grants, self.revisions),
                    (self.identity, self.entry, {self.identity: {"policy"}}, self.revisions),
                    (self.identity, self.entry, self.grants, {}),
                    (self.identity, replace(self.entry, references=(("policy", 1),)),
                     self.grants, self.revisions),
                    (self.identity, replace(self.entry, references=()), self.grants, self.revisions)]
        for args in variants:
            with self.subTest(args=args):
                self.assertIsNone(examples.cached_answer(*args))


class ToolGateTests(unittest.TestCase):
    def setUp(self):
        self.identity = ("tenant-a", "user-a")
        self.action = examples.make_action("tenant-a", "draft-1", "send",
                                           {"recipient": "synthetic-recipient", "body_version": 2}, 4)
        self.approval = examples.Approval(self.identity, self.action, 100)
        self.options = dict(allowed={("draft-1", "send")}, current_permission_epoch=4,
                            policy_available=True, approval=self.approval, now=50)

    def test_exact_approval_allows_only_a_decision(self):
        self.assertEqual(examples.tool_decision(self.identity, self.action, **self.options), "allow")

    def test_missing_expired_changed_or_other_user_approval_denies(self):
        for approval in (None, replace(self.approval, expires_at=50),
                         replace(self.approval, identity=("tenant-a", "user-b")),
                         replace(self.approval, expires_at=float("inf"))):
            with self.subTest(approval=approval):
                result = examples.tool_decision(self.identity, self.action,
                                               **{**self.options, "approval": approval})
                self.assertNotEqual(result, "allow")
        changed = examples.make_action("tenant-a", "draft-1", "send",
                                       {"recipient": "changed-recipient", "body_version": 2}, 4)
        self.assertNotEqual(examples.tool_decision(self.identity, changed, **self.options), "allow")

    def test_current_permissions_and_policy_take_priority_over_approval(self):
        for options in ({"allowed": set()}, {"current_permission_epoch": 5},
                        {"policy_available": False}, {"now": float("nan")}):
            with self.subTest(options=options):
                result = examples.tool_decision(self.identity, self.action, **{**self.options, **options})
                self.assertNotEqual(result, "allow")
        self.assertNotEqual(examples.tool_decision(("tenant-b", "user-a"), self.action,
                                                  **self.options), "allow")

    def test_read_uses_current_permission_without_send_approval(self):
        action = replace(self.action, operation="read")
        options = {**self.options, "allowed": {("draft-1", "read")}, "approval": None}
        self.assertEqual(examples.tool_decision(self.identity, action, **options), "allow")

    def test_malformed_permission_versions_cannot_authorize(self):
        for version in (True, -1, 4.0):
            action = replace(self.action, operation="read", permission_epoch=version)
            options = {**self.options, "allowed": {("draft-1", "read")},
                       "current_permission_epoch": version}
            with self.subTest(version=version):
                self.assertNotEqual(examples.tool_decision(self.identity, action, **options), "allow")
                with self.assertRaises(ValueError):
                    examples.make_action("tenant-a", "draft-1", "read", {}, version)

    def test_unknown_operation_is_denied_even_if_listed(self):
        action = replace(self.action, operation="export")
        options = {**self.options, "allowed": {("draft-1", "export")},
                   "approval": replace(self.approval, action=action)}
        self.assertNotEqual(examples.tool_decision(self.identity, action, **options), "allow")


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.options = dict(request_count=100, observed_minutes=30, p95_ms=1000, error_rate=0,
                            critical_incident=False, acl_current=True, rollback_ready=True)

    def test_sufficient_evidence_allows_expansion(self):
        self.assertEqual(examples.release_decision(**self.options), "expand")

    def test_small_sample_and_short_window_do_not_expand(self):
        for options in ({"request_count": 99}, {"observed_minutes": 29}):
            self.assertEqual(examples.release_decision(**{**self.options, **options}), "observe")

    def test_unknown_invalid_metrics_and_missing_recovery_hold(self):
        for options in ({"p95_ms": None}, {"error_rate": None}, {"p95_ms": float("nan")},
                        {"error_rate": 1.1}, {"request_count": -1}, {"rollback_ready": False}):
            with self.subTest(options=options):
                self.assertEqual(examples.release_decision(**{**self.options, **options}), "hold")

    def test_critical_event_or_stale_acl_stops_before_window(self):
        for options in ({"critical_incident": True, "request_count": 0}, {"acl_current": False}):
            self.assertEqual(examples.release_decision(**{**self.options, **options}), "stop_and_contain")

    def test_metric_breach_recommends_rollback_not_executes_it(self):
        self.assertEqual(examples.release_decision(**{**self.options, "error_rate": .02}), "rollback")


class DocumentTests(unittest.TestCase):
    def test_structure_old_anchors_encoding_and_cases(self):
        directory = SOURCE / "md" / "22"
        self.assertEqual(len(list(directory.glob("22.*.md"))), 8)
        all_ids = []
        for number, expected in EXPECTED_ANCHORS.items():
            with self.subTest(section=number):
                raw = (directory / f"22.{number}.md").read_bytes()
                self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
                text = raw.decode("utf-8")
                ids = re.findall(r"\{#([^}\s]+)\}", text)
                self.assertTrue(expected <= set(ids))
                all_ids.extend(ids)
                self.assertTrue(text.startswith(f"## 22.{number} "))
                self.assertTrue(text.rstrip().endswith("---"))
                self.assertIn("完整案例", text)
                self.assertNotIn("\ufffd", text)
                self.assertNotRegex(text, r"(?m)^#{1,6}[^\n]*(?:自测|追问|自检|练习)")
                self.assertNotIn("售前技术宝典", text)
                self.assertNotIn("来源说明", text)
                for target in re.findall(r"\]\((source/[^)#\s]+)", text):
                    self.assertTrue((SOURCE.parent / target).is_file(), target)
        self.assertEqual(len(all_ids), len(set(all_ids)))

    def test_chinese_svg_remains_well_formed(self):
        text = (SOURCE / "md" / "22" / "22.6.md").read_text(encoding="utf-8")
        svg = re.search(r"<svg\b.*?</svg>", text, re.S).group()
        # 只解析本地固定文档内的 SVG；拒绝 DTD/实体声明，不处理外部 XML。
        self.assertLess(len(svg), 20000)
        self.assertNotRegex(svg, r"<!DOCTYPE|<!ENTITY")
        root = ET.fromstring(svg)
        self.assertIn("分层防御五层", root.attrib["aria-label"])

    def test_import_is_quiet_and_cannot_open_network(self):
        spec = importlib.util.spec_from_file_location("part22_import_probe", CODE / "delivery_examples.py")
        module = importlib.util.module_from_spec(spec)
        output = io.StringIO()
        sys.modules[spec.name] = module
        try:
            with contextlib.redirect_stdout(output), patch.object(socket, "socket", side_effect=AssertionError("禁止联网")):
                spec.loader.exec_module(module)
        finally:
            del sys.modules[spec.name]
        self.assertEqual(output.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
