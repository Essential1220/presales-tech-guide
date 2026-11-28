"""第 14 篇回归测试：正文边界、统一核验脚本和运维状态机。"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parent
MD = SOURCE / "md" / "14"
CODE = SOURCE / "code" / "14"
SCRIPT = CODE / "14_cloud_checks.py"
ID_RE = re.compile(r"\{#([^}\s]+)\}|\bid=['\"]([^'\"]+)['\"]")


def load_script():
    spec = importlib.util.spec_from_file_location("part14_cloud_checks", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class DocumentBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = sorted(MD.glob("14.*.md"), key=lambda path: int(path.stem.split(".")[1]))
        cls.texts = {path.stem: path.read_text(encoding="utf-8") for path in cls.files}

    def test_eight_sections_keep_titles_separators_and_utf8(self):
        self.assertEqual([path.stem for path in self.files], [f"14.{index}" for index in range(1, 9)])
        top_ids = {
            "14.1": "111-云计算基础篇", "14.2": "112-云计算技术篇",
            "14.3": "113-数据中心篇", "14.4": "114-云服务器产品篇",
            "14.5": "115-虚拟化进阶篇", "14.6": "116-云上运维篇",
            "14.7": "117-行业洞察篇", "14.8": "118-售前业务篇",
        }
        for stem, text in self.texts.items():
            with self.subTest(section=stem):
                number = int(stem.split(".")[1])
                self.assertTrue(text.startswith(f"## {stem} "))
                self.assertTrue(text.splitlines()[0].endswith("{#" + top_ids[stem] + "}"))
                self.assertTrue(text.rstrip().endswith("---"))
                self.assertNotIn("\ufffd", text)
                self.assertFalse((MD / f"{stem}.md").read_bytes().startswith(b"\xef\xbb\xbf"))
                self.assertGreater(number, 0)

    def test_all_114_anchors_are_unique(self):
        occurrences = []
        for stem, text in self.texts.items():
            ids = [left or right for left, right in ID_RE.findall(text)]
            self.assertEqual(len(ids), len(set(ids)), stem)
            occurrences.extend(ids)
        self.assertEqual(len(occurrences), 114)
        self.assertEqual(len(occurrences), len(set(occurrences)))

    def test_local_code_links_exist_and_stay_in_part14(self):
        linked_sections = set()
        for stem, text in self.texts.items():
            for href in re.findall(r"\]\((source/[^)\s]+)\)", text):
                with self.subTest(section=stem, href=href):
                    self.assertTrue(href.startswith("source/code/14/"), href)
                    self.assertTrue((REPO / href.split("#")[0]).is_file(), href)
                    linked_sections.add(stem)
        self.assertEqual(linked_sections, {f"14.{index}" for index in range(1, 9)})

    def test_internal_links_resolve_and_no_fenced_code_or_repeated_self_test(self):
        known_ids = set()
        for path in (SOURCE / "md").glob("**/*.md"):
            known_ids.update(left or right for left, right in ID_RE.findall(path.read_text(encoding="utf-8")))
        for stem, text in self.texts.items():
            with self.subTest(section=stem):
                self.assertNotIn("```", text)
                for phrase in ("合上书答两问", "自测与追问", "读完可以试着回答", "学完本章自检"):
                    self.assertNotIn(phrase, text)
                for href in re.findall(r"\]\(#([^)\s]+)\)", text):
                    self.assertIn(href, known_ids)

    def test_source_notes_identify_real_references_and_historical_limits(self):
        for stem, text in self.texts.items():
            with self.subTest(section=stem):
                self.assertIn("本次对照", text)
                self.assertIn("2026-11-28", text)
                self.assertNotIn("飞书原文不随仓库公开", text)
                self.assertIn("官方", text)
        self.assertIn("NIST SP 800-145", self.texts["14.1"])
        self.assertNotIn("backups/md/", self.texts["14.1"])
        self.assertIn("历史材料", self.texts["14.7"])


class CloudCalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = load_script()

    def test_ipv4_subnet_host_counts_and_special_prefixes(self):
        normal = self.demo.subnet_info("10.0.1.0/24")
        self.assertEqual((normal["network"], normal["broadcast"], normal["usable_hosts"]),
                         ("10.0.1.0", "10.0.1.255", 254))
        self.assertEqual(self.demo.subnet_info("10.0.0.0/31")["usable_hosts"], 2)
        self.assertEqual(self.demo.subnet_info("10.0.0.1/32")["usable_hosts"], 1)
        with self.assertRaises(ValueError):
            self.demo.subnet_info("10.0.1.1/24")

    def test_peering_rejects_overlap_and_does_not_gain_transitivity(self):
        self.assertFalse(self.demo.can_peer("10.0.0.0/16", "10.0.1.0/24"))
        self.assertTrue(self.demo.can_peer("10.0.0.0/24", "10.0.2.0/24"))
        graph = {"A": {"B"}, "B": {"A", "C"}, "C": {"B"}}
        self.assertTrue(self.demo.reachable(graph, "A", "B"))
        self.assertTrue(self.demo.reachable(graph, "B", "C"))
        self.assertFalse(self.demo.reachable(graph, "A", "C"))
        graph["A"].add("C")
        graph["C"].add("A")
        self.assertTrue(self.demo.reachable(graph, "A", "C"))

    def test_acl_filter_order_prevents_authorized_candidate_loss(self):
        question = "市场部的预算是多少"
        self.assertEqual(self.demo.acl_retrieve(question, {"员工"}, mode="pre"),
                         [("d1", "报销制度")])
        self.assertEqual(self.demo.acl_retrieve(question, {"员工"}, mode="post"), [])
        self.assertEqual(self.demo.acl_retrieve(question, {"财务"}, mode="post"),
                         [("d2", "部门预算")])
        self.assertEqual(self.demo.acl_retrieve("裁员名单", {"员工"}, top_k=3), [("d1", "报销制度")])
        with self.assertRaises(ValueError):
            self.demo.acl_retrieve(question, {"员工"}, mode="unknown")

    def test_replication_capacity_and_invalid_copy_count(self):
        self.assertEqual(self.demo.replicated_capacity("20", 3), Decimal("60"))
        with self.assertRaises(ValueError):
            self.demo.replicated_capacity("20", 0)

    def test_raid_capacity_and_raid10_failure_placement(self):
        expected = {"0": 4, "1": 1, "5": 3, "6": 2, "10": 2}
        for level, capacity in expected.items():
            with self.subTest(level=level):
                self.assertEqual(self.demo.raid_capacity(level), Decimal(capacity))
        self.assertTrue(self.demo.raid10_survives([0]))
        self.assertTrue(self.demo.raid10_survives([0, 2]))
        self.assertFalse(self.demo.raid10_survives([0, 1]))
        with self.assertRaises(ValueError):
            self.demo.raid_capacity("5", disks=1)
        self.assertEqual(self.demo.raid_capacity("1", disks=3), Decimal("1"))

    def test_pue_and_sla_downtime_use_consistent_periods(self):
        self.assertEqual(self.demo.pue("1200", "800"), Decimal("1.5"))
        self.assertEqual(self.demo.downtime_minutes("99.9"), Decimal("43.2"))
        self.assertEqual(self.demo.downtime_minutes("99.99"), Decimal("4.32"))
        self.assertEqual(self.demo.downtime_minutes("99.999"), Decimal("0.432"))
        with self.assertRaises(ValueError):
            self.demo.pue("700", "800")

    def test_availability_formulas_and_independence_boundary(self):
        self.assertEqual(self.demo.series_availability(["0.999", "0.999"]), Decimal("0.998001"))
        self.assertEqual(self.demo.parallel_availability("0.999", "0.999"), Decimal("0.999999"))
        with self.assertRaises(ValueError):
            self.demo.series_availability(["1.1"])

    def test_billing_example_and_break_even(self):
        result = self.demo.billing_example()
        self.assertEqual(result["cost_30_days"], Decimal("302.40"))
        self.assertEqual(result["cost_5_days"], Decimal("50.40"))
        self.assertEqual(result["break_even_hours"].quantize(Decimal("0.001")), Decimal("476.190"))
        self.assertEqual(result["break_even_days"].quantize(Decimal("0.001")), Decimal("19.841"))

    def test_recovery_metrics_and_targets(self):
        result = self.demo.recovery_metrics(datetime(2026, 1, 1, 1),
                                            datetime(2026, 1, 1, 10),
                                            datetime(2026, 1, 1, 12))
        self.assertEqual(result["actual_rpo_hours"], Decimal("9.0"))
        self.assertEqual(result["actual_rto_hours"], Decimal("2.0"))
        self.assertFalse(self.demo.meets_recovery_targets(result["actual_rpo_hours"],
                                                         result["actual_rto_hours"],
                                                         Decimal("1"), Decimal("2")))
        self.assertTrue(self.demo.meets_recovery_targets(Decimal("9"), Decimal("2"),
                                                        Decimal("9"), Decimal("2")))
        with self.assertRaises(ValueError):
            self.demo.recovery_metrics(datetime(2026, 1, 2), datetime(2026, 1, 1), datetime(2026, 1, 3))

    def test_pooling_saves_only_when_peaks_are_offset(self):
        offset = self.demo.pooled_peak([60, 40], [40, 60])
        self.assertEqual(offset["dedicated_capacity"], 120)
        self.assertEqual(offset["pooled_capacity"], 100)
        self.assertEqual(offset["saving"], Decimal("20"))
        self.assertEqual(offset["saving_percent"].quantize(Decimal("0.01")), Decimal("16.67"))
        simultaneous = self.demo.pooled_peak([60, 40], [60, 40])
        self.assertEqual(simultaneous["saving"], Decimal("0"))
        with self.assertRaises(ValueError):
            self.demo.pooled_peak([60], [40, 60])
        zero = self.demo.pooled_peak([0, 0], [0, 0])
        self.assertEqual(zero["saving"], Decimal(0))
        self.assertEqual(zero["saving_percent"], Decimal(0))

    def test_tco_line_items_reconcile_with_totals(self):
        self.assertEqual(sum(self.demo.TCO_ONPREM_BREAKDOWN["upfront"].values(), Decimal(0)),
                         self.demo.TCO_ONPREM["upfront"])
        self.assertEqual(sum(self.demo.TCO_ONPREM_BREAKDOWN["annual"].values(), Decimal(0)),
                         self.demo.TCO_ONPREM["annual"])
        self.assertEqual(sum(self.demo.TCO_CLOUD_BREAKDOWN["upfront"].values(), Decimal(0)),
                         self.demo.TCO_CLOUD["upfront"])
        self.assertEqual(sum(self.demo.TCO_CLOUD_BREAKDOWN["annual"].values(), Decimal(0)),
                         self.demo.TCO_CLOUD["annual"])

    def test_three_year_tco_and_sensitivity(self):
        self.assertEqual(self.demo.tco_onprem(), Decimal("1968000"))
        self.assertEqual(self.demo.tco_cloud(), Decimal("2590000"))
        self.assertEqual(self.demo.tco_cloud() - self.demo.tco_onprem(), Decimal("622000"))
        self.assertEqual(self.demo.cloud_annual_break_even().quantize(Decimal("1")), Decimal("592667"))
        self.assertEqual(self.demo.tco_cloud(annual=Decimal("640000")), Decimal("2110000"))
        self.assertEqual(self.demo.tco_cloud(annual=Decimal("960000")), Decimal("3070000"))

    def test_vxlan_headers_and_mtu_arithmetic(self):
        outer_headers = 14 + 20 + 8 + 8
        self.assertEqual(outer_headers, 50)
        inner_frame = 1500 + 14
        underlay_ip_packet = inner_frame + 8 + 8 + 20
        self.assertEqual(underlay_ip_packet, 1550)
        self.assertEqual(underlay_ip_packet + 14, 1564)
        self.assertEqual(2**24, 16_777_216)
        self.assertEqual(2**12 - 2, 4094)


class ProbeRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = load_script()

    def test_consecutive_failures_restart_then_verify(self):
        probe = self.demo.ProbeStateMachine()
        self.assertEqual(probe.observe(200, 0), [])
        self.assertEqual(probe.observe(500, 0), [])
        self.assertEqual(probe.observe(500, 60), ["摘除流量", "dry-run 重启", "发送告警"])
        self.assertEqual(probe.observe(200, 120), ["恢复流量"])
        self.assertEqual(probe.restarts, 1)
        self.assertFalse(probe.traffic_drained)

    def test_cooldown_restart_limit_and_escalation(self):
        probe = self.demo.ProbeStateMachine(max_restarts=2)
        probe.observe(500, 0)
        probe.observe(500, 1)
        self.assertEqual(probe.observe(500, 2), [])
        self.assertEqual(probe.observe(500, 3), ["冷却中，不重复重启"])
        self.assertEqual(probe.restarts, 1)
        probe.observe(200, 4)
        probe.observe(500, 61)
        self.assertEqual(probe.observe(500, 62), ["摘除流量", "dry-run 重启", "发送告警"])
        self.assertEqual(probe.observe(500, 63), [])
        self.assertEqual(probe.observe(500, 64), ["告警并人工介入"])
        self.assertEqual(probe.restarts, 2)

    def test_zero_restart_policy_escalates_without_action(self):
        probe = self.demo.ProbeStateMachine(failure_threshold=1, max_restarts=0)
        self.assertEqual(probe.observe(503, 0), ["告警并人工介入"])
        self.assertEqual(probe.restarts, 0)

    def test_script_runs_as_standalone_utf8_process(self):
        result = subprocess.run(
            [sys.executable, "-B", str(SCRIPT)], cwd=REPO,
            capture_output=True, text=True, encoding="utf-8", timeout=15,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for expected in ("可用主机 254", "普通员工问市场部预算", "302.40 元", "RPO=9.0 小时",
                         "云多 62.20 万元", "t=120 status=200：恢复流量"):
            self.assertIn(expected, result.stdout)
        self.assertNotIn("\ufffd", result.stdout)


if __name__ == "__main__":
    unittest.main()
