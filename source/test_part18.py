"""第18篇专项回归：标准库、合成资料、短时CPU/内存；不连接任何服务。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from decimal import Decimal
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest

SOURCE = Path(__file__).resolve().parent
SCRIPT = SOURCE / "code" / "18" / "case_lab.py"
SPEC = importlib.util.spec_from_file_location("part18_lab", SCRIPT)
lab = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = lab
SPEC.loader.exec_module(lab)


def reader(**changes):
    return replace(lab.Principal("T18", "U18", frozenset({"finance"}), 7,
        frozenset({"knowledge:read", "draft:write"}), frozenset({"C18"})), **changes)


def chunk(identifier="A", **changes):
    return replace(lab.Chunk(identifier, "T18", "v1", 7, frozenset({"finance"}),
        date(2026, 1, 1), date(2027, 1, 1), "合成制度条款"), **changes)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.now = date(2026, 11, 24)
        self.docs = {key: chunk(key) for key in "ABC"}

    def test_rrf_matches_independent_rational_arithmetic(self):
        ranked = lab.fuse(reader(), self.docs, [["A", "C", "B"], ["B", "A"]], self.now)
        self.assertEqual([key for key, _ in ranked], ["A", "B", "C"])
        scores = dict(ranked)
        # 独立通分，期望值不由待测函数生成。
        self.assertEqual(scores["A"], Fraction(123, 3782))
        self.assertEqual(scores["B"], Fraction(124, 3843))
        self.assertEqual(scores["C"], Fraction(1, 62))

    def test_hidden_expired_deleted_unknown_candidates_never_enter_packet(self):
        self.docs.update({"H": chunk("H", groups=frozenset({"board"})),
                          "O": chunk("O", until=self.now),
                          "D": chunk("D", deleted=True)})
        ranking = [["H", "O", "D", "unknown", "A", "A", "B"], ["B", "H", "A"]]
        ranked = lab.fuse(reader(), self.docs, ranking, self.now)
        self.assertEqual(ranked, [("A", Fraction(123, 3782)), ("B", Fraction(123, 3782))])
        packet = lab.evidence_packet(reader(), self.docs, ranking, self.now, {"A", "B"})
        self.assertEqual(packet["state"], "evidence_ready")
        self.assertEqual(packet["citations"], ["A@v1", "B@v1"])
        self.assertEqual(len(packet["extracts"]), 2)

    def test_acl_version_tenant_role_and_membership_fail_closed(self):
        for principal in (reader(tenant="other"), reader(policy_version=8),
                          reader(active=False), reader(groups=frozenset()),
                          reader(scopes=frozenset())):
            with self.subTest(principal=principal):
                self.assertEqual(lab.fuse(principal, self.docs, [["A"]], self.now), [])

    def test_effective_interval_includes_start_excludes_end(self):
        self.assertTrue(lab.readable(reader(), chunk(), date(2026, 1, 1)))
        self.assertFalse(lab.readable(reader(), chunk(), date(2025, 12, 31)))
        self.assertFalse(lab.readable(reader(), chunk(), date(2027, 1, 1)))

    def test_evidence_not_sufficient_even_when_one_document_hits(self):
        packet = lab.evidence_packet(reader(), self.docs, [["A", "C"]], self.now, {"A", "B"})
        self.assertEqual(packet["state"], "insufficient_evidence")
        self.assertEqual(packet["extracts"], [])
        self.assertEqual(packet["citations"], [])
        packet = lab.evidence_packet(reader(groups=frozenset()), self.docs,
                                     [["A"]], self.now, {"A", "B"})
        self.assertEqual(packet["state"], "no_evidence")
        # 不向用户暴露被权限挡住的条款ID。
        self.assertNotIn("missing", packet)

    def test_duplicate_within_one_route_does_not_inflate_score(self):
        self.assertEqual(lab.fuse(reader(), self.docs, [["A", "A", "B"]], self.now),
                         [("A", Fraction(1, 61)), ("B", Fraction(1, 62))])

    def test_invalid_limits_and_empty_required_set_are_rejected(self):
        for kwargs in ({"constant": 0}, {"top_k": 0}, {"top_k": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                lab.fuse(reader(), self.docs, [["A"]], self.now, **kwargs)
        with self.assertRaises(ValueError):
            lab.evidence_packet(reader(), self.docs, [["A"]], self.now, set())


class MetricsAndCostTests(unittest.TestCase):
    def test_macro_micro_and_hit_have_distinct_denominators(self):
        rows = [({"A", "B"}, ["A", "C", "D"]), ({"E"}, ["E"]),
                ({"F", "G", "H"}, ["F", "G", "X"]), (set(), [])]
        metrics = lab.retrieval_metrics(rows, 3)
        self.assertEqual(metrics, {"answerable": 3, "no_answer": 1,
            "hit": Fraction(1), "macro_recall": Fraction(13, 18),
            "micro_recall": Fraction(2, 3)})

    def test_no_answer_only_is_not_a_perfect_recall(self):
        self.assertEqual(lab.retrieval_metrics([(set(), [])], 3),
            {"answerable": 0, "no_answer": 1, "hit": None,
             "macro_recall": None, "micro_recall": None})

    def test_retrieval_deduplicates_document_ids(self):
        result = lab.retrieval_metrics([({"A", "B"}, ["A", "A", "A"])], 3)
        self.assertEqual(result["macro_recall"], Fraction(1, 2))
        with self.assertRaises(ValueError):
            lab.retrieval_metrics([], 0)

    def test_cost_uses_all_calls_including_reflection_and_failures(self):
        # 假设单价，不读厂商价格；独立按分数算出每请求与每日成本。
        expected = Fraction(5100 * 2 + 420 * 8, 1000000) + Fraction(3, 1000)
        actual = lab.request_cost([(300, 40), (2200, 300), (2600, 80)],
                                  Decimal("2"), Decimal("8"), Decimal("0.003"))
        self.assertEqual(actual, Decimal("0.01656"))
        self.assertEqual(Fraction(actual), expected)
        daily = actual * 1000 + Decimal("100") + Decimal("200")
        self.assertEqual(daily, Decimal("316.56"))
        self.assertEqual(daily / 800, Decimal("0.3957"))
        with self.assertRaises(ValueError):
            lab.request_cost([(-1, 40)], Decimal("2"), Decimal("8"))
        with self.assertRaises(ValueError):
            lab.request_cost([(1, 40)], Decimal("NaN"), Decimal("8"))

    def test_vector_storage_and_context_budget_are_independently_recomputed(self):
        self.assertEqual(lab.vector_bytes(100000, 1024, 4), 409600000)
        self.assertEqual(Fraction(lab.vector_bytes(100000, 1024, 4), 1024 ** 2), Fraction(3125, 8))
        self.assertEqual(lab.context_slots(8192, 1024, 512 + 128 + 2048, 512), 8)
        with self.assertRaises(ValueError):
            lab.context_slots(1024, 512, 1024, 128)


class IntentTests(unittest.TestCase):
    def setUp(self):
        self.value = {"intent": "consult", "confidence": 0.9,
                      "entities": ["城市甲", "M版"], "reason": "补贴咨询"}

    def test_valid_consult_low_confidence_and_transaction_are_separate(self):
        self.assertEqual(lab.route_intent(json.dumps(self.value))["state"], "ready")
        self.assertEqual(lab.route_intent(json.dumps(self.value | {"confidence": 0.6}))["state"], "clarify")
        for intent in ("transaction", "complaint"):
            self.assertEqual(lab.route_intent(json.dumps(self.value | {"intent": intent}))["state"], "human_review")

    def test_extreme_json_integer_is_invalid_without_crashing(self):
        raw = json.dumps(self.value | {"confidence": 10 ** 1000})
        self.assertEqual(lab.route_intent(raw)["state"], "invalid_result")

    def test_timeout_is_not_chat_and_malformed_results_are_not_routed(self):
        self.assertEqual(lab.route_intent(None), {"state": "service_error", "intent": None})
        for raw in ("bad", "[]", "{}", "null"):
            with self.subTest(raw=raw):
                self.assertEqual(lab.route_intent(raw)["state"], "invalid_result")
        for change in ({"confidence": True}, {"confidence": float("nan")},
                       {"confidence": 1.2}, {"entities": "城市甲"},
                       {"intent": "refund"}, {"reason": ""}, {"tenant": "other"}):
            with self.subTest(change=change):
                self.assertEqual(lab.route_intent(json.dumps(self.value | change))["state"], "invalid_result")


class IdempotencyTests(unittest.TestCase):
    def setUp(self):
        self.ledger = lab.DraftLedger()
        self.body = {"customer_id": "C18", "text": "仅供内部审核的合成草稿"}

    def test_lost_response_and_concurrent_retries_create_one_memory_record(self):
        def submit(_):
            return self.ledger.submit(reader(), "K18", self.body, approved=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(submit, range(12)))
        self.assertEqual(set(results), {"D-01"})
        self.assertEqual(self.ledger.count, 1)
        self.assertEqual(self.ledger.submit(reader(), "K18", dict(reversed(list(self.body.items()))), approved=True), "D-01")

    def test_changed_payload_conflicts_and_revocation_blocks_cached_result(self):
        self.ledger.submit(reader(), "K18", self.body, approved=True)
        with self.assertRaises(lab.Conflict):
            self.ledger.submit(reader(), "K18", self.body | {"text": "另一版"}, approved=True)
        with self.assertRaises(PermissionError):
            self.ledger.submit(reader(active=False), "K18", self.body, approved=True)
        self.assertEqual(self.ledger.count, 1)

    def test_approval_resource_scope_and_unknown_fields_are_checked(self):
        with self.assertRaises(PermissionError):
            self.ledger.submit(reader(), "K18", self.body)
        with self.assertRaises(PermissionError):
            self.ledger.submit(reader(customer_ids=frozenset()), "K18", self.body, approved=True)
        with self.assertRaises(PermissionError):
            self.ledger.submit(reader(scopes=frozenset({"knowledge:read"})), "K18", self.body, approved=True)
        with self.assertRaises(ValueError):
            self.ledger.submit(reader(), "K18", self.body | {"tenant": "other"}, approved=True)
        self.assertEqual(self.ledger.count, 0)

    def test_failure_before_commit_has_no_record_and_scopes_are_distinct(self):
        with self.assertRaises(RuntimeError):
            self.ledger.submit(reader(), "K18", self.body, approved=True, fail_before_commit=True)
        self.assertEqual(self.ledger.count, 0)
        self.assertEqual(self.ledger.submit(reader(), "K18", self.body, approved=True), "D-01")
        self.assertEqual(self.ledger.submit(reader(tenant="T19"), "K18", self.body, approved=True), "D-02")
        self.assertEqual(self.ledger.submit(reader(user="U19"), "K18", self.body, approved=True), "D-03")


class TextAndRuntimeTests(unittest.TestCase):
    def test_original_anchors_figures_and_utf8_are_preserved(self):
        baseline = [
            ("5ee4c87df1ac1089dd7fcbedd07b9e137e08b103010f938db416f62dd3b84b78", "6025e81767ebd811e01bdaa4c854fe092a545610a6928707f2a6aeca0e155c80"),
            ("63f6afa29bf770923dea469a28a8f8f0dc84da19160d63e470ad09b5109544e6", "57f4ff9e897612c8bf2f94651b273c079c9ad16f67d2d362d07187bddc7174f1"),
            ("e763c7f72ec1dd02c9215be0ead27fdc4c68d544b4b905bd204411d2adba386a", hashlib.sha256(b"").hexdigest()),
            ("f6f231fe4e64696d77190b53087dff0ab264f9847616394ab4b234a48c2d2e9d", hashlib.sha256(b"").hexdigest())]
        for i, (anchor_hash, figure_hash) in enumerate(baseline, 1):
            raw = (SOURCE / "md" / "18" / f"18.{i}.md").read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
            text = raw.decode("utf-8")
            self.assertNotIn("\ufffd", text)
            self.assertTrue(text.rstrip().endswith("---"))
            ids = sorted(a or b for a, b in re.findall(r"\{#([^}\s]+)\}|\bid=[\"']([^\"']+)[\"']", text))
            figures = re.findall(r"<figure>[\s\S]*?</figure>", text)
            self.assertEqual(hashlib.sha256("\n".join(ids).encode()).hexdigest(), anchor_hash)
            self.assertEqual(hashlib.sha256("\n".join(figures).encode()).hexdigest(), figure_hash)
            self.assertNotIn("售前技术宝典", text)

    def test_document_json_examples_parse_and_keep_failure_semantics(self):
        text = (SOURCE / "md" / "18" / "18.2.md").read_text(encoding="utf-8")
        classification, request, draft = [json.loads(body) for body in
            re.findall(r"```json\n([\s\S]*?)\n```", text)]
        self.assertEqual(lab.route_intent(json.dumps(classification)),
                         {"state": "ready", "intent": "consult"})
        self.assertIsNone(request["scrappage_eligible"])
        self.assertEqual(draft["request_id"], request["request_id"])
        self.assertEqual((draft["status"], draft["eligibility"], draft["delivery"]),
                         ("draft", "unconfirmed", "internal_review_only"))
        failure = json.loads(re.search(r'`(\{"request_id":"R18","status":"human_review"[^`]+\})`', text).group(1))
        self.assertIsNone(failure["amount_yuan"])
        self.assertEqual(failure["sources"], [])
        # 仅证明教材中的JSON契约自洽，不验证合成政策真实性。
        for path in (SCRIPT, Path(__file__).resolve()):
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
            self.assertNotIn("\ufffd", raw.decode("utf-8"))

    def test_standalone_cpu_memory_demo_finishes_without_services(self):
        result = subprocess.run([sys.executable, "-B", str(SCRIPT)], capture_output=True,
                                text=True, encoding="utf-8", timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["request_cost_yuan"], "0.01656")
        self.assertEqual(report["evidence"]["state"], "evidence_ready")
        self.assertEqual(report["insufficient"]["state"], "insufficient_evidence")
        self.assertGreater(report["peak_python_bytes"], 0)
        self.assertGreaterEqual(report["cpu_ms"], 0)
        self.assertEqual(report["vector_bytes"], 409600000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
