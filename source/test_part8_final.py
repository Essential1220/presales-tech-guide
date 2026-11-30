"""第八篇最终专项回归：协议契约、失败边界、数值独立核验；不调用真实 API。"""
import ast
from decimal import Decimal
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parent
CODE = SOURCE / "code" / "8"
MD = SOURCE / "md" / "8"


def load(name):
    spec = importlib.util.spec_from_file_location("final_" + name.replace(".", "_"), CODE / name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


protocol = load("8.4_protocol_demo.py")
orch = load("8.7_orchestrator_demo.py")
context = load("8.10_context_demo.py")
state = load("8.3_state_machine_demo.py")
trace = load("8.1_trace_demo.py")
dispatch = load("8.9_tool_dispatch_demo.py")
multi = load("8.6_multi_agent_demo.py")
evaluation = load("8.10_eval_demo.py")


class ProtocolTests(unittest.TestCase):
    def test_modern_metadata_is_inside_params(self):
        request = protocol.current_tool_call()
        self.assertNotIn("_meta", request)
        meta = request["params"]["_meta"]
        self.assertEqual(meta["io.modelcontextprotocol/protocolVersion"], "2026-07-28")
        self.assertEqual(meta["io.modelcontextprotocol/clientCapabilities"], {})

    def test_documented_request_matches_script(self):
        text = (MD / "8.4.md").read_text(encoding="utf-8")
        requests = [json.loads(block) for block in re.findall(r"```json\n(.*?)\n```", text, re.S)]
        request = next(item for item in requests if item.get("method") == "tools/call")
        self.assertEqual(request, protocol.current_tool_call())

    def test_pairing_rejects_missing_duplicate_and_foreign_results(self):
        calls = [{"call_id": "a"}, {"call_id": "b"}]
        self.assertEqual(protocol.pair_results(calls, [{"call_id": "b"}, {"call_id": "a"}]), calls)
        for results in ([{"call_id": "a"}], [{"call_id": "a"}, {"call_id": "a"}],
                        [{"call_id": "a"}, {"call_id": "c"}]):
            with self.subTest(results=results), self.assertRaises(ValueError):
                protocol.pair_results(calls, results)


class OrchestratorBoundaryTests(unittest.TestCase):
    def test_no_retry_permission_means_one_attempt(self):
        result = orch.Orchestrator(max_rounds=10, max_retries=0).run()
        self.assertEqual(result["终止状态"], "worker_failed")
        self.assertEqual(result["各子任务尝试次数"]["A"], 1)

    def test_repeated_transient_failure_is_bounded(self):
        def failing(task_id, attempt, failure_state):
            return {"ok": False, "error": "temporary_failure", "retryable": True}
        with patch.object(orch, "run_worker", failing):
            result = orch.Orchestrator(max_rounds=20, max_retries=1).run()
        self.assertEqual(result["终止状态"], "worker_failed")
        self.assertEqual(max(result["各子任务尝试次数"].values()), 2)

    def test_nonretryable_failure_during_retry_stops(self):
        def worker(task_id, attempt, failure_state):
            if task_id == "B":
                return {"ok": True, "task_id": "B", "result": "交付正常"}
            return {"ok": False, "error": "temporary_failure" if attempt == 1 else "forbidden",
                    "retryable": attempt == 1}
        with patch.object(orch, "run_worker", worker):
            result = orch.Orchestrator(max_rounds=20).run()
        self.assertEqual(result["停止原因"], "non_retryable_worker_failure")
        self.assertEqual(result["各子任务尝试次数"], {"A": 2, "B": 1})

    def test_successful_worker_is_not_replayed(self):
        result = orch.Orchestrator().run()
        self.assertEqual(result["终止状态"], "completed")
        self.assertEqual(result["各子任务尝试次数"], {"A": 2, "B": 1})
        self.assertEqual(result["轮次"], 3)

    def test_invalid_limits(self):
        for value in (True, 1.5, 0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                orch.Orchestrator(max_rounds=value)


class EvidenceTests(unittest.TestCase):
    def test_trace_rejects_missing_or_incompatible_price_evidence(self):
        for changes in ({"currency": "USD"}, {"source": ""}, {"price": math.nan},
                        {"price": True}, {"price": 10 ** 400}, {"product_id": "B-100"}):
            with self.subTest(changes=changes), patch.object(
                    trace, "read_product", return_value={"ok": True, "data": dict(trace.PRODUCT, **changes)}):
                events, memory = trace.agent_trace()
                self.assertEqual(events[-1]["status"], "validation_failed")
                self.assertEqual(memory["facts"], [])
                self.assertEqual(sum("tool" in event for event in events), 1)

    def test_trace_uses_observed_price_not_constant(self):
        observed = dict(trace.PRODUCT, price=1500)
        with patch.object(trace, "read_product", return_value={"ok": True, "data": observed}):
            events, memory = trace.agent_trace()
        self.assertEqual(memory["facts"][0]["price"], 1500)
        self.assertEqual(events[-1]["status"], "completed")
        self.assertIn("差额 500 元", events[-1]["answer"])

    def test_state_does_not_accept_wrong_or_sourceless_facts(self):
        for observation in ({"ok": True, "fact": "住宿上限", "value": 999, "source": ""},
                            {"ok": False, "error": "forbidden"}):
            with self.subTest(observation=observation), patch.object(state, "search_policy", return_value=observation):
                result = state.BoundedAgent().run()
                self.assertNotEqual(result["终止状态"], "completed")
                self.assertEqual(result["工具调用"], 1)
                self.assertEqual(result["最终记忆"]["facts"], {})

    def test_missing_search_evidence_stops_without_loop(self):
        with patch.object(state, "search_policy", return_value={"ok": True, "fact": None, "value": None,
                                                               "source": "内置差旅制度"}):
            result = state.BoundedAgent(max_rounds=20).run()
        self.assertEqual(result["终止状态"], "needs_information")
        self.assertEqual(result["工具调用"], 1)

    def test_memory_valid_interval_is_half_open(self):
        self.assertEqual(context.retrieve_memory(("住宿",), "tenant-a", today=0), [])
        self.assertNotIn("policy-old", [r.key for r in context.retrieve_memory(("住宿",), "tenant-a", today=5)])
        self.assertEqual(context.retrieve_memory(("住宿",), "tenant-a", today=20), [])

    def test_budget_rejects_negative_sizes_and_duplicate_ids(self):
        for items in ([context.ContextItem("x", "日志", "", -1)],
                      [context.CONTEXT_ITEMS[0], context.CONTEXT_ITEMS[0]]):
            with self.subTest(items=items), self.assertRaises(ValueError):
                context.pack_context(items, 400)


class DispatcherBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.host = dispatch.ToolDispatcher()
        self.principal = {"tenant": "tenant-a", "scopes": {"orders:read", "tickets:write"}}
        self.call = {"call_id": "write", "name": "create_ticket", "arguments": {"order_id": "A-100", "title": "发票"},
                     "idempotency_key": "operation-1"}

    def approved(self, call):
        return self.host.dispatch(call, self.principal, approved=True,
                                  approval_digest=dispatch.make_approval_digest(call, self.principal))

    def test_approval_binds_normalized_json_arguments(self):
        approval = dispatch.make_approval_digest(self.call, self.principal)
        encoded = dict(self.call, arguments=json.dumps(self.call["arguments"], ensure_ascii=False))
        result = self.host.dispatch(encoded, self.principal, approved=True, approval_digest=approval)
        self.assertEqual(result["status"], "success")

    def test_result_mutation_cannot_poison_idempotency_receipt(self):
        self.approved(self.call)
        replay = self.approved(dict(self.call, call_id="second"))
        replay["result"]["ticket_id"] = "forged"
        self.assertEqual(self.approved(dict(self.call, call_id="third"))["result"]["ticket_id"], "T-1")

    def test_unknown_tool_name_type_is_safe_error(self):
        result = self.host.dispatch({"call_id": "x", "name": [], "arguments": {}}, self.principal)
        self.assertEqual(result["error"]["code"], "invalid_call")
        self.assertEqual(self.host.execution_log, [])

    def test_timeout_is_unknown_not_automatically_retried_for_write(self):
        call = dict(self.call, arguments={"order_id": "A-300", "title": "超时"})
        result = self.approved(call)
        self.assertEqual(result["attempts"], 1)
        self.assertTrue(result["side_effect_unknown"])

    def test_conflicting_idempotency_payload_and_changed_approval(self):
        self.approved(self.call)
        changed = dict(self.call, arguments={"order_id": "A-100", "title": "已变更"})
        result = self.host.dispatch(changed, self.principal, approved=True,
                                    approval_digest=dispatch.make_approval_digest(self.call, self.principal))
        self.assertEqual(result["error"]["code"], "approval_invalid")
        self.assertEqual(self.approved(changed)["error"]["code"], "idempotency_conflict")
        self.assertEqual(len(self.host.tickets), 1)


class IndependentArithmeticTests(unittest.TestCase):
    def test_adapter_and_parallel_numbers(self):
        self.assertAlmostEqual(protocol.adaptation_account(3, 10)["减少比例"], float(Decimal(17) / 30), places=4)
        result = multi.parallel_arithmetic([6, 6, 6, 6], 2)
        self.assertEqual((result["串行_秒"], result["理想并行_秒"], result["加速倍数"]), (24, 8, 3))
        self.assertEqual(multi.parallel_arithmetic([6] * 4, 18)["缩短_秒"], 0)

    def test_parallel_zero_and_nonfinite_input(self):
        self.assertIsNone(multi.parallel_arithmetic([0], 0)["加速倍数"])
        for value in (math.nan, math.inf, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                multi.parallel_arithmetic([value], 0)

    def test_costs_independently_use_decimal(self):
        expected_inputs = {1: 600, 2: 1400, 4: 3600, 8: 10400}
        expected_costs = {1: Decimal("0.0020"), 2: Decimal("0.0044"), 4: Decimal("0.0104"), 8: Decimal("0.0272")}
        for n in expected_inputs:
            inputs = 400 * n + 200 * n * (n + 1) // 2
            cost = (Decimal(inputs) * 2 + Decimal(n * 100) * 8) / 1_000_000
            self.assertEqual(cost, expected_costs[n])
            actual = evaluation.token_growth(400, 200, 100, n, 2, 8)
            self.assertEqual(actual["累计输入Token"], expected_inputs[n])
            self.assertEqual(Decimal(str(actual["累计成本元"])), cost)
        self.assertEqual(expected_costs[4] / expected_costs[1], Decimal("5.2"))

    def test_metrics_independently_use_decimal(self):
        result = evaluation.evaluate(evaluation.TASKS)
        self.assertEqual(result["端到端合格率"], 3 / 5)
        self.assertEqual(Decimal(str(result["总成本元"])), sum(map(Decimal, (".012", ".018", ".016", ".022", ".015"))))
        self.assertEqual(result["平均延迟秒"], float(Decimal("7.9") / 5))
        self.assertEqual(result["平均步数"], 14 / 5)


class ContentAndCliTests(unittest.TestCase):
    def test_utf8_anchors_figures_and_ending(self):
        identifiers = []
        for n in range(1, 12):
            raw = (MD / f"8.{n}.md").read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
            text = raw.decode("utf-8")
            self.assertTrue(text.rstrip().endswith("---"))
            self.assertNotRegex(text, r"\{#[^}\n]+\]")
            self.assertNotIn("\ufffd", text)
            identifiers += re.findall(r"\{#([^}\s]+)\}|\bid=\"([^\"]+)\"", text)
            self.assertNotRegex(text, r"自测与追问|读完可以试着回答|本地未找到|三个外部工作目录")
        ids = [a or b for a, b in identifiers]
        self.assertEqual(len(ids), len(set(ids)))

    def test_old_headings_and_anchor_manifest_are_preserved(self):
        # 只读取旧测试的静态兼容性清单，不执行、更不修改其中旧协议断言。
        tree = ast.parse((SOURCE / "test_part8.py").read_text(encoding="utf-8"))
        manifest = {}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in ("FIRST_LINES", "ORIGINAL_IDS"):
                        manifest[target.id] = ast.literal_eval(node.value)
        for number, first in manifest["FIRST_LINES"].items():
            text = (MD / f"8.{number}.md").read_text(encoding="utf-8")
            self.assertEqual(text.splitlines()[0], first)
            ids = {a or b for a, b in re.findall(r"\{#([^}\s]+)\}|\bid=['\"]([^'\"]+)['\"]", text)}
            self.assertTrue(manifest["ORIGINAL_IDS"][number] <= ids)
        for number, image in ((1, "agent_work_cycle.png"), (3, "agent_work_cycle.png"),
                              (3, "react_diagram.png"), (7, "multi_agent_patterns.png")):
            self.assertIn(f'src="images/{image}"', (MD / f"8.{number}.md").read_text(encoding="utf-8"))
            self.assertTrue((SOURCE.parent / "images" / image).is_file())

    def test_protocol_claims_are_version_scoped(self):
        text = (MD / "8.4.md").read_text(encoding="utf-8")
        self.assertIn("2026-07-28/basic/versioning.mdx", text)
        self.assertIn("2025-06-18/basic/lifecycle.mdx", text)
        self.assertIn("TASK_STATE_INPUT_REQUIRED", text)
        self.assertIn("A2A-Version: 1.0", text)
        self.assertIn("resultType: \"input_required\"", text)
        self.assertNotIn("在 `params` 同级加入 `_meta`", text)

    def test_context_and_memory_quantities(self):
        self.assertEqual(sum(item.token_count for item in context.CONTEXT_ITEMS), 1470)
        packed = context.pack_context(context.CONTEXT_ITEMS, 400)
        self.assertEqual((packed["使用Token"], packed["剩余Token"]), (370, 30))
        self.assertEqual(packed["归档"], ["old-log", "stale-summary"])
        docs = context.retrieve_documents(("退款",), "tenant-a")
        self.assertEqual([doc["id"] for doc in docs], ["D1"])
        self.assertEqual(sum(doc["tokens"] for doc in docs), 300)
        memories = context.retrieve_memory(("住宿",), "tenant-a", today=10)
        self.assertEqual([record.key for record in memories], ["policy-current"])
        self.assertEqual(sum(record.token_count for record in memories), 50)

    def test_all_eight_scripts_exit_with_json_without_external_services(self):
        scripts = sorted(CODE.glob("*.py"))
        self.assertEqual(len(scripts), 8)
        for path in scripts:
            with self.subTest(script=path.name):
                result = subprocess.run([sys.executable, "-B", str(path)], cwd=SOURCE.parent,
                                        capture_output=True, encoding="utf-8", timeout=20,
                                        env=dict(os.environ, PYTHONIOENCODING="utf-8"))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIsInstance(json.loads(result.stdout), dict)


if __name__ == "__main__":
    unittest.main()
