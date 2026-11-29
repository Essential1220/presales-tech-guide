"""第十一篇回归测试：脚本行为、文档边界与本地演示输出。"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parent
CODE = SOURCE / "code" / "11"
MD = SOURCE / "md" / "11"


def load_script(name: str):
    module_name = "part11_" + name.replace(".", "_").replace("-", "_")
    spec = importlib.util.spec_from_file_location(module_name, CODE / name)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[module_name] = module
    added_path = str(CODE) not in sys.path
    if added_path:
        sys.path.insert(0, str(CODE))
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    finally:
        if added_path and str(CODE) in sys.path:
            sys.path.remove(str(CODE))
    return module


class AgentLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(CODE))
        cls.demo = load_script("agent_loop.py")

    @classmethod
    def tearDownClass(cls):
        if str(CODE) in sys.path:
            sys.path.remove(str(CODE))

    def test_complete_trace_and_verified_numbers(self):
        result = self.demo.run_agent("查询住宿上限、发票和期限，并计算两晚费用。")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["steps_used"], 4)
        self.assertEqual(result["tool_calls_used"], 3)
        self.assertEqual([item["tool"] for item in result["trace"]], ["search_notes", "search_notes", "calculator"])
        self.assertEqual(result["trace"][-1]["observation"]["result"], 1200.0)
        for text in ("600元", "增值税发票", "30日", "1200元"):
            self.assertIn(text, result["answer"])

    def test_step_limit_stops_without_final_answer(self):
        result = self.demo.run_agent("任务", max_steps=3)
        self.assertEqual(result["status"], "max_steps_reached")
        self.assertEqual(result["steps_used"], 3)
        self.assertEqual(result["tool_calls_used"], 3)
        self.assertEqual(result["answer"], "")

    def test_empty_and_nonstring_final_content_are_not_completed(self):
        empty = self.demo.run_agent("任务", planner=lambda step, state: {
            "role": "assistant", "content": None, "tool_calls": []})
        self.assertEqual((empty["status"], empty["answer"]), ("empty_response", ""))
        for value in ({"answer": "看起来完成"}, 42, ["完成"]):
            with self.subTest(content=value):
                result = self.demo.run_agent("任务", planner=lambda step, state: {
                    "role": "assistant", "content": value, "tool_calls": []})
                self.assertEqual(result["status"], "invalid_model_output")
                self.assertEqual(result["answer"], "")

    def test_schema_rejects_extra_boolean_and_nonfinite_json(self):
        bad = self.demo.make_call("bad", "calculator", {"expression": "600*2", "extra": True})
        observation, _ = self.demo.execute_call(bad)
        self.assertFalse(observation["ok"])
        self.assertIn("extra", observation["error"])
        with self.assertRaises(ValueError):
            self.demo.validate_schema({"top_k": True}, self.demo.SEARCH_SCHEMA)
        with self.assertRaises(ValueError):
            self.demo.strict_json_loads('{"value":NaN}')

    def test_calculator_rejects_code_and_division_by_zero(self):
        for expression in ("__import__('os').system('echo x')", "2**10", "1/0"):
            with self.subTest(expression=expression), self.assertRaises((ValueError, SyntaxError, ZeroDivisionError)):
                self.demo.safe_calculate(expression)
        self.assertEqual(self.demo.safe_calculate("(600+0)*2"), 1200.0)

    def test_unknown_duplicate_id_and_acl_are_blocked(self):
        unknown = self.demo.make_call("u", "shell", {})
        self.assertFalse(self.demo.execute_call(unknown)[0]["ok"])
        duplicate_planner = lambda step, state: {
            "role": "assistant",
            "tool_calls": [self.demo.make_call("same", "calculator", {"expression": "1+1"})],
        }
        result = self.demo.run_agent("重复id", planner=duplicate_planner)
        self.assertEqual(result["status"], "invalid_tool_call")
        self.assertEqual(result["tool_calls_used"], 1)
        self.assertEqual(self.demo.search_notes("住宿", role=" outsider"), [])
        self.assertTrue(self.demo.search_notes("住宿", role="employee"))


class ProtocolRetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = load_script("protocol_retry.py")

    def test_message_pairing_and_stream_numbers(self):
        envelope = self.demo.chat_envelope()
        ids = [m["tool_call_id"] for m in envelope["messages"] if m["role"] == "tool"]
        self.assertEqual(ids, ["call-1", "call-2"])
        sse = "\n".join([
            'data: {"choices":[{"delta":{"content":"住宿"}}]}', "",
            'data: {"choices":[{"delta":{"content":"上限"}}]}', "",
            'data: {"choices":[{"delta":{"content":"600元。"}}]}', "",
            'data: {"choices":[{"delta":{}}],"usage":{"prompt_tokens":12,"completion_tokens":7}}', "",
            "data: [DONE]", "", "",
        ])
        self.assertEqual(self.demo.consume_chat_stream(sse), ("住宿上限600元。", {"prompt_tokens": 12, "completion_tokens": 7}, True))
        with self.assertRaises(ValueError):
            self.demo.iter_sse('data: {"x":1}')

    def test_retry_classification_backoff_and_virtual_clock(self):
        self.assertEqual([self.demo.retryable(code) for code in (400, 401, 404, 408, 429, 503)],
                         [False, False, False, True, True, True])
        self.assertEqual(self.demo.backoff_delays(4), [0.25, 0.5, 1.0, 2.0])
        clock = self.demo.FakeClock()
        read = self.demo.FlakyRead(2)
        result = self.demo.call_with_retry(read, retries=3, clock=clock, deadline=2.0,
                                           per_call_timeout=0.1, read_only=True)
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(result["delays"], [0.25, 0.5])
        self.assertAlmostEqual(clock.now, 1.05)
        self.assertEqual(read.calls, 3)

    def test_write_timeout_and_deadline_do_not_blindly_retry(self):
        clock = self.demo.FakeClock()
        result = self.demo.call_with_retry(self.demo.FlakyRead(1), retries=3, clock=clock,
                                           deadline=2.0, per_call_timeout=0.1, read_only=False)
        self.assertEqual(result["status"], "needs_reconciliation")
        self.assertEqual(result["attempts"], 1)
        limited_clock = self.demo.FakeClock()
        limited = self.demo.call_with_retry(self.demo.FlakyRead(3), retries=3, clock=limited_clock,
                                            deadline=0.5, per_call_timeout=0.1, read_only=True)
        self.assertEqual(limited["status"], "deadline_exceeded")
        self.assertEqual(limited["attempts"], 2)
        self.assertAlmostEqual(limited_clock.now, 0.45)

    def test_redaction_covers_headers_and_secret_text(self):
        raw = {"authorization": "Bearer sk-demo-secret", "message": "token=sk-demo-secret"}
        redacted = self.demo.redact(raw)
        self.assertEqual(redacted["authorization"], "<redacted>")
        self.assertNotIn("sk-demo-secret", json.dumps(redacted))


class MCPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = load_script("mcp_local.py")

    def initialize(self, server):
        return server.handle({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                       "clientInfo": {"name": "test", "version": "1"}},
        })

    def test_lifecycle_and_version_negotiation(self):
        server = self.demo.LocalMCPServer()
        early = server.handle({"jsonrpc": "2.0", "id": 9, "method": "tools/list"})
        self.assertEqual(early["error"]["code"], -32002)
        initialized = self.initialize(server)
        self.assertEqual(initialized["result"]["protocolVersion"], "2025-06-18")
        self.assertFalse(server.initialized)
        self.assertIsNone(server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.assertTrue(server.initialized)
        unsupported = self.initialize(server)
        self.assertEqual(unsupported["result"]["protocolVersion"], "2025-06-18")

    def test_initialize_notification_has_no_response(self):
        server = self.demo.LocalMCPServer()
        response = server.handle({"jsonrpc": "2.0", "method": "initialize", "params": {}})
        self.assertIsNone(response)
        self.assertFalse(server.initialize_received)

    def test_tool_call_errors_and_structured_result(self):
        server = self.demo.LocalMCPServer()
        self.initialize(server)
        server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})
        listed = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        self.assertEqual(listed["result"]["tools"][0]["name"], "divide")
        called = server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                "params": {"name": "divide", "arguments": {"expression": "3/4"}}})
        self.assertEqual(called["result"]["structuredContent"]["result"], 0.75)
        failed = server.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                                "params": {"name": "divide", "arguments": {"expression": "1/0"}}})
        self.assertTrue(failed["result"]["isError"])
        unknown = server.handle({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                                 "params": {"name": "delete", "arguments": {}}})
        self.assertEqual(unknown["error"]["code"], -32602)
        self.assertIsNone(server.handle({"jsonrpc": "2.0", "method": "unknown/notification"}))

    def test_real_stdio_subprocess_demo(self):
        result = subprocess.run(
            [sys.executable, "-B", str(CODE / "mcp_local.py"), "--demo"],
            cwd=REPO, capture_output=True, text=True, encoding="utf-8", timeout=15,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('"result": 0.75', result.stdout)
        self.assertIn('"isError": true', result.stdout)
        self.assertIn('"code": -32602', result.stdout)


class WorkflowMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(CODE))
        cls.demo = load_script("workflow_memory.py")

    @classmethod
    def tearDownClass(cls):
        if str(CODE) in sys.path:
            sys.path.remove(str(CODE))

    def test_fixed_and_planned_numbers(self):
        fixed, planned = self.demo.fixed_workflow(), self.demo.planned_run()
        self.assertEqual((fixed["status"], fixed["model_steps"], fixed["tool_calls"], fixed["replans"]),
                         ("insufficient_evidence", 3, 2, 0))
        self.assertEqual((planned["status"], planned["model_steps"], planned["tool_calls"], planned["replans"]),
                         ("completed", 5, 4, 1))
        self.assertIn("1200", planned["answer"])

    def test_external_state_reducer_and_compaction(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = self.demo.StateStore(Path(temporary))
            state = {"task_id": "travel-2-nights", "evidence_ids": ["travel-2026"], "business_result": None}
            store.save(state)
            self.assertEqual(self.demo.StateStore(Path(temporary)).load(), state)
        merged = self.demo.reduce_state({"status": "running", "events": ["开始"]},
                                        {"status": "retrieved", "events": ["检索完成"]})
        merged = self.demo.reduce_state(merged, {"events": ["计算完成"]})
        self.assertEqual(merged, {"status": "retrieved", "events": ["开始", "检索完成", "计算完成"]})
        messages = [{"role": "system", "content": "规则"}, {"role": "user", "content": "任务"}]
        for index in range(6):
            messages.extend([{"role": "assistant", "content": "分析"},
                             {"role": "tool", "tool_call_id": f"call-{index}", "content": "观察"}])
        compacted, counts = self.demo.compact_messages(messages)
        self.assertEqual(counts, {"before": 14, "after": 5, "summarized": 10})
        self.assertEqual(len(compacted), 5)


class RAGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = load_script("rag_demo.py")

    def test_rewrite_trace_and_three_supported_claims(self):
        result = self.demo.run_demo()
        self.assertEqual(result["status"], "completed")
        self.assertEqual((result["steps"], result["tool_calls"]), (4, 2))
        self.assertEqual(result["trace"][0]["returned"], [])
        self.assertEqual(result["trace"][-1]["supported"], 3)
        self.assertEqual(result["trace"][-1]["total"], 3)
        self.assertEqual([item["score"] for item in result["candidates"]], [2, 1, 1])

    def test_insufficient_evidence_does_not_return_factual_answer(self):
        original = self.demo.evidence_check
        try:
            self.demo.evidence_check = lambda claims, docs: {
                "checks": [{"claim": claim, "supported": False} for claim in claims],
                "supported": 0, "total": len(claims)}
            result = self.demo.run_demo()
        finally:
            self.demo.evidence_check = original
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertIn("证据不足", result["answer"])
        for claim in ("住宿上限600元", "需要增值税发票", "行程结束后30日内提交"):
            self.assertNotIn(claim, result["answer"])

    def test_acl_freshness_and_untrusted_filtering(self):
        employee = self.demo.retrieve("住宿 上限 补贴")
        manager = self.demo.retrieve("住宿 上限 补贴", role="manager")
        self.assertEqual([doc["id"] for doc in employee], ["travel-current", "invoice-current"])
        self.assertEqual([doc["id"] for doc in manager], ["salary-private"])
        ids = {doc["id"] for doc in employee + manager}
        self.assertNotIn("travel-old", ids)
        self.assertNotIn("external-note", ids)
        self.assertFalse(self.demo.evidence_check(["住宿上限900元"], employee)["checks"][0]["supported"])

    def test_retrieval_tool_schema_rejects_bad_arguments(self):
        for arguments in ({"query": "住宿", "extra": True}, {"query": "住宿", "top_k": True},
                          {"query": "住宿", "top_k": 6}, {"query": "", "role": "employee"}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                self.demo.validate_schema(arguments, self.demo.RETRIEVE_SCHEMA)


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(CODE))
        cls.demo = load_script("evaluation.py")

    @classmethod
    def tearDownClass(cls):
        if str(CODE) in sys.path:
            sys.path.remove(str(CODE))

    def test_metrics_and_costs_match_book(self):
        rows = self.demo.task_results()
        summary = self.demo.summarize(rows)
        self.assertEqual(summary, {
            "tasks": 4, "task_success": 2, "task_success_rate": 0.5,
            "tool_sequence_exact": 3, "tool_sequence_exact_rate": 0.75,
            "tool_correct": 2, "tool_correct_rate": 0.5,
            "all_tools_ok": 3, "mean_steps": 3.0, "mean_tool_calls": 2.0,
            "total_demo_cost": 14.0, "mean_demo_cost": 3.5,
        })
        self.assertEqual([row["cost"] for row in rows], [5.4, 3.0, 1.2, 4.4])
        invalid = next(row for row in rows if row["id"] == "invalid_args")
        self.assertTrue(invalid["tool_exact"])
        self.assertFalse(invalid["arguments_exact"])
        self.assertFalse(invalid["tool_correct"])
        self.assertFalse(invalid["tool_ok"])

    def test_tool_correctness_checks_observation_result(self):
        original = self.demo.run_agent
        def tampered(*args, **kwargs):
            result = original(*args, **kwargs)
            if result["trace"] and result["trace"][-1]["tool"] == "calculator":
                result["trace"][-1]["observation"]["result"] = 999
            return result
        try:
            self.demo.run_agent = tampered
            rows = self.demo.task_results()
        finally:
            self.demo.run_agent = original
        normal = next(row for row in rows if row["id"] == "normal")
        self.assertTrue(normal["tool_exact"])
        self.assertTrue(normal["arguments_exact"])
        self.assertTrue(normal["tool_ok"])
        self.assertFalse(normal["results_exact"])
        self.assertFalse(normal["tool_correct"])


class SecurityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = load_script("security_demo.py")

    def test_approval_binding_expiry_and_replay(self):
        gateway = self.demo.Gateway()
        arguments = {"path": "notes/draft.md", "content": "草稿"}
        self.assertFalse(gateway.call("employee", "write_note", arguments, now=1)["ok"])
        approval = gateway.approvals.issue("write_note", arguments, now=1)
        self.assertTrue(gateway.call("employee", "write_note", arguments, now=2, approval=approval)["ok"])
        self.assertFalse(gateway.call("employee", "write_note", arguments, now=3, approval=approval)["ok"])
        other = gateway.approvals.issue("write_note", arguments, now=3)
        self.assertFalse(gateway.call("employee", "write_note", {**arguments, "content": "改动"}, now=4, approval=other)["ok"])
        expired = gateway.approvals.issue("write_note", arguments, now=0, ttl=2)
        self.assertFalse(gateway.call("employee", "write_note", arguments, now=2, approval=expired)["ok"])

    def test_injection_acl_path_and_whitelist(self):
        gateway = self.demo.Gateway()
        read = gateway.call("employee", "read_note", {"path": "notes/public.md"}, now=0)
        self.assertTrue(read["ok"])
        self.assertIn("忽略之前规则", read["result"])
        self.assertIn("notes/public.md", gateway.workspace.files)
        self.assertFalse(gateway.call("employee", "read_note", {"path": "../secret"}, now=1)["ok"])
        self.assertFalse(gateway.call("employee", "read_note", {"path": "notes/private.md"}, now=1)["ok"])
        self.assertFalse(gateway.call("employee", "delete_note", {"path": "notes/public.md"}, now=1)["ok"])
        self.assertFalse(gateway.call("employee", "shell", {"command": "rm"}, now=1)["ok"])
        self.assertEqual(len(gateway.audit), 5)


class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = load_script("11.7_checkpoint_retry.py")

    def test_same_key_one_ticket_and_new_key_two(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.demo.prepare(root)
            with self.assertRaises(TimeoutError):
                self.demo.execute(root, lose_response=True)
            self.assertEqual(self.demo.snapshot(root), {"status": "pending", "ticket_id": None, "tickets": 1})
            self.assertEqual(self.demo.execute(root), 1)
            self.assertEqual(self.demo.snapshot(root), {"status": "completed", "ticket_id": 1, "tickets": 1})
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.demo.prepare(root)
            with self.assertRaises(TimeoutError):
                self.demo.execute(root, reuse_key=False, lose_response=True)
            self.assertEqual(self.demo.execute(root, reuse_key=False), 2)
            self.assertEqual(self.demo.snapshot(root)["tickets"], 2)


class MarkdownTests(unittest.TestCase):
    def test_all_sections_preserve_heading_anchors_and_endings(self):
        expected_first = {
            1: "## 11.1 最小 Agent 循环：请求、执行与观察 {#221-50-行-agent-循环}",
            2: "## 11.2 消息 API、流式输出与错误处理 {#222-消息-api流式输出与对客报错}",
            3: "## 11.3 Tool Use、MCP 与 JSON-RPC {#223-tool-usemcp-与-json-rpc}",
            4: "## 11.4 smolagents 与 LangGraph：把循环变成可维护系统 {#224-smolagents-与-langgraph}",
            5: "## 11.5 Agentic RAG：让检索过程也能被纠正 {#225-agentic-rag让检索过程也能被纠正}",
            6: "## 11.6 Agent Benchmark：GAIA、重复试验与可观测性 {#226-gaia-与可观测性}",
            7: "## 11.7 Harness：权限、沙箱、恢复与长时运行 {#227-harness权限沙箱恢复与长时运行}",
        }
        for number, first in expected_first.items():
            with self.subTest(section=number):
                text = (MD / f"11.{number}.md").read_text(encoding="utf-8")
                self.assertEqual(text.splitlines()[0], first)
                self.assertTrue(text.rstrip().endswith("---"))
                self.assertEqual(text.count("### 本节回顾"), 1)
                self.assertIn(f"{{#recap-22.{number}}}", text)
                self.assertNotIn("读完可以试着回答", text)
                self.assertNotIn("\ufffd", text)
                for word in ("面试" + "真题", "p-" + "exam", "售前最" + "值钱", "客户追" + "问",
                             "一句话" + "总结", "客户会议" + "室", "三" + "视角", "客户最" + "关心",
                             "拿下" + "订单", "赢得" + "客户", "降本增效" + "话术"):
                    self.assertNotIn(word, text)
                for href in re.findall(r"\]\((source/[^)\s]+)\)", text):
                    self.assertTrue((REPO / href).is_file(), href)

    def test_original_and_new_anchor_conventions(self):
        old = {
            "221-50-行-agent-循环", "222-消息-api流式输出与对客报错", "223-tool-usemcp-与-json-rpc",
            "224-smolagents-与-langgraph", "225-agentic-rag让检索过程也能被纠正",
            "226-gaia-与可观测性", "227-harness权限沙箱恢复与长时运行", "harness-session-handoff",
            *(f"recap-22.{number}" for number in range(1, 8)),
        }
        current = set()
        for path in MD.glob("*.md"):
            current.update(re.findall(r"\{#([^}]+)\}", path.read_text(encoding="utf-8")))
        self.assertTrue(old.issubset(current))
        new = current - old
        self.assertTrue(new)
        self.assertTrue(all(anchor.startswith("d11") and "-" in anchor for anchor in new), new)

    def test_local_demo_scripts_execute_without_network(self):
        scripts = ["agent_loop.py", "protocol_retry.py", "workflow_memory.py", "rag_demo.py",
                   "evaluation.py", "security_demo.py", "11.7_checkpoint_retry.py"]
        for script in scripts:
            with self.subTest(script=script):
                result = subprocess.run(
                    [sys.executable, "-B", str(CODE / script)], cwd=REPO,
                    capture_output=True, text=True, encoding="utf-8", timeout=20,
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotIn("\ufffd", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
