"""第十一篇增量回归：消息整批边界、异步取消、身份与审批、幂等参数。"""
from __future__ import annotations

import asyncio
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from test_part11 import load_script


class FinalBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = load_script("agent_loop.py")
        cls.protocol = load_script("protocol_retry.py")
        cls.workflow = load_script("workflow_memory.py")
        cls.rag = load_script("rag_demo.py")
        cls.security = load_script("security_demo.py")
        cls.mcp = load_script("mcp_local.py")
        cls.checkpoint = load_script("11.7_checkpoint_retry.py")

    def batch_messages(self):
        return [
            {"role": "assistant", "tool_calls": [
                self.agent.make_call("a", "search_notes", {"query": "住宿"}),
                self.agent.make_call("b", "search_notes", {"query": "发票"}),
            ]},
            {"role": "tool", "tool_call_id": "b", "content": "{}"},
            {"role": "tool", "tool_call_id": "a", "content": "{}"},
        ]

    def test_tool_batch_all_results_and_out_of_order(self):
        messages = self.batch_messages()
        self.protocol.validate_tool_messages(messages)
        for bad in (messages[:-1], messages + [messages[-1]],
                    messages[:1] + [{"role": "assistant", "content": "提前回答"}] + messages[1:]):
            with self.subTest(messages=bad), self.assertRaises(ValueError):
                self.protocol.validate_tool_messages(bad)

    def test_planner_cannot_rewrite_host_evidence(self):
        def planner(step, state):
            state["trace"].append({"id": "forged", "tool": "calculator", "ok": True})
            state["tool_calls_used"] = 99
            return {"role": "assistant", "content": "候选答复", "tool_calls": []}
        result = self.agent.run_agent("只检查状态隔离", planner=planner)
        self.assertEqual(result["trace"], [])
        self.assertEqual(result["tool_calls_used"], 0)

    def test_envelope_declares_every_used_tool(self):
        envelope = self.protocol.chat_envelope()
        declared = {tool["function"]["name"] for tool in envelope["tools"]}
        for message in envelope["messages"]:
            for call in message.get("tool_calls", []):
                self.assertIn(call["function"]["name"], declared)
        self.protocol.validate_tool_messages(envelope["messages"])

    def test_budget_rejects_entire_batch_without_dangling_messages(self):
        batch = self.batch_messages()[0]
        result = self.agent.run_agent("两个检索", planner=lambda *_: batch, max_tool_calls=1)
        self.assertEqual(result["status"], "tool_budget_reached")
        self.assertEqual(result["tool_calls_used"], 0)
        self.assertEqual(result["trace"], [])
        self.protocol.validate_tool_messages(result["messages"])
        completed_batch = self.agent.run_agent("两个检索", planner=lambda *_: batch,
                                               max_tool_calls=2, max_steps=1)
        self.assertEqual(completed_batch["tool_calls_used"], 2)
        self.protocol.validate_tool_messages(completed_batch["messages"])

    @staticmethod
    def sse(*events):
        return "".join("data: " + (event if isinstance(event, str) else json.dumps(event)) + "\n\n"
                       for event in events)

    def test_stream_transport_done_is_not_completion(self):
        content = {"choices": [{"index": 0, "delta": {"content": "600"}}]}
        for reason, expected in (("stop", True), ("length", False), ("content_filter", False)):
            stream = self.sse(content, {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]},
                              {"choices": [], "usage": {"completion_tokens": 2}}, "[DONE]")
            self.assertEqual(self.protocol.consume_complete_text_stream(stream),
                             ("600", {"completion_tokens": 2}, expected))
        self.assertFalse(self.protocol.consume_complete_text_stream(self.sse(content, "[DONE]"))[2])
        self.assertFalse(self.protocol.consume_complete_text_stream(self.sse(content))[2])

    def test_stream_tool_fragments_and_upstream_errors_not_executed(self):
        for event in ({"error": {"message": "failure"}},
                      {"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]},
                      {"choices": [{"index": 1, "delta": {"content": "other"}}]}):
            with self.subTest(event=event), self.assertRaises(ValueError):
                self.protocol.consume_complete_text_stream(self.sse(event, "[DONE]"))

    def test_no_attempt_count_before_budget_admits_operation(self):
        operation = self.protocol.FlakyRead(0)
        result = self.protocol.call_with_retry(operation, retries=2, clock=self.protocol.FakeClock(),
                                               deadline=0.01, per_call_timeout=0.1, read_only=True)
        self.assertEqual(result["attempts"], 0)
        self.assertEqual(operation.calls, 0)
        self.assertEqual(result["status"], "timeout_budget_exceeded")

    def test_async_shared_deadline_preserves_completed_and_cleans_pending(self):
        async def scenario():
            cancelled = asyncio.Event()

            async def fast():
                return "600"

            async def pending():
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

            result = await self.protocol.async_batch({"a": fast, "b": pending}, timeout=0.02)
            self.assertEqual(result["a"], {"ok": True, "result": "600"})
            self.assertEqual(result["b"], {"ok": False, "error": "deadline_exceeded"})
            self.assertTrue(cancelled.is_set())
            self.assertEqual(len(asyncio.all_tasks()), 1)
        asyncio.run(scenario())

    def test_compaction_keeps_whole_multi_call_transaction(self):
        messages = [{"role": "system", "content": "规则"}, {"role": "user", "content": "任务"}]
        messages += self.batch_messages()
        compacted, _ = self.workflow.compact_messages(messages, keep_recent=1)
        self.protocol.validate_tool_messages(compacted)
        self.assertEqual(compacted[-3:], messages[-3:])

    def test_compaction_does_not_duplicate_or_reorder_later_user_turn(self):
        messages = [{"role": "system", "content": "规则"}, {"role": "user", "content": "任务"}]
        messages += self.batch_messages()
        followup = {"role": "user", "content": "补充问题"}
        messages += [followup, {"role": "assistant", "content": "新答复"}]
        compacted, _ = self.workflow.compact_messages(messages, keep_recent=2)
        self.assertEqual(compacted[-2:], messages[-2:])
        self.assertEqual(sum(message == followup for message in compacted), 1)
        self.protocol.validate_tool_messages(compacted)

    def test_model_cannot_self_report_role(self):
        with self.assertRaises(ValueError):
            self.rag.retrieve_tool({"query": "补贴", "role": "manager"}, authenticated_role="employee")
        employee = self.rag.retrieve_tool({"query": "住宿 上限 补贴"}, authenticated_role="employee")
        self.assertNotIn("salary-private", {doc["id"] for doc in employee})
        manager = self.rag.retrieve_tool({"query": "补贴"}, authenticated_role="manager")
        self.assertEqual([doc["id"] for doc in manager], ["salary-private"])

    def initialize(self, server):
        server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "unsupported-demo-version", "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"}}})
        server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def test_mcp_notifications_and_argument_error_category(self):
        server = self.mcp.LocalMCPServer()
        self.assertIsNone(server.handle({"jsonrpc": "2.0", "method": "unknown/notification"}))
        self.initialize(server)
        for value in (1, "", "x" * 81):
            response = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                      "params": {"name": "divide", "arguments": {"expression": value}}})
            self.assertEqual(response["error"]["code"], -32602)
        response = server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                  "params": {"name": "divide", "arguments": {"expression": "1/0"}}})
        self.assertTrue(response["result"]["isError"])

    def test_approval_must_be_issued_and_bound_to_subject(self):
        gateway = self.security.Gateway()
        args = {"path": "notes/draft.md", "content": "草稿"}
        digest = self.security.action_digest("write_note", args)
        forged = self.security.Approval(digest, 100, "human-reviewer")
        self.assertFalse(gateway.call("employee", "write_note", args, now=1, approval=forged)["ok"])
        approval = gateway.approvals.issue("write_note", args, now=1, subject="alice")
        for candidate, subject in ((approval, "bob"), (replace(approval, expires_at=100), "alice")):
            self.assertFalse(gateway.call("employee", "write_note", args, now=2,
                                          approval=candidate, subject=subject)["ok"])
        self.assertTrue(gateway.call("employee", "write_note", args, now=2,
                                     approval=approval, subject="alice")["ok"])

    def test_new_approval_same_content_has_independent_consumption(self):
        gateway = self.security.Gateway()
        args = {"path": "notes/draft.md", "content": "草稿"}
        first = gateway.approvals.issue("write_note", args, now=1)
        self.assertTrue(gateway.call("employee", "write_note", args, now=2, approval=first)["ok"])
        second = gateway.approvals.issue("write_note", args, now=3)
        self.assertNotEqual(first.approval_id, second.approval_id)
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(len(first.digest), 64)
        self.assertTrue(gateway.call("employee", "write_note", args, now=4, approval=second)["ok"])

    def test_approval_does_not_override_resource_acl(self):
        gateway = self.security.Gateway()
        args = {"path": "notes/private.md", "content": "不应覆盖"}
        approval = gateway.approvals.issue("write_note", args, now=1)
        self.assertFalse(gateway.call("employee", "write_note", args, now=2, approval=approval)["ok"])
        self.assertEqual(gateway.workspace.files["notes/private.md"], "仅经理可读。")

    def test_operation_key_rejects_changed_payload(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.checkpoint.prepare(root)
            service = self.checkpoint._ticket_service
            self.assertEqual(service(root, "stable", "first"), 1)
            self.assertEqual(service(root, "stable", "first"), 1)
            with self.assertRaises(ValueError):
                service(root, "stable", "changed")
            self.assertEqual(self.checkpoint.snapshot(root)["tickets"], 1)


if __name__ == "__main__":
    unittest.main()
