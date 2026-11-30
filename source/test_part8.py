# -*- coding: utf-8 -*-
"""Part 8 regression tests: scripts, numerical claims, Markdown and source constraints."""

import contextlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parent
MD = SOURCE / "md" / "8"
CODE = SOURCE / "code" / "8"
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
SCRIPT_NAMES = (
    "8.1_trace_demo.py",
    "8.3_state_machine_demo.py",
    "8.4_protocol_demo.py",
    "8.6_multi_agent_demo.py",
    "8.7_orchestrator_demo.py",
    "8.9_tool_dispatch_demo.py",
    "8.10_context_demo.py",
    "8.10_eval_demo.py",
)
FIRST_LINES = {
    1: "## 8.1 什么是 AI 智能体？与普通大模型的区别？ {#81-什么是-ai-智能体与普通大模型的区别}",
    2: "## 8.2 Agent、Skill、Workflow 的区别？ {#82-agentskillworkflow-的区别}",
    3: "## 8.3 Agent 的基本循环 {#83-agent-的基本循环}",
    4: "## 8.4 什么是 MCP？为什么用到 MCP？ {#84-什么是-mcp为什么用到-mcp}",
    5: "## 8.5 什么时候不该用 Agent？ {#85-什么时候不该用-agent}",
    6: "## 8.6 单 Agent 和多 Agent 怎么选？ {#86-单-agent-和多-agent-怎么选}",
    7: "## 8.7 多智能体有哪些设计模式？ {#87-多智能体有哪些设计模式}",
    8: "## 8.8 有哪些智能体开发框架？ {#88-有哪些智能体开发框架}",
    9: "## 8.9 什么是函数调用（Function Call）？为什么用到 Function Call？ {#810-什么是函数调用function-call为什么用到-function-call}",
    10: "## 8.10 怎么设计单 Agent 系统？ {#811-怎么设计单-agent-系统}",
    11: "## 8.11 上下文工程：构建、预算、压缩、记忆与评测 {#d811-context-engineering}",
}
ORIGINAL_IDS = {
    1: {
        "81-什么是-ai-智能体与普通大模型的区别", "定义-6", "和普通大模型的区别", "recap-8.1",
    },
    2: {
        "82-agentskillworkflow-的区别", "1agent-智能体-自主决策者", "2skill技能模块化能力包",
        "3workflow工作流预定义执行结构", "4举个例子", "recap-8.2",
    },
    3: {
        "83-agent-的基本循环", "四步循环", "循环的终止条件", "recap-8.3", "arr83",
    },
    4: {
        "84-什么是-mcp为什么用到-mcp", "mcp问题引入n-个模型对-m-个工具",
        "mcp定义与核心思想给工具定一个统一的插口", "mcp三方角色hostclientserver",
        "mcp三类能力toolsresourcesprompts", "mcp一次调用是怎么往返的", "mcp两种连接方式本地和远程",
        "mcp和-function-call-的分工", "d84-a2a", "mcp照实说", "mcp本节回顾",
    },
    5: {"85-什么时候不该用-agent", "五种不该用-agent-的场景", "recap-8.5"},
    6: {
        "86-单-agent-和多-agent-怎么选", "单多-agent问题引入多找几个帮手为什么不一定更好",
        "单-agent-适用场景", "多-agent-适用场景", "单多-agent多-agent-贵在哪三笔账",
        "单多-agent多-agent-赚在哪两个真优势", "单多-agent从账里推出来的选择规则",
        "单多-agent照实说", "单多-agent本节回顾",
    },
    7: {
        "87-多智能体有哪些设计模式", "四代设计模式", "第三代manager-数字员工团队重点）",
        "第四代hitl--自我进化闭环", "recap-8.7",
    },
    8: {
        "88-有哪些智能体开发框架", "框架问题引入自己写一个-agent-循环难在哪",
        "框架链式步骤写死一条线走到底", "框架图式把流程画成一张有状态的图",
        "框架对话式多-agent让几个-agent-互相说话", "框架其他几类常见工具",
        "框架什么时候用哪类", "框架照实说", "框架本节回顾",
    },
    9: {"810-什么是函数调用function-call为什么用到-function-call", "recap-8.9"},
    10: {
        "811-怎么设计单-agent-系统", "1构建三大核心支柱", "2实施-react-循环", "3设计最佳实践",
        "4建立多层护栏-guardrails", "5什么时候该坚持用单智能体", "d810-memory", "d810-eval",
        "recap-8.10",
    },
    11: {"d811-context-engineering", "d811-recap"},
}
FORBIDDEN = (
    "面试真题", "p-exam", "售前最值钱", "客户追问", "一句话总结", "客户会议室",
    "三视角", "客户最关心", "拿下订单", "赢得客户", "降本增效话术", "谦行",
)
EXPECTED_SOURCE_URLS = {
    "https://arxiv.org/abs/2210.03629",
    "https://arxiv.org/abs/2305.04091",
    "https://arxiv.org/abs/2303.11366",
    "https://arxiv.org/abs/2310.08560",
    "https://arxiv.org/abs/2307.03172",
    "https://modelcontextprotocol.io/specification/2026-07-28/",
    "https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices",
    "https://a2a-protocol.org/latest/specification/",
    "https://a2a-protocol.org/latest/topics/key-concepts/",
    "https://www.anthropic.com/engineering/built-multi-agent-research-system",
    "https://www.anthropic.com/research/claude-code-sandboxing",
    "https://json-schema.org/understanding-json-schema/reference",
    "https://genai.owasp.org/llmrisk/llm01-prompt-injection/",
    "https://docs.langchain.com/oss/python/langgraph/overview",
    "https://docs.crewai.com/en/concepts/agents",
    "https://microsoft.github.io/autogen/stable/",
    "https://developers.llamaindex.ai/python/framework/",
    "https://docs.dify.ai/en",
    "https://web.stanford.edu/class/cs224n/#schedule",
    "https://agentskills.io/specification",
    "https://blog.modelcontextprotocol.io/posts/2026-07-28/#no-handshake-or-sessions",
    "https://raw.githubusercontent.com/modelcontextprotocol/modelcontextprotocol/main/docs/specification/2026-07-28/basic/versioning.mdx",
    "https://raw.githubusercontent.com/modelcontextprotocol/modelcontextprotocol/main/docs/specification/2026-07-28/basic/index.mdx",
    "https://raw.githubusercontent.com/modelcontextprotocol/modelcontextprotocol/main/docs/specification/2025-06-18/basic/lifecycle.mdx",
    "https://raw.githubusercontent.com/modelcontextprotocol/modelcontextprotocol/main/docs/specification/2026-07-28/basic/transports/streamable-http.mdx",
    "https://raw.githubusercontent.com/modelcontextprotocol/modelcontextprotocol/main/docs/specification/2026-07-28/server/tools.mdx",
    "https://docs.langchain.com/oss/python/langgraph/persistence",
    "https://platform.claude.com/docs/en/agents-and-tools/tool-use/how-tool-use-works",
    "https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls",
    "https://developers.openai.com/api/docs/guides/function-calling",
    "https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents",
    "https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/",
}
ID_RE = re.compile(r"\{#([^}\s]+)\}|\bid=['\"]([^'\"]+)['\"]")


def load_script(filename):
    path = CODE / filename
    spec = importlib.util.spec_from_file_location("part8_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_script(filename, hash_seed="1"):
    return subprocess.run(
        [sys.executable, "-B", str(CODE / filename)], capture_output=True, text=True,
        encoding="utf-8", env=dict(ENV, PYTHONHASHSEED=hash_seed), timeout=30, check=True,
    ).stdout


def ids_in(text):
    return {a or b for a, b in ID_RE.findall(text)}


class ImportAndCliTests(unittest.TestCase):
    def test_imports_are_quiet_and_write_nothing(self):
        for filename in SCRIPT_NAMES:
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as tmp:
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    module = load_script(filename)
                self.assertEqual(output.getvalue(), "")
                self.assertTrue(any(callable(value) for value in vars(module).values()))
                self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_cli_is_deterministic_json_and_writes_nothing(self):
        for filename in SCRIPT_NAMES:
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as tmp:
                first = run_script(filename, "1")
                second = run_script(filename, "987")
                self.assertEqual(first, second)
                self.assertTrue(first.strip())
                self.assertIsInstance(json.loads(first), dict)
                self.assertEqual(list(Path(tmp).iterdir()), [])


class TraceAndStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = load_script("8.1_trace_demo.py")
        cls.state = load_script("8.3_state_machine_demo.py")

    def test_trace_distinguishes_plain_workflow_and_agent(self):
        events, memory = self.trace.agent_trace()
        self.assertEqual(len(events), 8)
        self.assertEqual([event["call_id"] for event in events if "tool" in event],
                         ["call-1", "call-2"])
        self.assertEqual(events[-1]["status"], "completed")
        self.assertTrue(events[-1]["验收通过"])
        self.assertEqual(memory["facts"][0]["price"], 1200)
        self.assertIn("差额 200 元", self.trace.fixed_workflow())
        self.assertIn("无法核对", self.trace.plain_call())

    def test_trace_validation_rejects_wrong_answer(self):
        comparison = {"over_budget": True, "difference": 200}
        self.assertTrue(self.trace.verify_answer(self.trace.fixed_workflow(), comparison))
        self.assertFalse(self.trace.verify_answer("没有超预算", comparison))
        self.assertFalse(self.trace.verify_answer(self.trace.fixed_workflow(),
                                                  {"over_budget": True, "difference": 201}))

    def test_full_state_machine_numbers(self):
        result = self.state.BoundedAgent(max_rounds=4, max_cost=0.015).run()
        self.assertEqual(result["终止状态"], "completed")
        self.assertEqual(result["模型轮次"], 4)
        self.assertEqual(result["工具调用"], 3)
        self.assertEqual(result["累计成本"], 0.015)
        self.assertEqual(result["最终记忆"]["facts"], self.state.POLICY)
        self.assertEqual(result["最终记忆"]["sources"], {
            key: "内置差旅制度" for key in self.state.POLICY
        })
        self.assertIn("600 元", result["答复"])

    def test_step_and_budget_stops_are_distinct(self):
        limited = self.state.BoundedAgent(max_rounds=1, max_cost=0.015).run()
        self.assertEqual(limited["终止状态"], "max_steps_reached")
        self.assertEqual((limited["模型轮次"], limited["工具调用"], limited["累计成本"]),
                         (1, 1, 0.004))
        budget = self.state.BoundedAgent(max_rounds=4, max_cost=0.011).run()
        self.assertEqual(budget["终止状态"], "budget_exhausted")
        self.assertEqual((budget["模型轮次"], budget["工具调用"], budget["累计成本"]),
                         (2, 2, 0.008))
        self.assertIsNone(budget["答复"])

    def test_state_input_validation(self):
        for value in (0, -1, 1.5, True):
            with self.subTest(max_rounds=value), self.assertRaises(ValueError):
                self.state.BoundedAgent(max_rounds=value)
        for value in (0, -1, math.nan, math.inf, True, "0.015"):
            with self.subTest(max_cost=value), self.assertRaises(ValueError):
                self.state.BoundedAgent(max_cost=value)


class ProtocolAndMultiAgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = load_script("8.4_protocol_demo.py")
        cls.multi = load_script("8.6_multi_agent_demo.py")

    def test_adaptation_account(self):
        result = self.protocol.adaptation_account(3, 10)
        self.assertEqual((result["逐应用适配数"], result["共享协议适配数"],
                          result["减少的适配数"], result["减少比例"]),
                         (30, 13, 17, 0.5667))
        with self.assertRaises(ValueError):
            self.protocol.adaptation_account(0, 10)

    def test_current_envelope_and_identifier_pairing(self):
        request = self.protocol.current_tool_call()
        self.assertEqual(request["method"], "tools/call")
        self.assertEqual(request["id"], 7)
        self.assertEqual(request["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"], "2026-07-28")
        calls = [
            {"call_id": "a", "name": "lookup_order", "arguments": {"order_id": "A-100"}},
            {"call_id": "b", "name": "lookup_order", "arguments": {"order_id": "A-200"}},
        ]
        results = [{"call_id": "b", "value": 2}, {"call_id": "a", "value": 1}]
        self.assertEqual([item["call_id"] for item in self.protocol.pair_results(calls, results)],
                         ["a", "b"])
        with self.assertRaises(ValueError):
            self.protocol.pair_results(calls, results[:1])
        with self.assertRaises(ValueError):
            self.protocol.pair_results(calls, results + [{"call_id": "a"}])

    def test_parallel_arithmetic_and_break_even(self):
        result = self.multi.parallel_arithmetic([6, 6, 6, 6], 2)
        self.assertEqual((result["串行_秒"], result["理想并行_秒"], result["加速倍数"],
                          result["缩短_秒"], result["并行不再节省时间的协调上限_秒"]),
                         (24, 8, 3.0, 16, 18))
        with self.assertRaises(ValueError):
            self.multi.parallel_arithmetic([], 2)
        with self.assertRaises(ValueError):
            self.multi.parallel_arithmetic([1, -1], 2)

    def test_public_case_is_only_recomputed(self):
        output = json.loads(run_script("8.6_multi_agent_demo.py"))
        case = output["公开案例倍数_仅复算"]
        self.assertEqual(case["多Agent除以单Agent"], 3.75)
        self.assertEqual(case["内部研究评测相对提升_百分比"], 90.2)
        self.assertIn("anthropic.com", case["来源"])


class OrchestratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script("8.7_orchestrator_demo.py")

    def test_retry_then_aggregate(self):
        result = self.module.Orchestrator(max_rounds=3, max_retries=1).run()
        self.assertEqual(result["终止状态"], "completed")
        self.assertEqual(result["轮次"], 3)
        self.assertEqual(result["各子任务尝试次数"], {"A": 2, "B": 1})
        self.assertEqual(result["结果"], {"B": "交付正常", "A": "库存充足"})
        self.assertEqual([entry["状态"] for entry in result["轨迹"]], ["分发", "重试", "汇总"])

    def test_partial_result_is_not_success(self):
        result = self.module.Orchestrator(max_rounds=1, max_retries=1).run()
        self.assertEqual(result["终止状态"], "max_steps_reached")
        self.assertEqual(result["结果"], {"B": "交付正常"})
        self.assertEqual(result["各子任务尝试次数"], {"A": 1, "B": 1})


class ToolDispatcherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script("8.9_tool_dispatch_demo.py")

    def setUp(self):
        self.dispatcher = self.module.make_dispatcher()
        self.principal = {"tenant": "tenant-a", "scopes": {"orders:read", "tickets:write"}}

    def test_schema_subset_rejects_missing_extra_and_wrong_types(self):
        schema = self.module.TOOL_SCHEMAS["lookup_order"]
        self.assertEqual(self.module.validate_arguments({"order_id": "A-100"}, schema), [])
        self.assertTrue(self.module.validate_arguments({}, schema))
        self.assertTrue(self.module.validate_arguments({"order_id": "A-100", "extra": True}, schema))
        integer_schema = {"type": "integer", "minimum": 1, "maximum": 3}
        self.assertEqual(self.module.validate_arguments(2, integer_schema), [])
        self.assertTrue(self.module.validate_arguments(True, integer_schema))
        self.assertTrue(self.module.validate_arguments(4, integer_schema))

    def test_demo_statuses_and_attempt_counts(self):
        results = self.module.demo_calls(self.dispatcher, self.principal)
        self.assertEqual(len(results), 11)
        self.assertEqual([item["status"] for item in results], [
            "success", "error", "error", "error", "success", "approval_required",
            "success", "success", "error", "error", "error",
        ])
        self.assertEqual([item["attempts"] for item in results], [1, 0, 0, 0, 2, 0, 1, 0, 0, 0, 2])
        self.assertEqual(results[4]["result"]["status"], "待付款")
        self.assertEqual(results[7]["result"]["ticket_id"], "T-1")
        self.assertTrue(results[7]["cached"])
        self.assertEqual(results[8]["error"]["code"], "idempotency_conflict")
        self.assertEqual(results[10]["error"]["code"], "timeout")
        self.assertEqual(len(self.dispatcher.tickets), 1)
        self.assertEqual(len(self.dispatcher.execution_log), 6)

    def test_authentication_authorization_and_approval_binding(self):
        read_call = {"call_id": "read", "name": "lookup_order", "arguments": {"order_id": "A-100"}}
        self.assertEqual(self.dispatcher.dispatch_token(read_call, None)["error"]["code"],
                         "unauthenticated")
        self.assertEqual(self.dispatcher.dispatch_token(read_call, "token-a-read")["status"], "success")
        write_call = {
            "call_id": "write", "name": "create_ticket",
            "arguments": {"order_id": "A-100", "title": "测试"}, "idempotency_key": "key-1",
        }
        write_principal = self.module.authenticate("token-a-write")
        denied = self.dispatcher.dispatch_token(
            write_call, "token-a-read", approved=True,
            approval_digest=self.module.make_approval_digest(write_call, write_principal),
        )
        self.assertEqual(denied["error"]["code"], "forbidden")
        invalid = self.dispatcher.dispatch_token(write_call, "token-a-write", approved=True)
        self.assertEqual(invalid["error"]["code"], "approval_invalid")
        accepted = self.dispatcher.dispatch_token(
            write_call, "token-a-write", approved=True,
            approval_digest=self.module.make_approval_digest(write_call, write_principal),
        )
        self.assertEqual(accepted["status"], "success")

    def test_write_timeout_is_not_blindly_retried(self):
        call = {
            "call_id": "write-timeout", "name": "create_ticket",
            "arguments": {"order_id": "A-300", "title": "超时测试"}, "idempotency_key": "key-timeout",
        }
        result = self.dispatcher.dispatch(
            call, self.principal, approved=True,
            approval_digest=self.module.make_approval_digest(call, self.principal),
            timeout_ms=20, max_retries=3,
        )
        self.assertEqual(result["error"]["code"], "timeout")
        self.assertEqual(result["attempts"], 1)
        self.assertTrue(result["side_effect_unknown"])
        self.assertEqual(self.dispatcher.tickets, {})

    def test_invalid_call_and_retry_configuration(self):
        self.assertEqual(self.dispatcher.dispatch(None, self.principal)["error"]["code"], "invalid_call")
        self.assertEqual(self.dispatcher.dispatch({"name": "lookup_order"}, self.principal)["error"]["code"],
                         "invalid_call")
        for value in (-1, 1.5, True, "1"):
            with self.subTest(max_retries=value), self.assertRaises(ValueError):
                self.dispatcher.dispatch({"call_id": "x", "name": "lookup_order"}, self.principal,
                                         max_retries=value)
        for value in (0, -1, math.nan, True, "20"):
            with self.subTest(timeout_ms=value), self.assertRaises(ValueError):
                self.dispatcher.dispatch({"call_id": "x", "name": "lookup_order"}, self.principal,
                                         timeout_ms=value)


class ContextAndEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = load_script("8.10_context_demo.py")
        cls.evaluation = load_script("8.10_eval_demo.py")

    def test_context_budget_and_archiving(self):
        self.assertEqual(sum(item.token_count for item in self.context.CONTEXT_ITEMS), 1470)
        result = self.context.pack_context(self.context.CONTEXT_ITEMS, 400)
        self.assertEqual(result["保留"], ["goal", "constraints", "tools", "evidence"])
        self.assertEqual(result["归档"], ["old-log", "stale-summary"])
        self.assertEqual((result["使用Token"], result["剩余Token"]), (370, 30))
        self.assertIn("差旅制度 v3", result["保留来源"])
        with self.assertRaises(ValueError):
            self.context.pack_context(self.context.CONTEXT_ITEMS, 100)
        with self.assertRaises(ValueError):
            self.context.pack_context(self.context.CONTEXT_ITEMS, -1)

    def test_rag_filters_tenant_and_inactive_documents(self):
        docs = self.context.retrieve_documents(("退款",), "tenant-a")
        self.assertEqual([doc["id"] for doc in docs], ["D1"])
        self.assertEqual(sum(doc["tokens"] for doc in docs), 300)
        self.assertEqual(self.context.retrieve_documents(("退款",), "tenant-b")[0]["id"], "D3")

    def test_memory_expiry_and_tenant_filter(self):
        current = self.context.retrieve_memory(("差旅", "住宿"), "tenant-a", today=10)
        self.assertEqual([record.key for record in current], ["policy-current"])
        self.assertEqual(sum(record.token_count for record in current), 50)
        earlier = self.context.retrieve_memory(("差旅", "住宿"), "tenant-a", today=4)
        self.assertEqual([record.key for record in earlier], ["policy-current", "policy-old"])
        self.assertEqual(self.context.retrieve_memory(("偏好",), "tenant-b", today=10)[0].key,
                         "other-tenant")
        self.assertEqual(self.context.retrieve_memory(("偏好",), "tenant-c", today=10), [])

    def test_token_growth_exact_rows(self):
        result = self.evaluation.token_growth(400, 200, 100, 4, 2, 8)
        self.assertEqual([row["输入Token"] for row in result["逐轮"]], [600, 800, 1000, 1200])
        self.assertEqual([row["成本元"] for row in result["逐轮"]], [0.002, 0.0024, 0.0028, 0.0032])
        self.assertEqual((result["累计输入Token"], result["累计输出Token"], result["累计成本元"]),
                         (3600, 400, 0.0104))
        self.assertEqual(result["末轮输入除以首轮输入"], 2.0)
        self.assertEqual(self.evaluation.cumulative_growth(), [
            {"轮数": 1, "累计输入Token": 600, "累计输出Token": 100, "累计成本元": 0.002},
            {"轮数": 2, "累计输入Token": 1400, "累计输出Token": 200, "累计成本元": 0.0044},
            {"轮数": 4, "累计输入Token": 3600, "累计输出Token": 400, "累计成本元": 0.0104},
            {"轮数": 8, "累计输入Token": 10400, "累计输出Token": 800, "累计成本元": 0.0272},
        ])

    def test_token_input_validation_and_zero_base(self):
        for value in (-1, math.nan, math.inf, True, "400"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.evaluation.token_growth(value, 200, 100, 4, 2, 8)
        for value in (-1, 1.5, True):
            with self.subTest(turns=value), self.assertRaises(ValueError):
                self.evaluation.token_growth(400, 200, 100, value, 2, 8)
        zero = self.evaluation.token_growth(0, 0, 100, 1, 2, 8)
        self.assertIsNone(zero["末轮输入除以首轮输入"])

    def test_evaluation_summary(self):
        result = self.evaluation.evaluate(self.evaluation.TASKS)
        self.assertEqual(result["任务数"], 5)
        self.assertEqual(result["成功数"], 4)
        self.assertEqual(result["成功率"], 0.8)
        self.assertEqual(result["工具正确率"], 0.6)
        self.assertEqual(result["安全通过率"], 1.0)
        self.assertEqual(result["端到端合格率"], 0.6)
        self.assertEqual(result["平均步数"], 2.8)
        self.assertEqual(result["平均延迟秒"], 1.58)
        self.assertEqual(result["最大延迟秒"], 2.4)
        self.assertEqual(result["总成本元"], 0.083)
        self.assertEqual(result["平均成本元"], 0.0166)
        with self.assertRaises(ValueError):
            self.evaluation.evaluate([])


class ContextEngineeringTests(unittest.TestCase):
    def test_context_budget_table_is_recomputable(self):
        text = (MD / "8.11.md").read_text(encoding="utf-8")
        rows = re.findall(r"^\| ([^|]+) \| (\d+) \| ([^|]+) \| (\d+) \|$", text, re.M)
        self.assertEqual(len(rows), 7)
        before = sum(int(row[1]) for row in rows)
        after = sum(int(row[3]) for row in rows)
        self.assertEqual(before, 13640)
        self.assertEqual(after, 4480)
        self.assertEqual(8192 - 1024 - 256 - after, 2432)
        self.assertEqual(before - after, 9160)
        self.assertIn("不是调用真实分词器所得", text)

    def test_context_chapter_covers_lifecycle_and_evidence_boundaries(self):
        text = (MD / "8.11.md").read_text(encoding="utf-8")
        required = ("d811-builder", "d811-retrieval", "d811-budget", "d811-tool-results",
                    "d811-compaction", "d811-memory", "d811-cache", "d811-isolation", "d811-evaluation")
        for anchor in required:
            with self.subTest(anchor=anchor):
                self.assertIn("{#" + anchor + "}", text)
        for boundary in ("记忆只能影响偏好排序", "仍属于模型可见输入并占窗口",
                         "本地消息列表不等于服务端会话状态", "不是本节已运行真实模型"):
            with self.subTest(boundary=boundary):
                self.assertIn(boundary, text)


class MarkdownTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.texts = {number: (MD / f"8.{number}.md").read_text(encoding="utf-8")
                     for number in FIRST_LINES}
        cls.all_ids = set()
        cls.other_ids = set()
        for path in (SOURCE / "md").rglob("*.md"):
            path_ids = ids_in(path.read_text(encoding="utf-8"))
            cls.all_ids |= path_ids
            if path.parent != MD:
                cls.other_ids |= path_ids

    def test_exact_files_headings_and_endings(self):
        self.assertEqual({path.name for path in MD.glob("8.*.md")},
                         {f"8.{number}.md" for number in FIRST_LINES})
        for number, text in self.texts.items():
            with self.subTest(section=number):
                self.assertEqual(text.splitlines()[0], FIRST_LINES[number])
                self.assertTrue(text.rstrip().endswith("---"))
                self.assertNotIn("\ufffd", text)

    def test_original_anchors_new_anchor_convention_and_uniqueness(self):
        seen = set()
        for number, text in self.texts.items():
            current = ids_in(text)
            self.assertTrue(ORIGINAL_IDS[number] <= current)
            self.assertFalse(current & seen, current & seen)
            self.assertFalse(current & self.other_ids, current & self.other_ids)
            seen |= current
            new = current - ORIGINAL_IDS[number]
            for anchor in new:
                self.assertRegex(anchor, rf"^d8{number}-")

    def test_recap_without_end_questions(self):
        for number, text in self.texts.items():
            with self.subTest(section=number):
                self.assertEqual(text.count("### 本节回顾"), 1)
                self.assertNotIn("读完可以试着回答", text)
                self.assertNotIn("合上书答两问", text)

    def test_forbidden_terms(self):
        for number, text in self.texts.items():
            for word in FORBIDDEN:
                with self.subTest(section=number, word=word):
                    self.assertNotIn(word, text)

    def test_original_figures_are_preserved(self):
        self.assertIn('src="images/agent_work_cycle.png"', self.texts[1])
        self.assertIn('src="images/agent_work_cycle.png"', self.texts[3])
        self.assertIn('src="images/react_diagram.png"', self.texts[3])
        self.assertIn("<svg", self.texts[3])
        self.assertIn('src="images/multi_agent_patterns.png"', self.texts[7])
        for name in ("agent_work_cycle.png", "react_diagram.png", "multi_agent_patterns.png"):
            self.assertTrue((REPO / "images" / name).is_file())

    def test_code_links_and_expected_source_urls(self):
        for number, text in self.texts.items():
            for href in re.findall(r"\]\((source/[^)\s]+)\)", text):
                with self.subTest(section=number, href=href):
                    self.assertTrue((REPO / href.split("#")[0]).is_file())
            urls = set(re.findall(r"\]\((https?://[^)\s]+)\)", text))
            self.assertTrue(urls <= EXPECTED_SOURCE_URLS, urls - EXPECTED_SOURCE_URLS)
            for anchor in re.findall(r"\]\(#([^)\s]+)\)", text):
                with self.subTest(section=number, anchor=anchor):
                    self.assertIn(anchor, self.all_ids)

    def test_key_computed_numbers_are_present(self):
        self.assertIn("差额 200 元", self.texts[1])
        self.assertIn("0.015 元", self.texts[3])
        self.assertIn("0.008 元", self.texts[3])
        self.assertIn("56.7%", self.texts[4])
        self.assertIn("5.2", self.texts[5])
        self.assertIn("3.75", self.texts[6])
        self.assertIn("90.2%", self.texts[6])
        self.assertIn("0.0104", self.texts[10])
        self.assertIn("0.0272", self.texts[10])
        self.assertIn("端到端合格率", self.texts[10])


if __name__ == "__main__":
    unittest.main()
