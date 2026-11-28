## Agent {#idx-7}

- Agent 和普通的大模型调用有什么区别？　→ <a href='#81-什么是-ai-智能体与普通大模型的区别'>8.1 什么是 AI 智能体</a>
- Agent、Skill、Workflow 有什么区别？　→ <a href='#82-agentskillworkflow-的区别'>8.2 Agent、Skill、Workflow 的区别</a>
- Agent 的循环是怎么跑的？ReAct 是什么？　→ <a href='#83-agent-的基本循环'>8.3 Agent 的基本循环</a>、<a href='#2实施-react-循环'>8.10 ReAct 循环</a>
- Function Call 是怎么工作的？　→ <a href='#810-什么是函数调用function-call为什么用到-function-call'>8.9 什么是函数调用</a>
- MCP 是什么？和 Function Call 怎么分工？　→ <a href='#84-什么是-mcp为什么用到-mcp'>8.4 什么是 MCP</a>、<a href='#mcp和-function-call-的分工'>8.4 MCP 与 Function Call</a>
- A2A 和 MCP 有什么区别？　→ <a href='#d84-a2a'>8.4 A2A</a>
- 什么时候不该用 Agent？　→ <a href='#85-什么时候不该用-agent'>8.5 什么时候不该用 Agent</a>
- 单 Agent 和多 Agent 怎么选？多 Agent 贵在哪？　→ <a href='#86-单-agent-和多-agent-怎么选'>8.6 单 Agent 和多 Agent 怎么选</a>
- 多智能体有哪些设计模式？　→ <a href='#87-多智能体有哪些设计模式'>8.7 多智能体有哪些设计模式</a>
- LangChain、LangGraph 这类框架怎么选？　→ <a href='#88-有哪些智能体开发框架'>8.8 有哪些智能体开发框架</a>
- Agent 的短期记忆和长期记忆怎么做？　→ <a href='#d810-memory'>8.10 Agent 记忆</a>
- 怎么评估一个 Agent？　→ <a href='#d810-eval'>8.10 Agent 评估</a>
- Agent 上下文越来越长，怎么控制成本？　→ <a href='#183-react-模式下agent-每次调用大模型都要带上全部历史上下文步数一多token-的成本近似二次方上涨怎么在不丢关键信息的前提下解决这个问题'>21.3 ReAct 的上下文成本</a>
- Skill 和 Prompt、MCP 有什么区别？　→ <a href='#175-skill'>20.5 Skill</a>

- 离线 Agent 演示验证了什么，不能证明什么？　→ <a href='#221-50-行-agent-循环'>11.1 最小循环</a>
- SSE 的一段输出为什么不等于完整消息？　→ <a href='#222-消息-api流式输出与对客报错'>11.2 API 与流式</a>
- JSON-RPC 的 id 与工具授权各由谁负责？　→ <a href='#223-tool-usemcp-与-json-rpc'>11.3 MCP 与 JSON-RPC</a>
- 循环何时需要升级为状态图？　→ <a href='#224-smolagents-与-langgraph'>11.4 框架与编排</a>
- 检索无结果、查错范围、证据冲突分别怎么办？　→ <a href='#225-agentic-rag让检索过程也能被纠正'>11.5 Agentic RAG</a>
- 为什么本地 smoke test 不能写成 GAIA 分数？　→ <a href='#226-gaia-与可观测性'>11.6 评测与观测</a>
- 超时后为什么先查状态而不是直接重复执行？　→ <a href='#227-harness权限沙箱恢复与长时运行'>11.7 Harness</a>

---
