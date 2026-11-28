# FDE 动手脚本

这些脚本对应第九至十一篇的底层训练、后训练与 Agent 实验。默认行为尽量安全：本地 CPU 实验直接运行；API 实验先 `--dry-run`；TRL 脚本只预览，必须显式加 `--execute` 才训练。

## 环境与安全约定

- Python 3.10+。本次语法检查环境为 Python 3.13.13；CPU 训练环境为 PyTorch 2.13.0+cpu、NumPy 2.4.6。
- API 配置只读取 `OPENAI_API_KEY` 和 `OPENAI_BASE_URL`。不要把真实密钥写进命令历史、截图、Markdown 或代码。
- 通过运行环境的密钥管理功能注入 `OPENAI_API_KEY`，不要把真实值写进交互命令或启动脚本。`OPENAI_BASE_URL` 填服务文档给出的 API 基址，不含密钥。
- `OPENAI_BASE_URL` 应包含服务要求的版本路径，例如 `/v1`。远程地址必须使用 HTTPS；仅 localhost 允许 HTTP。
- `--dry-run` 不读取密钥、不建立网络连接，并打印脱敏请求头。`--demo` 使用脚本化工具调用，不需要密钥。
- 没有自动重试、自动上传、自动付费云训练或 `push_to_hub`。API 脚本不会打印上游错误正文，避免泄露提示词、密钥或内部地址。
- 训练脚本只应使用已获许可的模型和数据。先核对模型卡、数据许可、GPU 显存与云主机费用，再决定是否执行。

## 脚本一览

| 脚本 | 用途 | 依赖 | 设备 | 默认行为 |
| --- | --- | --- | --- | --- |
| `bpe_tiny.py` | 从字节学习 BPE 合并，检查编码与解码 | 标准库 | CPU | 直接运行，无网络 |
| `tiny_gpt_cpu.py` | 在合成字符语料上训练微型 GPT，观察 loss | PyTorch | CPU | 直接运行，无网络 |
| `policy_gradient_cartpole.py` | 用 REINFORCE 学习 CartPole，观察 reward | NumPy、PyTorch | CPU | 直接运行，无网络 |
| `trl_sft_lora.py` | 预览或执行 Qwen2.5-0.5B LoRA SFT | 预览仅标准库；执行需 TRL、Datasets、PEFT、Transformers、Accelerate、CUDA PyTorch | 预览 CPU；训练 GPU | 只预览 |
| `trl_grpo_qwen05b.py` | 预览或执行小数据集 GRPO | 预览仅标准库；执行需 TRL、Datasets、Transformers、Accelerate、CUDA PyTorch | 预览 CPU；训练 GPU | 只预览 |
| `mini_agent.py` | 观察“模型决策—工具执行—结果回填”的 Agent 循环 | 标准库；实时模式需支持 Chat Completions 工具调用的服务 | CPU 演示；在线 API | 需选择 `--demo` 或 `--dry-run` |
| `api_messages.py` | 对比三种消息 API 与 SSE 流式输出 | 标准库 | CPU 预览；在线 API | 需选择 `--dry-run` 或提供密钥 |

## 运行命令

以下命令均在 `source/code/fde/` 目录执行。

### 1. BPE

- 完整示例：`python bpe_tiny.py`
- 更少合并：`python bpe_tiny.py --merges 12 --seed 42`
- 使用自己的 UTF-8 文本：`python bpe_tiny.py --text-file "你的语料.txt"`

输出包括 `vocab_size`、`token_count`、压缩比和 `roundtrip=True`。判据是解码后与输入完全一致；压缩比不是越高越好，它只是固定语料上的诊断量。脚本不保存词表。

### 2. 微型 GPT

- 默认 CPU 训练：`python tiny_gpt_cpu.py`
- 快速检查：`python tiny_gpt_cpu.py --steps 20 --batch-size 8`
- 改变种子做对照：`python tiny_gpt_cpu.py --steps 120 --seed 7`

输出逐步 `loss`、初始/最终 loss 和一段生成样本。判据是 loss 有限且总体下降，不是生成文本必须通顺。该实验使用训练集上的 loss，不能当作独立测试集泛化结论。`--threads 1` 避免小模型被过多 CPU 线程拖慢。

### 3. CartPole 策略梯度

- 默认 CPU 实验：`python policy_gradient_cartpole.py`
- 快速检查：`python policy_gradient_cartpole.py --episodes 5 --max-steps 40`
- 延长训练：`python policy_gradient_cartpole.py --episodes 300 --seed 42`

脚本内置标准 CartPole 动力学，不依赖 Gymnasium，也不渲染窗口。输出 episode reward、最近 20 回合平均 reward 和 loss。判据是奖励曲线总体改善且 loss 有限；单回合波动是正常的，不能保证每次都达到 300 步。脚本不访问外部环境。

### 4. LoRA SFT 预览与显式训练

- 安全预览：`python trl_sft_lora.py --dry-run --dataset tiny --max-steps 2`
- 自定义小数据：`python trl_sft_lora.py --dry-run --dataset jsonl --jsonl "sft.jsonl"`
- 显式 GPU 训练：`python trl_sft_lora.py --execute --dataset tiny --max-steps 20 --output-dir "./fde-sft-output"`

JSONL 每行必须包含字符串字段 `prompt` 和 `completion`。脚本用 `completion_only_loss=True`，只对答案部分计算交叉熵。LoRA 配置为 `r=8`、`alpha=16`、`dropout=0.05`。只有加 `--execute` 才加载 TRL、下载或读取模型并训练；没有 CUDA 时会停止。实际输出目录与本地 adapter 仅由执行者主动指定。

### 5. GRPO 预览与显式训练

- 安全预览：`python trl_grpo_qwen05b.py --dry-run --dataset tiny --max-steps 1`
- 自定义小数据：`python trl_grpo_qwen05b.py --dry-run --dataset jsonl --jsonl "grpo.jsonl"`
- 显式 GPU 训练：`python trl_grpo_qwen05b.py --execute --dataset tiny --max-steps 4 --output-dir "./fde-grpo-output"`

JSONL 每行必须包含字符串字段 `prompt` 与 `ground_truth`。奖励函数比较补全文本中最后一个整数与标准答案，正确为 1，否则为 0；这是教学奖励，不是通用数学验证器。配置明确写出 `beta=0.0` 与 `loss_type="dapo"`：前者关闭 KL 参考项，后者按全局有效 token 数归一化。默认每题采样 4 个补全，单卡有效 batch=4 已包含重复补全，即每步取 1 题、生成 4 个补全。`use_vllm=False`，不启动额外推理服务。只有加 `--execute` 才训练，且要求 CUDA。

TRL 配置以 `trl==1.19.0` 为核对版本；2026-11-27 已下载该版 wheel，离线核对专有配置字段与批次重复采样语义，但未安装训练依赖、未做真实 GPU 训练。`use_cache=False` 通过 `model_init_kwargs` 传给模型，不是训练配置的独立字段。预览只检查本脚本的参数，不会导入 TRL，不能证明依赖 API 兼容；执行前应在隔离环境固定该版本并核对模型模板与显存。

### 6. 离线 Agent 循环

- 离线完整循环：`python mini_agent.py --demo --trace`
- 观察步数上限：`python mini_agent.py --demo --max-steps 1 --trace`
- 打印首次实时请求：`python mini_agent.py --dry-run --model "你的模型名"`
- 配置好环境变量后实时运行：`python mini_agent.py --model "你的模型名" --max-steps 6 --trace`

离线演示固定调用两次 `search_notes`，再根据观察给出答案；它验证控制流，不证明模型能力。实时模式使用 Chat Completions 的函数调用，要求服务和模型支持 tools。计算器用 AST 白名单，不执行任意 Python；检索只读取脚本内置的三条说明。工具无文件写入、网络访问或 shell 执行能力。`--max-steps` 限制模型决策轮数，`--timeout` 限制单次 HTTP 超时；生产环境仍需另加总时限、费用上限、权限审批和沙箱。

### 7. 三种消息 API 与流式输出

- Chat Completions 预览：`python api_messages.py --dry-run --provider chat --model "你的模型名"`
- Responses 流式预览：`python api_messages.py --dry-run --provider responses --model "你的模型名" --stream`
- Anthropic Messages 预览：`python api_messages.py --dry-run --provider anthropic --model "你的模型名"`
- 实时流式调用：`python api_messages.py --provider chat --model "你的模型名" --stream`

三种 provider 使用不同的请求字段和 SSE 事件，不能只改模型名就假定兼容。Anthropic 模式需要网关实现原生 `/v1/messages` 与 `x-api-key` 语义；普通 OpenAI 兼容网关通常只支持 chat 模式。`--dry-run` 会打印 URL、脱敏请求头和 JSON 请求体，但不联网。实时错误只显示状态类别，不打印响应正文；对客排障时另存 request ID、状态码、耗时与 token 用量，不保存密钥。

## 许可与来源

- `LICENSE-qianxing-ml.txt` 从 `C:\Users\Administrator\Desktop\机器学习代码+slides\LICENSE` 只读复制，保留原 MIT 全文与版权声明。
- 这些教学脚本按本目录许可发布；第三方模型、软件包和数据分别遵循自己的许可。
- Agent 概念参考谦行《Agent 开发》与《AI 时代的程序员幸存者》，并用本脚本重新实现；官方对照见 [HF Agents Course Unit 1](https://huggingface.co/learn/agents-course/zh-CN/unit1/introduction)、[Unit 2](https://huggingface.co/learn/agents-course/zh-CN/unit2/langgraph/introduction)、[Unit 3](https://huggingface.co/learn/agents-course/zh-CN/unit3/agentic-rag/introduction)、[Unit 4](https://huggingface.co/learn/agents-course/zh-CN/unit4/introduction) 与 [MCP](https://modelcontextprotocol.io/)。
- TRL 配置对照 [SFTTrainer 官方文档](https://huggingface.co/docs/trl/v1.19.0/en/sft_trainer) 与 [GRPOTrainer 官方文档](https://huggingface.co/docs/trl/v1.19.0/en/grpo_trainer)。
