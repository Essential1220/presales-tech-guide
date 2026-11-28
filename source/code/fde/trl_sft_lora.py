#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Preview or explicitly run a tiny LoRA SFT job with TRL.

The default is a CPU-safe preview with no imports of TRL, no downloads and no
training.  Actual training requires --execute and a CUDA GPU.
Official pattern: https://huggingface.co/docs/trl/main/sft_trainer
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

TINY_DATA = [
    {"prompt": "用户：你好\n助手：", "completion": "你好，我可以帮你简洁地回答问题。"},
    {"prompt": "用户：什么是 Agent？\n助手：", "completion": "Agent 是能围绕目标调用工具并根据反馈继续行动的系统。"},
    {"prompt": "用户：把 2 加 3\n助手：", "completion": "5"},
    {"prompt": "用户：北京是中国的\n助手：", "completion": "首都。"},
    {"prompt": "用户：如何保护 API 密钥？\n助手：", "completion": "从环境变量读取，不写入代码或日志。"},
    {"prompt": "用户：RAG 的作用是什么？\n助手：", "completion": "先检索可信资料，再让模型依据资料回答。"},
    {"prompt": "用户：工具调用失败怎么办？\n助手：", "completion": "记录错误，校验参数，必要时重试或转人工。"},
    {"prompt": "用户：用一句话解释流式输出\n助手：", "completion": "服务端生成一小段就发送一小段，用户更早看到内容。"},
]


def load_rows(dataset: str, jsonl_path: str | None) -> list[dict[str, str]]:
    if dataset == "tiny":
        return TINY_DATA
    if not jsonl_path:
        raise ValueError("--dataset jsonl requires --jsonl")
    rows: list[dict[str, str]] = []
    with Path(jsonl_path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("prompt"), str) or not isinstance(row.get("completion"), str):
                raise ValueError(f"line {line_number} must contain string prompt and completion")
            rows.append({"prompt": row["prompt"], "completion": row["completion"]})
    if not rows:
        raise ValueError("JSONL dataset is empty")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="actually train on a local CUDA GPU")
    mode.add_argument("--dry-run", action="store_true", help="explicit preview; this is also the default")
    parser.add_argument("--dataset", choices=["tiny", "jsonl"], default="tiny")
    parser.add_argument("--jsonl", help="UTF-8 JSONL with prompt/completion fields")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output-dir", default="./fde-sft-output")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    try:
        rows = load_rows(args.dataset, args.jsonl)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))

    preview = {
        "mode": "preview",
        "network": "not-used",
        "model": args.model,
        "dataset": args.dataset,
        "rows": len(rows),
        "max_steps": args.max_steps,
        "seed": args.seed,
        "method": "LoRA SFT",
        "lora": {"r": 8, "alpha": 16, "dropout": 0.05},
        "loss": "completion-only cross entropy",
        "output_dir": args.output_dir,
        "push_to_hub": False,
    }
    if not args.execute:
        print(json.dumps(preview, ensure_ascii=False, indent=2))
        print("Preview only. Re-run with --execute after checking GPU memory and model/data licenses.")
        return

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import set_seed
        from trl import SFTConfig, SFTTrainer
    except ImportError as error:
        raise SystemExit(f"Missing training dependency: {error.name}. See README.md.") from None
    if not torch.cuda.is_available():
        raise SystemExit("Training stopped: --execute requires a CUDA GPU; preview works on CPU.")
    set_seed(args.seed)
    bf16 = torch.cuda.is_bf16_supported()
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    training_args = SFTConfig(
        output_dir=args.output_dir,
        max_length=256,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        max_steps=args.max_steps,
        num_train_epochs=1.0,
        learning_rate=1e-4,
        completion_only_loss=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        push_to_hub=False,
        gradient_checkpointing=True,
        model_init_kwargs={"use_cache": False},
        bf16=bf16,
        optim="adamw_torch",
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = SFTTrainer(
        model=args.model,
        args=training_args,
        train_dataset=Dataset.from_list(rows),
        peft_config=lora_config,
    )
    result = trainer.train()
    print(f"training_loss={result.training_loss:.4f} global_steps={result.global_step}")
    trainer.save_model(args.output_dir)
    print(f"saved_local_adapter={args.output_dir}")


if __name__ == "__main__":
    main()
