#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Preview or explicitly run tiny GRPO on Qwen2.5-0.5B-Instruct.

Default preview is CPU-safe and performs no downloads or training.  --execute
requires a CUDA GPU. beta and loss_type are explicit; verify the installed TRL:
https://huggingface.co/docs/trl/main/grpo_trainer
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

TINY_DATA = [
    {"prompt": "计算 2+3，只输出数字。", "ground_truth": "5"},
    {"prompt": "计算 7-4，只输出数字。", "ground_truth": "3"},
    {"prompt": "计算 3×4，只输出数字。", "ground_truth": "12"},
    {"prompt": "计算 18÷3，只输出数字。", "ground_truth": "6"},
    {"prompt": "计算 9+8，只输出数字。", "ground_truth": "17"},
    {"prompt": "计算 20-6，只输出数字。", "ground_truth": "14"},
    {"prompt": "计算 6×7，只输出数字。", "ground_truth": "42"},
    {"prompt": "计算 36÷4，只输出数字。", "ground_truth": "9"},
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
            if not isinstance(row, dict) or not isinstance(row.get("prompt"), str) or not isinstance(row.get("ground_truth"), str):
                raise ValueError(f"line {line_number} must contain string prompt and ground_truth")
            rows.append({"prompt": row["prompt"], "ground_truth": row["ground_truth"]})
    if not rows:
        raise ValueError("JSONL dataset is empty")
    return rows


def numeric_reward(completions: list[str], ground_truth: list[str], **kwargs: object) -> list[float]:
    """Return 1 only when the last integer in the completion equals the answer."""
    if len(completions) != len(ground_truth):
        raise ValueError("completions and ground_truth must have equal lengths")
    rewards: list[float] = []
    for completion, answer in zip(completions, ground_truth):
        numbers = re.findall(r"-?\d+", completion)
        try:
            correct = bool(numbers) and int(numbers[-1]) == int(answer)
        except ValueError:
            correct = False
        rewards.append(1.0 if correct else 0.0)
    return rewards


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="actually train on a local CUDA GPU")
    mode.add_argument("--dry-run", action="store_true", help="explicit preview; this is also the default")
    parser.add_argument("--dataset", choices=["tiny", "jsonl"], default="tiny")
    parser.add_argument("--jsonl", help="UTF-8 JSONL with prompt/ground_truth fields")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output-dir", default="./fde-grpo-output")
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_steps <= 0 or args.num_generations <= 0:
        parser.error("--max-steps and --num-generations must be positive")
    try:
        rows = load_rows(args.dataset, args.jsonl)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))

    # TRL's batch already counts the repeated completions, not unique prompts.
    per_device_batch = args.num_generations
    preview = {
        "mode": "preview",
        "network": "not-used",
        "model": args.model,
        "dataset": args.dataset,
        "rows": len(rows),
        "max_steps": args.max_steps,
        "seed": args.seed,
        "beta": 0.0,
        "loss_type": "dapo",
        "num_generations": args.num_generations,
        "per_device_train_batch_size": per_device_batch,
        "gradient_accumulation_steps": 1,
        "completions_per_step": args.num_generations,
        "max_completion_length": 64,
        "use_vllm": False,
        "push_to_hub": False,
        "output_dir": args.output_dir,
    }
    if not args.execute:
        print(json.dumps(preview, ensure_ascii=False, indent=2))
        print("Preview only. Re-run with --execute after checking GPU memory, model and data licenses.")
        return

    try:
        import torch
        from datasets import Dataset
        from transformers import set_seed
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as error:
        raise SystemExit(f"Missing training dependency: {error.name}. See README.md.") from None
    if not torch.cuda.is_available():
        raise SystemExit("Training stopped: --execute requires a CUDA GPU; preview works on CPU.")
    set_seed(args.seed)
    training_args = GRPOConfig(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=per_device_batch,
        gradient_accumulation_steps=1,
        num_generations=args.num_generations,
        max_completion_length=64,
        temperature=0.9,
        top_p=0.95,
        beta=0.0,
        loss_type="dapo",
        mask_truncated_completions=True,
        use_vllm=False,
        learning_rate=1e-6,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        push_to_hub=False,
        gradient_checkpointing=True,
        model_init_kwargs={"use_cache": False},
        bf16=torch.cuda.is_bf16_supported(),
        optim="adamw_torch",
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = GRPOTrainer(
        model=args.model,
        args=training_args,
        reward_funcs=numeric_reward,
        train_dataset=Dataset.from_list(rows),
    )
    result = trainer.train()
    print(f"training_loss={result.training_loss:.4f} global_steps={result.global_step}")
    trainer.save_model(args.output_dir)
    print(f"saved_local_model={args.output_dir}")


if __name__ == "__main__":
    main()
