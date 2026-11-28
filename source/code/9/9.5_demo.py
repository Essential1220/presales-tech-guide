#!/usr/bin/env python3
"""Train, validate, checkpoint, resume, and sample from the Part 9 tiny GPT.

The corpus is built in, the device is CPU, and the default run has both a step
limit and a wall-clock limit. A temporary mid-run checkpoint is restored into a
fresh model/optimizer/RNG state and compared with uninterrupted training.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import math
from pathlib import Path
import random
import sys
import tempfile
import time

import torch


SCRIPT_DIR = Path(__file__).resolve().parent


def load_model_module():
    path = SCRIPT_DIR / "9.1_demo.py"
    spec = importlib.util.spec_from_file_location("part9_9_5_model", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


tiny = load_model_module()


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 1000
    micro_batch: int = 4
    accum_steps: int = 2
    block_size: int = 16
    learning_rate: float = 3e-3
    weight_decay: float = 0.01
    clip_norm: float = 1.0
    eval_every: int = 50
    train_repeats: int = 24
    validation_repeats: int = 16
    test_repeats: int = 4
    seed: int = 42
    threads: int = 1
    max_seconds: float = 90.0


def validate_config(config: TrainConfig) -> None:
    positive = (
        config.steps, config.micro_batch, config.accum_steps, config.block_size,
        config.eval_every, config.train_repeats, config.validation_repeats,
        config.test_repeats, config.threads,
    )
    if min(positive) <= 0:
        raise ValueError("steps, batch, accumulation, block, evaluation, repeats, and threads must be positive")
    if not math.isfinite(config.learning_rate) or config.learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(config.weight_decay) or config.weight_decay < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if not math.isfinite(config.clip_norm) or config.clip_norm <= 0:
        raise ValueError("clip_norm must be finite and positive")
    if not math.isfinite(config.max_seconds) or config.max_seconds <= 0:
        raise ValueError("max_seconds must be finite and positive")


def set_reproducibility(seed: int, threads: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def build_optimizer(model: torch.nn.Module, config: TrainConfig) -> torch.optim.AdamW:
    decay = [parameter for parameter in model.parameters() if parameter.ndim >= 2]
    no_decay = [parameter for parameter in model.parameters() if parameter.ndim < 2]
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": config.weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=config.learning_rate)


def data_signature(tokenizer: tiny.CharTokenizer, train_data: torch.Tensor, validation_data: torch.Tensor) -> str:
    payload = {
        "tokens": tokenizer.itos,
        "train": train_data.tolist(),
        "validation": validation_data.tolist(),
    }
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()


def make_checkpoint(
    model: tiny.TinyGPT,
    optimizer: torch.optim.AdamW,
    generator: torch.Generator,
    config: TrainConfig,
    step: int,
    history: list[dict],
    best_step: int,
    best_validation_loss: float,
    best_state: dict[str, torch.Tensor],
    signature: str,
) -> dict:
    # state_dict 与历史中的对象仍可能被后续更新；checkpoint 必须是独立快照。
    return copy.deepcopy({
        "format_version": 1,
        "model_config": asdict(model.config),
        "train_config": asdict(config),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "generator": generator.get_state(),
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "step": step,
        "history": history,
        "best_step": best_step,
        "best_validation_loss": best_validation_loss,
        "best_state": best_state,
        "data_signature": signature,
    })


def restore_checkpoint(checkpoint: dict, train_data: torch.Tensor, validation_data: torch.Tensor):
    tokenizer = tiny.build_tokenizer()
    signature = data_signature(tokenizer, train_data, validation_data)
    if checkpoint["data_signature"] != signature:
        raise ValueError("checkpoint data does not match the current corpus")
    config = TrainConfig(**checkpoint["train_config"])
    model_config = tiny.ModelConfig(**checkpoint["model_config"])
    model = tiny.TinyGPT(model_config)
    optimizer = build_optimizer(model, config)
    generator = torch.Generator()
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    generator.set_state(checkpoint["generator"])
    torch.set_rng_state(checkpoint["torch_rng"])
    random.setstate(checkpoint["python_rng"])
    history = list(checkpoint["history"])
    return (
        model, optimizer, generator, config, checkpoint["step"], history,
        checkpoint["best_step"], checkpoint["best_validation_loss"],
        checkpoint["best_state"],
    )


@torch.no_grad()
def clip_gradients(gradients: list[torch.Tensor], max_norm: float) -> float:
    """Compute the global L2 norm and scale all gradients together if needed."""
    if not gradients:
        return 0.0
    total_norm = torch.linalg.vector_norm(torch.stack([gradient.norm(2) for gradient in gradients]))
    if total_norm.item() > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for gradient in gradients:
            gradient.mul_(scale)
    return total_norm.item()


def train_loop(
    model: tiny.TinyGPT,
    optimizer: torch.optim.AdamW,
    generator: torch.Generator,
    train_data: torch.Tensor,
    validation_data: torch.Tensor,
    config: TrainConfig,
    *,
    start_step: int = 0,
    stop_step: int | None = None,
    deadline: float | None = None,
    history: list[dict] | None = None,
    best_step: int = 0,
    best_validation_loss: float = math.inf,
    best_state: dict[str, torch.Tensor] | None = None,
) -> dict:
    stop_step = config.steps if stop_step is None else stop_step
    history = [] if history is None else history
    completed = start_step
    for step in range(start_step + 1, stop_step + 1):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(f"time budget reached before step={step}")
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        target_count = 0
        for _ in range(config.accum_steps):
            inputs, targets = tiny.sample_batch(
                train_data, config.block_size, config.micro_batch, generator=generator
            )
            logits = model(inputs)
            loss = tiny.cross_entropy(logits, targets)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"non-finite loss at step={step}")
            (loss / config.accum_steps).backward()
            count = targets.numel()
            loss_sum += loss.detach().item() * count
            target_count += count
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        if not all(torch.isfinite(gradient).all().item() for gradient in gradients):
            raise RuntimeError(f"non-finite gradient at step={step}")
        gradient_norm = clip_gradients(gradients, config.clip_norm)
        optimizer.step()
        completed = step
        if step == 1 or step % config.eval_every == 0 or step == stop_step:
            train_loss = tiny.evaluate(model, train_data, config.block_size)
            validation_loss = tiny.evaluate(model, validation_data, config.block_size)
            history.append({
                "step": step,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "batch_loss": loss_sum / target_count,
                "gradient_norm": gradient_norm,
                "learning_rate": optimizer.param_groups[0]["lr"],
            })
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_step = step
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    return {
        "completed": completed,
        "history": history,
        "best_step": best_step,
        "best_validation_loss": best_validation_loss,
        "best_state": best_state,
    }


def max_parameter_error(first: dict[str, torch.Tensor], second: dict[str, torch.Tensor]) -> float:
    if first.keys() != second.keys():
        raise ValueError("state-dict keys differ")
    return max((first[name] - second[name]).abs().max().item() for name in first)


def longest_common_fragment(generated: str, reference: str) -> int:
    """返回两个字符串的最长公共连续片段长度；只用于描述文本重叠。"""
    previous = [0] * (len(reference) + 1)
    best = 0
    for left in generated:
        current = [0] * (len(reference) + 1)
        for index, right in enumerate(reference, start=1):
            if left == right:
                current[index] = previous[index - 1] + 1
                best = max(best, current[index])
        previous = current
    return best


@torch.no_grad()
def completion_probe(
    model: tiny.TinyGPT,
    tokenizer: tiny.CharTokenizer,
    documents: tuple[str, ...],
    prompt_characters: int = 12,
) -> dict:
    """给定每篇文档的固定前缀，检查贪心续写能否逐字复现其余部分。"""
    if prompt_characters <= 0:
        raise ValueError("提示长度必须为正")
    model.eval()
    rows = []
    for document in documents:
        if len(document) <= prompt_characters:
            continue
        prefix = document[:prompt_characters]
        expected = document[prompt_characters:]
        generated = tiny.generate(
            model, tokenizer, prefix, len(expected), greedy=True
        )
        rows.append({
            "prefix": prefix,
            "expected": expected,
            "generated": generated,
            "exact": generated == expected,
        })
    return {
        "documents": len(rows),
        "exact": sum(row["exact"] for row in rows),
        "rows": rows,
    }


def train_with_resume(config: TrainConfig) -> dict:
    validate_config(config)
    started = time.monotonic()
    deadline = started + config.max_seconds
    tokenizer = tiny.build_tokenizer()
    train_data = tiny.encode_documents(tokenizer, tiny.TRAIN_DOCUMENTS, repeats=config.train_repeats)
    validation_data = tiny.encode_documents(tokenizer, tiny.VALIDATION_DOCUMENTS, repeats=config.validation_repeats)
    test_data = tiny.encode_documents(tokenizer, tiny.TEST_DOCUMENTS, repeats=config.test_repeats)
    model_config = tiny.ModelConfig(vocab_size=tokenizer.vocab_size, block_size=config.block_size)

    set_reproducibility(config.seed, config.threads)
    model = tiny.TinyGPT(model_config)
    optimizer = build_optimizer(model, config)
    generator = torch.Generator().manual_seed(config.seed)
    initial_train_loss = tiny.evaluate(model, train_data, config.block_size)
    initial_validation_loss = tiny.evaluate(model, validation_data, config.block_size)
    initial_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    history = [{
        "step": 0,
        "train_loss": initial_train_loss,
        "validation_loss": initial_validation_loss,
        "batch_loss": math.nan,
        "gradient_norm": math.nan,
        "learning_rate": config.learning_rate,
    }]
    split_step = max(1, config.steps // 2)
    first = train_loop(
        model, optimizer, generator, train_data, validation_data, config,
        stop_step=split_step, deadline=deadline, history=history,
        best_step=0, best_validation_loss=initial_validation_loss, best_state=initial_state,
    )
    signature = data_signature(tokenizer, train_data, validation_data)
    checkpoint = make_checkpoint(
        model, optimizer, generator, config, first["completed"], first["history"],
        first["best_step"], first["best_validation_loss"], first["best_state"], signature,
    )
    with tempfile.TemporaryDirectory(prefix="part9-checkpoint-") as directory:
        checkpoint_path = Path(directory) / "midrun.pt"
        torch.save(checkpoint, checkpoint_path)
        loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    (
        resumed_model, resumed_optimizer, resumed_generator, _, _, resumed_history,
        best_step, best_validation_loss, best_state,
    ) = restore_checkpoint(loaded, train_data, validation_data)
    resumed = train_loop(
        resumed_model, resumed_optimizer, resumed_generator, train_data, validation_data, config,
        start_step=first["completed"], deadline=deadline, history=resumed_history,
        best_step=best_step, best_validation_loss=best_validation_loss, best_state=best_state,
    )

    set_reproducibility(config.seed, config.threads)
    uninterrupted_model = tiny.TinyGPT(model_config)
    uninterrupted_optimizer = build_optimizer(uninterrupted_model, config)
    uninterrupted_generator = torch.Generator().manual_seed(config.seed)
    uninterrupted = train_loop(
        uninterrupted_model, uninterrupted_optimizer, uninterrupted_generator,
        train_data, validation_data, config, deadline=deadline,
        best_step=0, best_validation_loss=initial_validation_loss, best_state=initial_state,
    )
    resume_error = max_parameter_error(resumed_model.state_dict(), uninterrupted_model.state_dict())
    if resume_error != 0.0:
        raise RuntimeError(f"checkpoint resume mismatch: max parameter error={resume_error}")

    final_train_loss = tiny.evaluate(resumed_model, train_data, config.block_size)
    final_validation_loss = tiny.evaluate(resumed_model, validation_data, config.block_size)
    final_test_loss = tiny.evaluate(resumed_model, test_data, config.block_size)
    if resumed["best_state"] is None:
        raise RuntimeError("最佳验证 checkpoint 不存在")
    best_model = tiny.TinyGPT(model_config)
    best_model.load_state_dict(resumed["best_state"])
    best_model.eval()
    best_train_loss = tiny.evaluate(best_model, train_data, config.block_size)
    best_test_loss = tiny.evaluate(best_model, test_data, config.block_size)
    sampling_generator = torch.Generator().manual_seed(config.seed + 1)
    greedy = tiny.generate(resumed_model, tokenizer, "the ", 64, greedy=True)
    sampled = tiny.generate(
        resumed_model, tokenizer, "the ", 64, temperature=0.8, top_k=8,
        generator=sampling_generator,
    )
    train_reference = "".join(tiny.TRAIN_DOCUMENTS)
    train_probe = completion_probe(resumed_model, tokenizer, tiny.TRAIN_DOCUMENTS)
    validation_probe = completion_probe(resumed_model, tokenizer, tiny.VALIDATION_DOCUMENTS)
    test_probe = completion_probe(resumed_model, tokenizer, tiny.TEST_DOCUMENTS)
    return {
        "tokenizer": tokenizer,
        "train_data": train_data,
        "validation_data": validation_data,
        "test_data": test_data,
        "model_config": model_config,
        "initial_train_loss": initial_train_loss,
        "initial_validation_loss": initial_validation_loss,
        "final_train_loss": final_train_loss,
        "final_validation_loss": final_validation_loss,
        "final_test_loss": final_test_loss,
        "history": resumed["history"],
        "best_step": resumed["best_step"],
        "best_validation_loss": resumed["best_validation_loss"],
        "best_train_loss": best_train_loss,
        "best_test_loss": best_test_loss,
        "best_state": resumed["best_state"],
        "resume_step": first["completed"],
        "resume_error": resume_error,
        "parameter_count": sum(parameter.numel() for parameter in resumed_model.parameters()),
        "train_windows": len(tiny.evaluation_windows(train_data, config.block_size)),
        "validation_windows": len(tiny.evaluation_windows(validation_data, config.block_size)),
        "test_windows": len(tiny.evaluation_windows(test_data, config.block_size)),
        "data_signature": signature,
        "greedy": greedy,
        "sampled": sampled,
        "greedy_train_fragment_chars": longest_common_fragment(greedy, train_reference),
        "sampled_train_fragment_chars": longest_common_fragment(sampled, train_reference),
        "train_completion_probe": train_probe,
        "validation_completion_probe": validation_probe,
        "test_completion_probe": test_probe,
        "elapsed_seconds": time.monotonic() - started,
        "completed_steps": resumed["completed"],
        "uninterrupted_steps": uninterrupted["completed"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--accum-steps", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-seconds", type=float, default=90.0)
    args = parser.parse_args()
    config = TrainConfig(
        steps=args.steps, micro_batch=args.micro_batch, accum_steps=args.accum_steps,
        block_size=args.block_size, learning_rate=args.lr, weight_decay=args.weight_decay,
        clip_norm=args.clip_norm, eval_every=args.eval_every, seed=args.seed,
        threads=args.threads, max_seconds=args.max_seconds,
    )
    try:
        result = train_with_resume(config)
    except (ValueError, TimeoutError) as error:
        parser.error(str(error))
    model_config = result["model_config"]
    print(f"python={sys.version.split()[0]} torch={torch.__version__} device=cpu threads={config.threads} seed={config.seed}")
    print(f"config: vocab={model_config.vocab_size} block={model_config.block_size} width={model_config.width} heads={model_config.heads} layers={model_config.layers} mlp_ratio={model_config.mlp_ratio}")
    print(f"optimizer: AdamW lr={config.learning_rate} weight_decay={config.weight_decay} clip_norm={config.clip_norm}")
    print(f"batch: micro={config.micro_batch} accum={config.accum_steps} effective={config.micro_batch * config.accum_steps} targets={config.micro_batch * config.accum_steps * config.block_size}")
    print(f"corpus: train_chars={len(result['train_data'])} validation_chars={len(result['validation_data'])} test_chars={len(result['test_data'])} unknown=0")
    print(f"evaluation_windows: train={result['train_windows']} validation={result['validation_windows']} test={result['test_windows']} reduction=token_mean")
    print(f"evaluation_targets: train={result['train_windows'] * (config.block_size - 1)} validation={result['validation_windows'] * (config.block_size - 1)} test={result['test_windows'] * (config.block_size - 1)} input_window={config.block_size - 1} target_window={config.block_size - 1}")
    print(f"parameters={result['parameter_count']} data_signature={result['data_signature']}")
    print("recipe: optimizer_state=AdamW constant_lr=True warmup=False cosine=False dropout=False deterministic_algorithms=True")
    print(f"step=0 train_loss={result['initial_train_loss']:.6f} validation_loss={result['initial_validation_loss']:.6f}")
    for row in result["history"][1:]:
        print(
            f"step={row['step']} train_loss={row['train_loss']:.6f} "
            f"validation_loss={row['validation_loss']:.6f} batch_loss={row['batch_loss']:.6f} "
            f"gradient_norm={row['gradient_norm']:.6f} lr={row['learning_rate']:.6f}"
        )
    print(f"final_train_loss={result['final_train_loss']:.6f} final_validation_loss={result['final_validation_loss']:.6f} final_test_loss={result['final_test_loss']:.6f}")
    print(f"best_step={result['best_step']} best_validation_loss={result['best_validation_loss']:.6f} best_train_loss={result['best_train_loss']:.6f} best_test_loss={result['best_test_loss']:.6f} test_used_only_after_training=True")
    print(f"final_gap: train_minus_validation={result['final_train_loss'] - result['final_validation_loss']:.6f} test_minus_train={result['final_test_loss'] - result['final_train_loss']:.6f}")
    print(f"checkpoint: resume_step={result['resume_step']} completed_steps={result['completed_steps']} uninterrupted_steps={result['uninterrupted_steps']} max_parameter_error={result['resume_error']:.1f} optimizer_and_rng_restored=True")
    print(f"generation: prompt='the ' new_characters=64 greedy={result['greedy']!r}")
    print(f"generation: prompt='the ' new_characters=64 temperature=0.8 top_k=8 sample_seed={config.seed + 1} sampled={result['sampled']!r}")
    print(f"generation_overlap: greedy_longest_train_fragment={result['greedy_train_fragment_chars']} sampled_longest_train_fragment={result['sampled_train_fragment_chars']} overlap_is_not_accuracy=True")
    for name, key in (("train", "train_completion_probe"), ("validation", "validation_completion_probe"), ("test", "test_completion_probe")):
        probe = result[key]
        print(f"completion_probe {name}: prompt_characters=12 exact={probe['exact']}/{probe['documents']} greedy_memorization_probe=True")
    print(f"elapsed_seconds={result['elapsed_seconds']:.3f} max_seconds={config.max_seconds:.1f}")


if __name__ == "__main__":
    main()
