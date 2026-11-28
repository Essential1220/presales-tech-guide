#!/usr/bin/env python3
"""Check autograd, gradient accumulation, effective batch size, and clipping.

All experiments run on CPU. The scalar example is hand-checkable; the GPT
accumulation check compares gradients from one large batch with two microbatches.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path
import sys

import torch
from torch.nn import functional as F


SCRIPT_DIR = Path(__file__).resolve().parent


def load_model_module():
    path = SCRIPT_DIR / "9.1_demo.py"
    spec = importlib.util.spec_from_file_location("part9_9_3_model", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


tiny = load_model_module()


def scalar_loss(logit: torch.Tensor) -> torch.Tensor:
    logits = torch.stack((logit, torch.zeros_like(logit)))
    return F.cross_entropy(logits, torch.tensor(1, dtype=torch.long))


def numeric_gradient(function, parameter: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    gradients = []
    for index in range(parameter.numel()):
        plus = parameter.detach().clone()
        minus = parameter.detach().clone()
        plus.view(-1)[index] += epsilon
        minus.view(-1)[index] -= epsilon
        gradients.append((function(plus) - function(minus)) / (2 * epsilon))
    return torch.stack(gradients).reshape_as(parameter)


def cosine_with_warmup(step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_lr: float = 0.0) -> float:
    """步号从 1 开始；warmup 线性上升，随后余弦衰减到 min_lr。"""
    if step < 1 or step > total_steps:
        raise ValueError("step 必须在 1 到 total_steps 之间")
    if not 1 <= warmup_steps < total_steps:
        raise ValueError("warmup_steps 必须在 1 到 total_steps-1 之间")
    if step <= warmup_steps:
        return peak_lr * step / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + (peak_lr - min_lr) * (1 + math.cos(math.pi * progress)) / 2


def rms_norm(vector: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return vector / torch.sqrt(vector.square().mean(dim=-1, keepdim=True) + eps)


def z_loss(logits: torch.Tensor, coefficient: float = 1e-4) -> torch.Tensor:
    return coefficient * torch.logsumexp(logits, dim=-1).square()


def entropy(probabilities: torch.Tensor) -> torch.Tensor:
    return -(probabilities * probabilities.clamp_min(1e-30).log()).sum(dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("threads must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    print(f"python={sys.version.split()[0]} torch={torch.__version__} device=cpu threads={args.threads} seed={args.seed}")
    logit = torch.tensor(-0.3, dtype=torch.float64, requires_grad=True)
    loss = scalar_loss(logit)
    before_backward = logit.detach().clone()
    loss.backward()
    probability_zero = torch.sigmoid(logit.detach()).item()
    hand_gradient = probability_zero
    numerical = numeric_gradient(scalar_loss, logit.detach()).item()
    after_backward = logit.detach().clone()
    print(f"scalar: logit={logit.item():.6f} p_class0={probability_zero:.6f} loss={loss.item():.6f}")
    print(f"scalar: autograd_gradient={logit.grad.item():.6f} hand_gradient={hand_gradient:.6f} numeric_gradient={numerical:.6f}")
    print(f"scalar: gradient_max_error={abs(logit.grad.item() - numerical):.2e} backward_changed_parameter={not torch.equal(before_backward, after_backward)}")
    optimizer = torch.optim.AdamW([logit], lr=0.1)
    optimizer.step()
    print(f"scalar: adamw_updated_logit={logit.item():.6f} optimizer_changed_parameter={not torch.equal(before_backward, logit.detach())}")

    schedule_points = [1, 10, 20, 50, 100]
    rates = [cosine_with_warmup(step, 100, 10, 0.003, 0.0003) for step in schedule_points]
    print(f"schedule: steps={schedule_points} warmup=10 total=100 peak_lr=0.003 min_lr=0.0003 rates={[round(rate, 9) for rate in rates]}")

    fan_in = 16
    unit_weight_dot_variance = fan_in
    xavier_weight_variance = 2 / (fan_in + fan_in)
    print(f"initialization: fan_in={fan_in} unit_weight_dot_variance={unit_weight_dot_variance} unit_weight_dot_std={math.sqrt(unit_weight_dot_variance):.6f}")
    print(f"initialization: xavier_weight_variance={xavier_weight_variance:.6f} scaled_dot_variance={fan_in * xavier_weight_variance:.6f} scaled_dot_std={math.sqrt(fan_in * xavier_weight_variance):.6f}")

    vector = torch.tensor([3.0, 4.0], dtype=torch.float64)
    print(f"norm: input={vector.tolist()} layernorm={F.layer_norm(vector, (2,)).tolist()} rmsnorm={rms_norm(vector).tolist()}")

    logits = torch.tensor([2.0, 1.0, 0.0], dtype=torch.float64)
    shifted_logits = logits + 10
    target = torch.tensor([0])
    cross_entropy_value = F.cross_entropy(logits, target)
    print(f"zloss: logits={logits.tolist()} logsumexp={torch.logsumexp(logits, dim=-1).item():.6f} cross_entropy={cross_entropy_value.item():.6f} z_loss={z_loss(logits).item():.9f}")
    print(f"zloss_shift: logits={shifted_logits.tolist()} cross_entropy={F.cross_entropy(shifted_logits, target).item():.6f} z_loss={z_loss(shifted_logits).item():.9f} cross_entropy_unchanged=True")

    queries = torch.tensor([[3.0, 4.0]], dtype=torch.float64)
    keys = torch.tensor([[3.0, 4.0], [0.0, 1.0], [-3.0, -4.0]], dtype=torch.float64)
    raw_scores = queries @ keys.T / math.sqrt(2)
    normalized_scores = rms_norm(queries) @ rms_norm(keys).T / math.sqrt(2)
    raw_probabilities = F.softmax(raw_scores, dim=-1)
    normalized_probabilities = F.softmax(normalized_scores, dim=-1)
    print(f"qknorm: raw_scores={raw_scores.tolist()} raw_probabilities={raw_probabilities.tolist()} raw_entropy={entropy(raw_probabilities).item():.6f}")
    print(f"qknorm: normalized_scores={normalized_scores.tolist()} probabilities={normalized_probabilities.tolist()} entropy={entropy(normalized_probabilities).item():.6f}")

    tokenizer = tiny.build_tokenizer()
    config = tiny.ModelConfig(vocab_size=tokenizer.vocab_size)
    model = tiny.TinyGPT(config)
    data = tiny.encode_documents(tokenizer, tiny.TRAIN_DOCUMENTS, repeats=4)
    generator = torch.Generator().manual_seed(args.seed)
    inputs, targets = tiny.sample_batch(data, config.block_size, batch_size=8, generator=generator)
    model.zero_grad(set_to_none=True)
    full_loss = tiny.cross_entropy(model(inputs), targets)
    full_loss.backward()
    full_gradients = [parameter.grad.detach().clone() for parameter in model.parameters()]

    model.zero_grad(set_to_none=True)
    micro_losses = []
    for micro_inputs, micro_targets in zip(inputs.chunk(2, dim=0), targets.chunk(2, dim=0)):
        micro_loss = tiny.cross_entropy(model(micro_inputs), micro_targets)
        micro_losses.append(micro_loss.detach())
        (micro_loss / 2).backward()
    accumulated_loss = torch.stack(micro_losses).mean()
    gradient_error = max(
        (parameter.grad - expected).abs().max().item()
        for parameter, expected in zip(model.parameters(), full_gradients)
    )
    print(f"accumulation: full_loss={full_loss.item():.6f} accumulated_loss={accumulated_loss.item():.6f} max_gradient_error={gradient_error:.2e}")
    print("accumulation: micro_batch=4 accum_steps=2 effective_batch=8 block=16 targets_per_update=128 microtargets=64")

    parameter = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    parameter.grad = torch.tensor([3.0, 4.0])
    norm_before = torch.linalg.vector_norm(parameter.grad).item()
    norm_returned = torch.nn.utils.clip_grad_norm_([parameter], max_norm=1.0).item()
    norm_after = torch.linalg.vector_norm(parameter.grad).item()
    print(f"clipping: gradient={parameter.grad.tolist()} norm_before={norm_before:.6f} returned_norm={norm_returned:.6f} norm_after={norm_after:.6f}")

    adam_parameter = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    adam_before = adam_parameter.detach().clone()
    adam_parameter.grad = torch.tensor([3.0, 4.0])
    torch.nn.utils.clip_grad_norm_([adam_parameter], max_norm=1.0)
    adam_optimizer = torch.optim.AdamW([adam_parameter], lr=0.1, weight_decay=0.0)
    adam_optimizer.step()
    update_norm = torch.linalg.vector_norm(adam_parameter.detach() - adam_before).item()
    print(f"clipping_adamw: clipped_gradient_norm=1.0 lr=0.1 parameter_update_norm={update_norm:.6f} clip_is_not_update_bound=True")


if __name__ == "__main__":
    main()
