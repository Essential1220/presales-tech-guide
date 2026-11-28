#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Train a character-level GPT on CPU or CUDA using a built-in repeated corpus.

This checks the training/generation loop, not generalization to unseen text.
"""
from __future__ import annotations

import argparse
import math
import random

import torch
from torch import nn
from torch.nn import functional as F

CORPUS = (
    "small models learn patterns. "
    "a tiny gpt predicts the next character. "
    "loss falls when training works. "
    "keep the seed and compare the curve. "
) * 24


class CausalAttention(nn.Module):
    def __init__(self, width: int, heads: int, block_size: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.head_width = width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(block_size, block_size, dtype=torch.bool)).view(
                1, 1, block_size, block_size
            ),
            persistent=False,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch, steps, width = inputs.shape
        queries, keys, values = self.qkv(inputs).chunk(3, dim=-1)
        shape = (batch, steps, self.heads, self.head_width)
        queries, keys, values = (part.view(shape).transpose(1, 2) for part in (queries, keys, values))
        scores = (queries @ keys.transpose(-2, -1)) / math.sqrt(self.head_width)
        scores = scores.masked_fill(~self.causal_mask[:, :, :steps, :steps], float("-inf"))
        weights = F.softmax(scores, dim=-1)
        merged = (weights @ values).transpose(1, 2).contiguous().view(batch, steps, width)
        return self.projection(merged)


class Block(nn.Module):
    def __init__(self, width: int, heads: int, block_size: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = CausalAttention(width, heads, block_size)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = inputs + self.attention(self.norm1(inputs))
        return inputs + self.mlp(self.norm2(inputs))


class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int, block_size: int, width: int = 32, heads: int = 2) -> None:
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.position_embedding = nn.Embedding(block_size, width)
        self.block = Block(width, heads, block_size)
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        steps = token_ids.shape[1]
        if steps > self.block_size:
            raise ValueError("sequence is longer than block_size")
        positions = torch.arange(steps, device=token_ids.device)
        hidden = self.token_embedding(token_ids) + self.position_embedding(positions)
        return self.output(self.norm(self.block(hidden)))


def sample_batch(
    data: torch.Tensor, block_size: int, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample contiguous windows with next-token targets on data's device."""
    if block_size <= 0 or batch_size <= 0:
        raise ValueError("block_size and batch_size must be positive")
    if len(data) <= block_size:
        raise ValueError("block_size must be smaller than data length")
    starts = torch.randint(len(data) - block_size, (batch_size,), device=data.device)
    positions = starts[:, None] + torch.arange(block_size, device=data.device)
    return data[positions], data[positions + 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.block_size, args.threads) <= 0:
        parser.error("steps, batch-size, block-size and threads must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be finite and positive")
    if args.block_size >= len(CORPUS):
        parser.error("block-size must be smaller than corpus length")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable; install CUDA-enabled PyTorch and check the GPU driver")
    device = torch.device(args.device)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    chars = sorted(set(CORPUS))
    stoi = {char: index for index, char in enumerate(chars)}
    itos = chars
    data = torch.tensor([stoi[char] for char in CORPUS], dtype=torch.long, device=device)
    model = TinyGPT(len(chars), args.block_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    first_loss = 0.0
    final_loss = 0.0
    for step in range(1, args.steps + 1):
        inputs, targets = sample_batch(data, args.block_size, args.batch_size)
        logits = model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, len(chars)), targets.reshape(-1))
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"non-finite loss at step={step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all().item():
                raise RuntimeError(f"non-finite gradient at step={step}: {name}")
        optimizer.step()
        final_loss = loss.item()
        if step == 1:
            first_loss = final_loss
        if step == 1 or step % 20 == 0 or step == args.steps:
            print(f"step={step} loss={final_loss:.4f}")

    model.eval()
    context = torch.tensor([[stoi["s"]]], dtype=torch.long, device=device)
    generated: list[str] = []
    with torch.no_grad():
        for _ in range(48):
            logits = model(context[:, -args.block_size :])
            probabilities = F.softmax(logits[:, -1, :], dim=-1)
            next_id = torch.multinomial(probabilities, num_samples=1)
            generated.append(itos[next_id.item()])
            context = torch.cat([context, next_id], dim=1)
    print(f"device={device.type} seed={args.seed} initial_loss={first_loss:.4f} final_loss={final_loss:.4f}")
    print("sample=" + repr("".join(generated)))


if __name__ == "__main__":
    main()
