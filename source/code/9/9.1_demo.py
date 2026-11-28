#!/usr/bin/env python3
"""观察字节级 BPE，并检查字符级袖珍 GPT 的标签、形状和参数。

内置语料，全程 CPU；生成文本只用于检查流程，不证明语言能力。
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import math
import re
import sys
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F


BPE_CORPUS = (
    "小模型先学会预测下一个 token。\n",
    "token 来自文本，模型读取 token 的编号。\n",
    "常见片段会合并，罕见片段继续拆分。\n",
    "训练要保留验证集，测试集最后再打开。\n",
    "the cat sat on the mat.\n",
    "we read a book in the park.\n",
)
BPE_OOV_TEXT = "训练时没见过的字与 emoji：龘、🧪、🚀"
# 教学用预切分：字母、数字、每个汉字、空白、下划线及其他字符分开。
# 这不是某个真实模型Tokenizer的完整正则，也不把特殊标记混进普通字节。
BPE_PATTERN = re.compile(r"[A-Za-z]+|[0-9]+|[\u3400-\u9fff]|_|\s+|[^\w\s]|\w")


def pretokenize(text: str) -> list[str]:
    pieces = BPE_PATTERN.findall(text)
    if "".join(pieces) != text:
        raise ValueError("教学预切分必须覆盖全部原文")
    return pieces


def merge_word(word: tuple[bytes, ...], pair: tuple[bytes, bytes]) -> tuple[bytes, ...]:
    merged: list[bytes] = []
    index = 0
    while index < len(word):
        if index + 1 < len(word) and word[index] == pair[0] and word[index + 1] == pair[1]:
            merged.append(pair[0] + pair[1])
            index += 2
        else:
            merged.append(word[index])
            index += 1
    return tuple(merged)


class ByteBPETokenizer:
    """保留全部 256 个字节编号，合并规则按训练顺序具有固定优先级。"""

    def __init__(self, merges: Iterable[tuple[bytes, bytes]]) -> None:
        self.merges = tuple(merges)
        self.ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self.token_to_id = {bytes([value]): value for value in range(256)}
        for left, right in self.merges:
            token = left + right
            if token not in self.token_to_id:
                self.token_to_id[token] = len(self.token_to_id)
        self.id_to_token = {index: token for token, index in self.token_to_id.items()}
        if set(self.id_to_token) != set(range(len(self.id_to_token))):
            raise ValueError("token 编号必须连续")

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def encode_with_pieces(self, text: str) -> tuple[list[int], tuple[bytes, ...]]:
        pieces = tuple(
            token
            for piece in pretokenize(text)
            for token in self._encode_piece(piece)
        )
        return [self.token_to_id[token] for token in pieces], pieces

    def _encode_piece(self, piece: str) -> tuple[bytes, ...]:
        word = tuple(bytes([value]) for value in piece.encode("utf-8"))
        for pair in self.merges:
            word = merge_word(word, pair)
        return word

    def encode(self, text: str) -> list[int]:
        return [
            self.token_to_id[token]
            for piece in pretokenize(text)
            for token in self._encode_piece(piece)
        ]

    def decode(self, token_ids: Iterable[int]) -> str:
        payload = b"".join(self.id_to_token[int(token_id)] for token_id in token_ids)
        return payload.decode("utf-8")


def train_byte_bpe(documents: Iterable[str], num_merges: int) -> ByteBPETokenizer:
    if num_merges < 0:
        raise ValueError("合并次数不能为负数")
    counts: Counter[str] = Counter()
    for document in documents:
        counts.update(pretokenize(document))
    words = [
        (tuple(bytes([value]) for value in piece.encode("utf-8")), count)
        for piece, count in counts.items()
    ]
    merges: list[tuple[bytes, bytes]] = []
    for _ in range(num_merges):
        pair_counts: Counter[tuple[bytes, bytes]] = Counter()
        for word, count in words:
            for pair in zip(word, word[1:]):
                pair_counts[pair] += count
        if not pair_counts:
            break
        # 同频时选字节字典序较小的一对，避免哈希遍历顺序改变结果。
        pair = min(pair_counts, key=lambda item: (-pair_counts[item], item))
        merges.append(pair)
        words = [(merge_word(word, pair), count) for word, count in words]
    return ByteBPETokenizer(merges)


TRAIN_DOCUMENTS = (
    "the cat sat on the mat.\n",
    "the dog ran to the park.\n",
    "a small bird saw the cat.\n",
    "we read a book in the park.\n",
    "the cat saw a small dog.\n",
    "the dog sat near the bird.\n",
    "we read the book again.\n",
    "a bird flew to the mat.\n",
)
VALIDATION_DOCUMENTS = (
    "the cat sat near the dog.\n",
    "a small bird saw the dog.\n",
    "we read a book near the mat.\n",
    "the bird flew to the park.\n",
)
TEST_DOCUMENTS = (
    "a dog saw a small bird.\n",
    "the cat read a book again.\n",
)


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    block_size: int = 16
    width: int = 16
    heads: int = 2
    layers: int = 2
    mlp_ratio: int = 4


class CharTokenizer:
    """A reversible character tokenizer fitted on training text only."""

    def __init__(self, documents: Iterable[str]) -> None:
        text = "".join(documents)
        self.itos = tuple(sorted(set(text)))
        self.stoi = {token: index for index, token in enumerate(self.itos)}
        if not self.itos:
            raise ValueError("tokenizer training text is empty")

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        unknown = sorted(set(text) - set(self.itos))
        if unknown:
            raise ValueError(f"characters outside the training vocabulary: {unknown!r}")
        return [self.stoi[character] for character in text]

    def decode(self, token_ids: Iterable[int]) -> str:
        return "".join(self.itos[int(token_id)] for token_id in token_ids)


class CausalAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.width % config.heads:
            raise ValueError("width must be divisible by heads")
        self.heads = config.heads
        self.head_width = config.width // config.heads
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=False)
        self.projection = nn.Linear(config.width, config.width, bias=False)
        mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, config.block_size, config.block_size), persistent=False)

    def forward(self, inputs: torch.Tensor, return_weights: bool = False):
        batch, steps, width = inputs.shape
        queries, keys, values = self.qkv(inputs).chunk(3, dim=-1)
        shape = (batch, steps, self.heads, self.head_width)
        queries, keys, values = (
            part.reshape(shape).transpose(1, 2) for part in (queries, keys, values)
        )
        scores = (queries @ keys.transpose(-2, -1)) / math.sqrt(self.head_width)
        scores = scores.masked_fill(
            ~self.causal_mask[:, :, :steps, :steps], float("-inf")
        )
        weights = F.softmax(scores, dim=-1)
        merged = (weights @ values).transpose(1, 2).contiguous().reshape(batch, steps, width)
        output = self.projection(merged)
        if return_weights:
            return output, weights
        return output


class Block(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.width)
        self.attention = CausalAttention(config)
        self.norm2 = nn.LayerNorm(config.width)
        hidden_width = config.mlp_ratio * config.width
        self.mlp = nn.Sequential(
            nn.Linear(config.width, hidden_width, bias=False),
            nn.GELU(),
            nn.Linear(hidden_width, config.width, bias=False),
        )

    def forward(self, inputs: torch.Tensor, return_attention: bool = False):
        attended, weights = self.attention(self.norm1(inputs), return_weights=True)
        hidden = inputs + attended
        hidden = hidden + self.mlp(self.norm2(hidden))
        if return_attention:
            return hidden, weights
        return hidden


class TinyGPT(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)
        self.position_embedding = nn.Embedding(config.block_size, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.final_norm = nn.LayerNorm(config.width)
        self.output = nn.Linear(config.width, config.vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor, return_trace: bool = False):
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, steps]")
        steps = token_ids.shape[1]
        if not 0 < steps <= self.config.block_size:
            raise ValueError("steps must be positive and no larger than block_size")
        positions = torch.arange(steps, device=token_ids.device)
        token_vectors = self.token_embedding(token_ids)
        position_vectors = self.position_embedding(positions)
        hidden = token_vectors + position_vectors
        trace: dict[str, tuple[int, ...]] = {
            "token_ids": tuple(token_ids.shape),
            "token_embeddings": tuple(token_vectors.shape),
            "position_embeddings": tuple(position_vectors.shape),
            "embedded_sum": tuple(hidden.shape),
        }
        attention_weights = []
        for index, block in enumerate(self.blocks, start=1):
            hidden, weights = block(hidden, return_attention=True)
            trace[f"block_{index}_output"] = tuple(hidden.shape)
            trace[f"block_{index}_attention_weights"] = tuple(weights.shape)
            attention_weights.append(weights)
        hidden = self.final_norm(hidden)
        trace["final_norm"] = tuple(hidden.shape)
        logits = self.output(hidden)
        trace["logits"] = tuple(logits.shape)
        if return_trace:
            return logits, trace, attention_weights
        return logits


def build_tokenizer() -> CharTokenizer:
    return CharTokenizer(TRAIN_DOCUMENTS)


def encode_documents(tokenizer: CharTokenizer, documents: Iterable[str], repeats: int = 1) -> torch.Tensor:
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    text = "".join(documents) * repeats
    return torch.tensor(tokenizer.encode(text), dtype=torch.long)


def shifted_window(data: torch.Tensor, start: int, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    if block_size <= 0 or start < 0 or start + block_size >= len(data):
        raise ValueError("window must be positive, in range, and leave one target token")
    return data[start : start + block_size], data[start + 1 : start + block_size + 1]


def sample_batch(
    data: torch.Tensor,
    block_size: int,
    batch_size: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if block_size <= 0 or batch_size <= 0:
        raise ValueError("block_size and batch_size must be positive")
    if len(data) <= block_size:
        raise ValueError("block_size must be smaller than data length")
    starts = torch.randint(
        len(data) - block_size, (batch_size,), device=data.device, generator=generator
    )
    offsets = torch.arange(block_size, device=data.device)
    positions = starts[:, None] + offsets
    return data[positions], data[positions + 1]


def evaluation_windows(data: torch.Tensor, block_size: int) -> torch.Tensor:
    if block_size < 2 or len(data) < block_size:
        raise ValueError("evaluation block_size must be at least 2 and fit in data")
    starts = range(0, len(data) - block_size + 1, block_size)
    windows = torch.stack([data[start : start + block_size] for start in starts])
    return windows


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if logits.shape[:2] != targets.shape:
        raise ValueError("logits and targets must both have shape [batch, steps]")
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


def parameter_breakdown(model: TinyGPT) -> dict[str, int]:
    def count(prefix: str) -> int:
        return sum(parameter.numel() for name, parameter in model.named_parameters() if name.startswith(prefix))

    result = {
        "token_embedding": count("token_embedding."),
        "position_embedding": count("position_embedding."),
        "final_norm": count("final_norm."),
        "output": count("output."),
    }
    for index in range(model.config.layers):
        prefix = f"blocks.{index}."
        result[f"block_{index + 1}_attention"] = count(prefix + "attention.")
        result[f"block_{index + 1}_mlp"] = count(prefix + "mlp.")
        result[f"block_{index + 1}_norms"] = count(prefix + "norm1.") + count(prefix + "norm2.")
    return result


def parameter_count(config: ModelConfig) -> int:
    """Closed-form count for this bias-free projection, unshared-embedding model."""
    width = config.width
    per_block = (4 + 2 * config.mlp_ratio) * width * width + 4 * width
    return (
        config.vocab_size * width
        + config.block_size * width
        + config.layers * per_block
        + 2 * width
        + config.vocab_size * width
    )


@torch.no_grad()
def evaluate(model: TinyGPT, data: torch.Tensor, block_size: int) -> float:
    model.eval()
    windows = evaluation_windows(data, block_size)
    inputs, targets = windows[:, :-1], windows[:, 1:]
    return cross_entropy(model(inputs), targets).item()


def generate(
    model: TinyGPT,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_characters: int,
    *,
    greedy: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> str:
    if max_new_characters < 0:
        raise ValueError("max_new_characters must be nonnegative")
    if not greedy and temperature <= 0:
        raise ValueError("sampling temperature must be positive")
    if top_k is not None and not 1 <= top_k <= tokenizer.vocab_size:
        raise ValueError("top_k must be between 1 and vocab_size")
    model.eval()
    context = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    generated: list[int] = []
    with torch.no_grad():
        for _ in range(max_new_characters):
            window = context[:, -model.config.block_size :]
            logits = model(window)[:, -1, :]
            if greedy:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                scaled = logits / temperature
                if top_k is not None:
                    candidates, candidate_ids = scaled.topk(top_k, dim=-1)
                    probabilities = F.softmax(candidates, dim=-1)
                    local_id = torch.multinomial(probabilities, num_samples=1, generator=generator)
                    next_id = candidate_ids.gather(1, local_id)
                else:
                    probabilities = F.softmax(scaled, dim=-1)
                    next_id = torch.multinomial(probabilities, num_samples=1, generator=generator)
            generated.append(next_id.item())
            context = torch.cat((context, next_id), dim=1)
    return tokenizer.decode(generated)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merges", type=int, default=12, help="教学 BPE 的合并次数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.merges < 0:
        parser.error("merges must be nonnegative")
    if args.threads <= 0:
        parser.error("threads must be positive")

    bpe_text = "".join(BPE_CORPUS)
    bpe = train_byte_bpe(BPE_CORPUS, args.merges)
    encoded = bpe.encode(bpe_text)
    byte_count = len(bpe_text.encode("utf-8"))
    print(f"python={sys.version.split()[0]} torch={torch.__version__} device=cpu threads={args.threads} seed={args.seed}")
    print(f"bpe: merges={len(bpe.merges)} base_bytes=256 vocab={bpe.vocab_size} bytes={byte_count} tokens={len(encoded)} compression={byte_count / len(encoded):.6f}x")
    for rank, (left, right) in enumerate(bpe.merges[:5], start=1):
        print(f"bpe_merge rank={rank} pair={(left, right)!r} frequency_order=deterministic")
    example = "小模型 token 🧪"
    example_ids, example_pieces = bpe.encode_with_pieces(example)
    print(f"bpe_example text={example!r} ids={example_ids}")
    print(f"bpe_example pieces={example_pieces!r}")
    print(f"bpe_train_roundtrip={bpe.decode(encoded) == bpe_text} oov_roundtrip={bpe.decode(bpe.encode(BPE_OOV_TEXT)) == BPE_OOV_TEXT}")

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    tokenizer = build_tokenizer()
    config = ModelConfig(vocab_size=tokenizer.vocab_size)
    data = encode_documents(tokenizer, TRAIN_DOCUMENTS)
    model = TinyGPT(config).eval()
    inputs, targets = shifted_window(data, start=3, block_size=config.block_size)
    batch_inputs = torch.stack((inputs, shifted_window(data, 17, config.block_size)[0]))
    batch_targets = torch.stack((targets, shifted_window(data, 17, config.block_size)[1]))
    logits, trace, weights_by_block = model(batch_inputs, return_trace=True)

    print(f"python={sys.version.split()[0]} torch={torch.__version__} device=cpu threads={args.threads} seed={args.seed}")
    print(f"config: vocab={config.vocab_size} block={config.block_size} width={config.width} heads={config.heads} layers={config.layers} mlp_ratio={config.mlp_ratio}")
    print(f"train_chars={len(data)} train_documents={len(TRAIN_DOCUMENTS)} tokenizer=character")
    print(f"input={tokenizer.decode(inputs.tolist())!r}")
    print(f"target={tokenizer.decode(targets.tolist())!r}")
    print(f"shifted_exact={torch.equal(targets, torch.cat((inputs[1:], data[3 + config.block_size : 4 + config.block_size])))}")
    print(f"batch_shapes: inputs={tuple(batch_inputs.shape)} targets={tuple(batch_targets.shape)}")
    for name, shape in trace.items():
        print(f"shape {name}={shape}")
    with torch.no_grad():
        first_block = model.blocks[0]
        positions = torch.arange(config.block_size)
        embedded = model.token_embedding(batch_inputs) + model.position_embedding(positions)
        qkv = first_block.attention.qkv(first_block.norm1(embedded))
        heads = qkv.chunk(3, dim=-1)[0].reshape(2, 16, config.heads, first_block.attention.head_width).transpose(1, 2)
        mlp_hidden = first_block.mlp[0](embedded)
    print(f"shape attention_qkv={tuple(qkv.shape)} attention_heads={tuple(heads.shape)} mlp_hidden={tuple(mlp_hidden.shape)}")
    print(f"shape cross_entropy_matrix={tuple(logits.reshape(-1, config.vocab_size).shape)}")
    future_weight_sum = sum(torch.triu(weights, diagonal=1).sum().item() for weights in weights_by_block)
    row_sum_error = max((weights.sum(dim=-1) - 1).abs().max().item() for weights in weights_by_block)
    print(f"causal_future_weight_sum={future_weight_sum:.1f} attention_row_sum_max_error={row_sum_error:.2e}")
    original = batch_inputs[:1].clone()
    changed = original.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % config.vocab_size
    before = model(original)
    after = model(changed)
    prefix_error = (before[:, :4] - after[:, :4]).abs().max().item()
    print(f"future_change_prefix_logits_max_error={prefix_error:.1f}")
    for name, count in parameter_breakdown(model).items():
        print(f"parameters {name}={count}")
    total = sum(parameter.numel() for parameter in model.parameters())
    print(f"parameters_total={total} formula={parameter_count(config)} match={total == parameter_count(config)}")
    initial_loss = cross_entropy(logits, batch_targets).item()
    print(f"fixed_window_initial_loss={initial_loss:.6f} uniform_reference_ln_vocab={math.log(config.vocab_size):.6f}")


if __name__ == "__main__":
    main()
