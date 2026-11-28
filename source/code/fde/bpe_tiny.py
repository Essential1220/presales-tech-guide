#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""A tiny byte-level BPE demo; no downloads and no output files."""
from __future__ import annotations

import argparse
import random
import re
from collections import Counter
from pathlib import Path

END = b"\xff</w>"  # Invalid UTF-8 marker: it cannot collide with real text bytes.
TEXT = (
    "小小分词器把文字变成模型能读的编号。 "
    "BPE 从字节开始，反复合并最常见的相邻符号。 "
    "机器学习让重复片段变成一个 token。 "
) * 12


def word_symbols(word: str) -> tuple[bytes, ...]:
    return tuple(bytes([value]) for value in word.encode("utf-8")) + (END,)


def pair_counts(words: Counter[tuple[bytes, ...]]) -> Counter[tuple[bytes, bytes]]:
    counts: Counter[tuple[bytes, bytes]] = Counter()
    for symbols, frequency in words.items():
        for pair in zip(symbols, symbols[1:]):
            counts[pair] += frequency
    return counts


def merge_words(
    words: Counter[tuple[bytes, ...]], pair: tuple[bytes, bytes]
) -> Counter[tuple[bytes, ...]]:
    merged: Counter[tuple[bytes, ...]] = Counter()
    for symbols, frequency in words.items():
        output: list[bytes] = []
        index = 0
        while index < len(symbols):
            if index + 1 < len(symbols) and symbols[index : index + 2] == pair:
                output.append(pair[0] + pair[1])
                index += 2
            else:
                output.append(symbols[index])
                index += 1
        merged[tuple(output)] += frequency
    return merged


def train(text: str, merges_count: int) -> tuple[list[tuple[bytes, bytes]], list[bytes]]:
    words: Counter[tuple[bytes, ...]] = Counter()
    for word in re.findall(r"[^\s]+", text):
        words[word_symbols(word)] += 1
    merges: list[tuple[bytes, bytes]] = []
    for _ in range(merges_count):
        counts = pair_counts(words)
        if not counts:
            break
        # The secondary key makes ties deterministic across Python runs.
        best = max(counts, key=lambda pair: (counts[pair], pair))
        if counts[best] < 2:
            break
        merges.append(best)
        words = merge_words(words, best)
    vocabulary = [bytes([value]) for value in range(256)] + [END]
    vocabulary.extend(left + right for left, right in merges)
    return merges, vocabulary


def encode_word(word: str, ranks: dict[tuple[bytes, bytes], int]) -> list[bytes]:
    symbols = list(word_symbols(word))
    while len(symbols) > 1:
        candidates = [
            (ranks[pair], index)
            for index, pair in enumerate(zip(symbols, symbols[1:]))
            if pair in ranks
        ]
        if not candidates:
            break
        _, index = min(candidates)
        symbols[index : index + 2] = [symbols[index] + symbols[index + 1]]
    return symbols


def encode(text: str, ranks: dict[tuple[bytes, bytes], int]) -> list[bytes]:
    tokens: list[bytes] = []
    for part in re.findall(r"\s+|[^\s]+", text):
        if part.isspace():
            tokens.extend(bytes([value]) for value in part.encode("utf-8"))
        else:
            tokens.extend(encode_word(part, ranks))
    return tokens


def decode(tokens: list[bytes]) -> str:
    return b"".join(
        token[: -len(END)] if token.endswith(END) else token for token in tokens
    ).decode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merges", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--text-file", type=Path, help="Optional UTF-8 training text")
    args = parser.parse_args()
    if args.merges < 0:
        parser.error("--merges must be non-negative")
    random.seed(args.seed)  # BPE itself is deterministic; keep the demo convention.
    text = args.text_file.read_text(encoding="utf-8") if args.text_file else TEXT
    if not text:
        parser.error("training text must not be empty")

    merges, vocabulary = train(text, args.merges)
    ranks = {pair: index for index, pair in enumerate(merges)}
    token_ids = {token: index for index, token in enumerate(vocabulary)}
    tokens = encode(text, ranks)
    restored = decode(tokens)
    raw_bytes = len(text.encode("utf-8"))
    print(f"seed={args.seed} merges={len(merges)} vocab_size={len(vocabulary)}")
    print(f"raw_bytes={raw_bytes} token_count={len(tokens)}")
    print(f"compression={raw_bytes / max(1, len(tokens)):.2f}x roundtrip={restored == text}")
    print("sample_ids=" + repr([token_ids[token] for token in tokens[:24]]))
    if restored != text:
        raise RuntimeError("BPE round-trip failed")


if __name__ == "__main__":
    main()
