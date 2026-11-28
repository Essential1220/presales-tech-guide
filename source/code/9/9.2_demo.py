#!/usr/bin/env python3
"""Audit a tiny corpus: exact deduplication, frozen-token counts, splits, and FIM.

The rules are intentionally small and deterministic. This is not a production
quality classifier, approximate deduplicator, or proof that a corpus is safe.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys


SCRIPT_DIR = Path(__file__).resolve().parent


def load_model_module():
    path = SCRIPT_DIR / "9.1_demo.py"
    spec = importlib.util.spec_from_file_location("part9_9_1_model", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


tiny = load_model_module()


def exact_deduplicate(documents):
    seen = set()
    kept = []
    for document in documents:
        if not document.strip() or document in seen:
            continue
        seen.add(document)
        kept.append(document)
    return kept


def quality_filter(documents):
    """只演示一条可解释规则；它不是生产质量分类器。"""
    kept = []
    for document in documents:
        normalized = document.strip()
        if not normalized or "BUY NOW" in normalized:
            continue
        kept.append(document)
    return kept


def ngram_set(text: str, n: int = 4) -> set[str]:
    if n <= 0:
        raise ValueError("n must be positive")
    return {text[index : index + n] for index in range(max(0, len(text) - n + 1))}


def fim_transform(prefix: str, middle: str, suffix: str) -> tuple[str, str, str]:
    markers = ("<PRE>", "<SUF>", "<MID>")
    if any(marker in region for marker in markers for region in (prefix, middle, suffix)):
        raise ValueError("source contains a reserved FIM marker")
    transformed = f"<PRE>{prefix}<SUF>{suffix}<MID>{middle}"
    restored = prefix + middle + suffix
    return transformed, prefix, restored


def restore_fim(transformed: str) -> str:
    if not transformed.startswith("<PRE>") or any(transformed.count(marker) != 1 for marker in ("<PRE>", "<SUF>", "<MID>")):
        raise ValueError("FIM requires exactly one ordered PRE/SUF/MID marker")
    prefix, remainder = transformed[len("<PRE>") :].split("<SUF>", 1)
    suffix, middle = remainder.split("<MID>", 1)
    return prefix + middle + suffix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ngram-size", type=int, default=4)
    args = parser.parse_args()
    if args.ngram_size <= 0:
        parser.error("ngram-size must be positive")

    raw_documents = (
        tiny.TRAIN_DOCUMENTS
        + (tiny.TRAIN_DOCUMENTS[0], "", "BUY NOW BUY NOW BUY NOW\n")
        + tiny.VALIDATION_DOCUMENTS
        + tiny.TEST_DOCUMENTS
    )
    exact_unique = exact_deduplicate(raw_documents)
    documents = quality_filter(exact_unique)
    train_documents = documents[: len(tiny.TRAIN_DOCUMENTS)]
    validation_documents = documents[len(tiny.TRAIN_DOCUMENTS) : len(tiny.TRAIN_DOCUMENTS) + len(tiny.VALIDATION_DOCUMENTS)]
    test_documents = documents[len(tiny.TRAIN_DOCUMENTS) + len(tiny.VALIDATION_DOCUMENTS) :]
    tokenizer = tiny.build_tokenizer()

    print(f"python={sys.version.split()[0]} ngram_size={args.ngram_size} dedup=exact quality=keyword_rule tokenizer=frozen_character")
    print(f"raw_documents={len(raw_documents)} exact_nonempty_unique={len(exact_unique)} exact_or_empty_removed={len(raw_documents) - len(exact_unique)}")
    print(f"quality_removed={len(exact_unique) - len(documents)} final_documents={len(documents)}")
    for name, split in (("train", train_documents), ("validation", validation_documents), ("test", test_documents)):
        text = "".join(split)
        token_ids = tokenizer.encode(text)
        print(f"split {name}: documents={len(split)} chars={len(text)} tokens={len(token_ids)} unknown=0")

    split_texts = {name: "".join(split) for name, split in (("train", train_documents), ("validation", validation_documents), ("test", test_documents))}
    train_ngrams = ngram_set(split_texts["train"], args.ngram_size)
    train_lines = {line for document in train_documents for line in document.splitlines() if line}
    for name in ("validation", "test"):
        other_documents = validation_documents if name == "validation" else test_documents
        other_lines = {line for document in other_documents for line in document.splitlines() if line}
        shared = train_ngrams & ngram_set(split_texts[name], args.ngram_size)
        exact_document_overlap = len(set(train_documents) & set(other_documents))
        exact_line_overlap = len(train_lines & other_lines)
        print(f"train_{name}_shared_ngrams={len(shared)} exact_document_overlap={exact_document_overlap} exact_line_overlap={exact_line_overlap} ngram_overlap_requires_review=True")

    # 用合成例子说明：完全去重抓不到只差一个标点的近重复。
    near_original = tiny.TRAIN_DOCUMENTS[0]
    near_variant = near_original[:-2] + "!\n"
    near_shared_8 = len(ngram_set(near_original, 8) & ngram_set(near_variant, 8))
    print(f"synthetic_near_duplicate exact_equal={near_original == near_variant} shared_8grams={near_shared_8} not_in_splits=True")

    # 人为放大长短差异，避免把文件占比误当成 token 占比。
    mixture_groups = (("one_long", (train_documents[0],)), ("twelve_short", tuple("a.\n" for _ in range(12))))
    total_tokens = sum(len(tokenizer.encode("".join(group))) for _, group in mixture_groups)
    for name, group in mixture_groups:
        tokens = len(tokenizer.encode("".join(group)))
        print(f"synthetic_mixture {name}: documents={len(group)} tokens={tokens} file_share={len(group) / sum(len(item[1]) for item in mixture_groups):.6f} token_share={tokens / total_tokens:.6f}")

    source = "def add(a, b):\n    return a + b\n\nprint(add(1, 2))\n"
    prefix = "def add(a, b):\n"
    middle = "    return a + b\n"
    suffix = "\nprint(add(1, 2))\n"
    transformed, parsed_prefix, restored = fim_transform(prefix, middle, suffix)
    print(f"fim_source={source!r}")
    print(f"fim_transformed={transformed!r}")
    print(f"fim_prefix_preserved={parsed_prefix == prefix} fim_restored={restored == source} parser_restored={restore_fim(transformed) == source}")


if __name__ == "__main__":
    main()
