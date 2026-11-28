# -*- coding: utf-8 -*-
"""Part 6 chunking and freshness demo using deterministic character windows."""
from dataclasses import dataclass
import math


POLICY_TEXT = (
    "退款办法v2。购买后7天内可申请退款；超过7天需人工审核，审核通过后退款原路退回。"
    "企业版支持私有部署，部署前需确认网络与安全要求。发票抬头可修改，专票需提供税号。"
)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    start: int
    end: int
    text: str


def fixed_chunks(text, size=32, overlap=8):
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("require size > 0 and 0 <= overlap < size")
    if not text:
        return []
    step = size - overlap
    starts = (i * step for i in range(chunk_count(len(text), size, step)))
    return [Chunk(f"C{i + 1}", start, min(start + size, len(text)), text[start:start + size])
            for i, start in enumerate(starts)]


def chunk_count(length, size, stride):
    if length <= 0:
        return 0
    if length <= size:
        return 1
    return math.ceil((length - size) / stride) + 1


def storage_account(length, size, overlap):
    """Exact account for fixed windows that retain a short final chunk."""
    chunks = fixed_chunks("x" * length, size, overlap)
    stored = sum(len(chunk.text) for chunk in chunks)
    return len(chunks), [len(chunk.text) for chunk in chunks], stored, stored - length


@dataclass(frozen=True)
class Version:
    doc_id: str
    version: int
    text: str
    active: bool


def current_version(records, doc_id):
    candidates = [record for record in records if record.doc_id == doc_id and record.active]
    if not candidates:
        return None
    return max(candidates, key=lambda record: record.version)


def main():
    chunks = fixed_chunks(POLICY_TEXT)
    print("离线教学：字符窗口只演示切分，不是真实tokenizer；没有调用生成模型。")
    print("退款规定: 7天内申请；购买10天时超期", 10 - 7, "天，需人工审核且不保证退款")
    print(f"原文长度={len(POLICY_TEXT)}字符；窗口={32}；重叠={8}；步长={32 - 8}")
    print("块数=", len(chunks), "；各块长度=", [len(chunk.text) for chunk in chunks])
    print("存入总字符=", sum(len(chunk.text) for chunk in chunks),
          "；重复字符=", sum(len(chunk.text) for chunk in chunks) - len(POLICY_TEXT))
    for chunk in chunks:
        print(f"{chunk.chunk_id}[{chunk.start}:{chunk.end}] {chunk.text}")
    count, lengths, stored, repeated = storage_account(10000, 500, 100)
    print(f"10000长度、500窗口、400步长：块数={count}；块长={lengths}；"
          f"存入={stored}；重复={repeated}；重复比例={repeated / 10000:.2%}")
    records = (
        Version("policy", 1, "超过7天需人工审核。", False),
        Version("policy", 2, "超过7天需人工审核，不保证退款。", True),
    )
    current = current_version(records, "policy")
    print("当前生效版本:", current)
    print("旧版仍在索引但不能作为当前依据:", records[0].active is False)


if __name__ == "__main__":
    main()
