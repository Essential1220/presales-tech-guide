# -*- coding: utf-8 -*-
"""离线 RAG 流程 toy：字符/数字串词频检索，只组装提示词，不生成答案。"""
from collections import Counter
import re

import numpy as np


docs = [
    "退款须在购买后 7 天内申请，超期需走人工审核。",
    "企业版支持私有化部署，最低 32GB 显存起步。",
    "发票可在控制台自助开具，专票需提供税号。",
]
question = "买了 10 天还能退款吗"


def tok(text):
    """中文按字，连续英文/数字为一个 token；不是生产分词器。"""
    return re.findall(r"[\u4e00-\u9fff]|[a-zA-Z0-9]+", text)


def build_vocab(chunks):
    # 只从文档建表、固定顺序；查询的未知 token 忽略。
    return sorted({token for text in chunks for token in tok(text)})


def vec(text, vocab):
    counts = Counter(tok(text))
    return np.array([counts[token] for token in vocab], dtype=float)


def retrieve(chunks, query, top_k=2):
    vocab = build_vocab(chunks)
    q = vec(query, vocab)
    vectors = np.array([vec(text, vocab) for text in chunks]).reshape(len(chunks), len(vocab))
    denominators = np.linalg.norm(vectors, axis=1) * np.linalg.norm(q)
    scores = np.divide(vectors @ q, denominators, out=np.zeros(len(chunks)),
                       where=denominators > 0)
    # 零向量/零分不构成命中；同分按原文档顺序稳定排序。
    ranked = sorted((i for i, score in enumerate(scores) if score > 0),
                    key=lambda i: (-scores[i], i))
    return scores, ranked[:max(0, top_k)]


def main():
    print("离线词频 toy：不是 Embedding；没有调用生成模型。")
    # ① 切块：此处每条文档就是一块；② 词频化；③ 正分检索。
    scores, top = retrieve(docs, question, top_k=2)
    hits = [docs[i] for i in top]
    print("检索得分:", scores.round(3).tolist(), "→ 命中:", hits)
    if not hits:
        print("无正分候选，不组装回答提示词。")
        return
    # ④ 仅组装提示词：词面相似不代表有答案，更不能据此判断退款资格。
    prompt = f"根据以下资料回答问题；资料不足请说明无法判断，不要编造。\n资料：{hits}\n问题：{question}"
    print("仅组装提示词（未发送）：\n" + prompt)
    print("注意：正分不是答案存在性判定，也不能保证回答正确。")


if __name__ == '__main__':
    main()
