# -*- coding: utf-8 -*-
"""6.2 / 6.3 离线词频 toy 变体；无网络、无生成模型、不重绑 stdout。"""
import importlib.util
from pathlib import Path

import numpy as np


def safe_normalize(scores):
    """非负检索分数按最大值归一化；空数组、全零不做除法。"""
    scores = np.asarray(scores, dtype=float)
    maximum = scores.max() if scores.size else 0.0
    return scores / maximum if maximum > 0 else np.zeros_like(scores)


def _load_example(filename):
    path = Path(__file__).resolve().parent / '_run' / filename
    spec = importlib.util.spec_from_file_location('rag_example', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    simple = _load_example('6.2_1.py')
    fusion = _load_example('6.3_1.py')
    print('离线词频 toy 变体：没有调用生成模型；两路均为字面信号，不是 BM25 或语义检索。')
    print('\n=== 6.2 A 精确 token 计数、固定文档词表 ===')
    for top_k in (1, 2):
        scores, top = simple.retrieve(simple.docs, simple.question, top_k=top_k)
        print(f'   TopK={top_k}｜得分 {scores.round(3).tolist()}｜命中 ID {top}')

    print('\n=== 6.2 B 换查询：正分不是答案存在性判定 ===')
    for query in (simple.question, '企业版多少钱', '发票抬头能改吗', '今天天气怎么样', '火星氧气', ''):
        scores, top = simple.retrieve(simple.docs, query)
        maximum = float(scores.max()) if scores.size else 0.0
        print(f'   「{query}」最高分 {maximum:.3f}｜命中 ID {top}'
              + ('｜无正分候选' if not top else '｜仅词面相似，仍需核对证据'))
    print('   “今天天气怎么样”可因“天”字误命中退款条款，不能把正分当作答案。')

    print('\n=== 6.2 C 词表错位：文档与查询必须共用同一张词表 ===')
    before = simple.build_vocab(simple.docs)
    after = simple.build_vocab([simple.docs[2]])
    old_query = simple.vec(simple.question, before)
    new_document = simple.vec(simple.docs[0], after)
    print(f'   词表维度 {len(before)} → {len(after)}；向量形状 {old_query.shape} vs {new_document.shape}')
    try:
        new_document @ old_query
    except ValueError:
        print('   实际点积触发 ValueError：维度不匹配；即使维度相同，词序错位也会算错。')

    print('\n=== 6.3 A 字面覆盖率 + 词频余弦，先排除零分再 RRF ===')
    coverage, cosine, final, top = fusion.retrieve(fusion.docs, fusion.q, top_k=3, k=60)
    ranks = [fusion.positive_ranks(coverage), fusion.positive_ranks(cosine)]
    print('   字面覆盖率:', coverage.round(3).tolist(), '→ 正分排名', ranks[0])
    print('   词频余弦  :', cosine.round(3).tolist(), '→ 正分排名', ranks[1])
    for i in top:
        print(f'   RRF 得分 {final[i]:.6f}  {fusion.docs[i]}')

    print('\n=== 6.3 B rank 从 1 开始；RRF k 是平滑常量，不是返回条数 TopK ===')
    for k in (1, 10, 60, 600):
        scores = fusion.rrf(ranks, k=k)
        print(f'   k={k}｜候选 ID/分数 {[(i, round(scores[i], 6)) for i in sorted(scores)]}')

    print('\n=== 6.3 C 分数归一化相加也是一种策略，但要处理零分与尺度 ===')
    summed = safe_normalize(coverage) + safe_normalize(cosine)
    print('   本例安全归一化后相加:', summed.round(3).tolist())
    # 真实反例：分子和分母都来自同一路全零分数，而非拿其他路最大值当分母。
    zeros = np.zeros(4)
    with np.errstate(divide='ignore', invalid='ignore'):
        broken = zeros / zeros.max()
    print('   全零路最大值:', float(zeros.max()))
    print('   真实 0/0 数值失败:', broken.tolist())
    print('   安全归一化:', safe_normalize(zeros).tolist())
    print('   全零路正分排名:', fusion.positive_ranks(zeros), '→ RRF:', fusion.rrf([[]]))
    print('   RRF 避免直接比较分值尺度，但不能把弱字面信号变成语义理解。')


if __name__ == '__main__':
    main()
