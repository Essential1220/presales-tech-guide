 import numpy as np, re
docs = [
    "退款须在购买后 7 天内申请，超期需走人工审核。",
    "企业版支持私有化部署，最低 32GB 显存起步。",
    "发票可在控制台自助开具，专票需提供税号。",
]
question = "买了 10 天还能退款吗"

# ① 切块：文档切成模型吃得下的片段（真实项目按标题/段落切）
chunks = docs

# ② 向量化：词频向量示意；生产环境换成 Embedding 模型（见 4.2）
tok = lambda s: re.findall(r"[一-鿿]|[a-zA-Z0-9]+", s)   # 原型用字符级切分；生产环境用分词器或 Embedding 模型
vocab = list({w for s in chunks + [question] for w in tok(s)})
vec = lambda s: np.array([s.count(w) for w in vocab], dtype=float)

# ③ 检索：算余弦相似度，取最相关的 2 块
q, V = vec(question), np.array([vec(c) for c in chunks])
scores = (V @ q) / (np.linalg.norm(V, axis=1) * np.linalg.norm(q) + 1e-9)
top = scores.argsort()[::-1][:2]
print("检索得分:", scores.round(2), "→ 命中:", [chunks[i] for i in top])

# ④ 生成：把命中片段塞进提示词，让模型"照着文档说话"
prompt = f"根据以下资料回答问题，不要编造。\n资料：{[chunks[i] for i in top]}\n问题：{question}"
print("最终提示词已拼好 → 送去调用大模型")
# 检索不到相关内容时，正确答案是"我不知道"——这是 RAG 防幻觉的关键闸门
