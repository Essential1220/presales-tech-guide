import numpy as np

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

# 一句话 4 个词，每个词一个 3 维向量（真实模型维度是 512/768）
X = np.array([[1.0, 0.0, 0.5],    # 猫
              [0.9, 0.1, 0.4],    # 追
              [0.0, 1.0, 0.2],    # 蝴蝶
              [0.1, 0.9, 0.3]])   # ，

Wq = np.eye(3)                    # 示意用：Q/K/V 由三个可学习矩阵产出
Wk = np.eye(3)
Wv = np.eye(3)

Q, K, V = X @ Wq, X @ Wk, X @ Wv

scores = Q @ K.T / np.sqrt(3)     # ① 每个词对所有词的相似度，÷√d 防数值爆炸
weights = np.array([softmax(row) for row in scores])   # ② 变成注意力权重
out = weights @ V                 # ③ 按权重把全句信息揉进每个词

print("注意力权重（第 0 个词看谁）:", weights[0].round(2))
print("输出向量[0]:", out[0].round(2), "← 已融合全句信息")
# 多头注意力 = 并行做几组 Q/K/V，从语法、语义、指代等不同角度看关系
