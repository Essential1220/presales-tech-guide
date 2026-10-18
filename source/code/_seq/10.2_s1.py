import numpy as np

logits = np.array([2.0, 1.2, 0.8, 0.3, -1.0])   # 模型对 5 个候选字的原始打分

def sample_dist(logits, temperature=1.0, top_p=None):
    z = logits / temperature                      # ① 温度缩放
    p = np.exp(z - z.max()); p /= p.sum()         # ② softmax 变概率
    if top_p is not None:                         # ③ 核采样：只留累计概率 top_p 的词
        idx = np.argsort(p)[::-1]
        keep = np.cumsum(p[idx]) <= top_p
        keep[0] = True                            # 至少保留一个
        mask = np.zeros_like(p, dtype=bool)
        mask[idx[keep]] = True
        p = np.where(mask, p, 0); p /= p.sum()
    return p

for T in [0.2, 1.0, 1.5]:
    print(f"temperature={T}  概率 {sample_dist(logits, T).round(3)}")
print(f"top_p=0.8        概率 {sample_dist(logits, 1.0, 0.8).round(3)}")
# T=0.2 → 几乎确定（客服/抽取/SQL，要稳）
# T=1.5 → 明显摊平（文案/头脑风暴，要发散）
# top_p=0.8 → 长尾候选概率直接归零，胡话概率同步下降
