import numpy as np


def softmax(z):
    """把一排任意大小的分数，变成加起来等于 1 的概率"""
    e = np.exp(z - z.max())     # 先让每个分数减去最大值：最大的变成 e^0 = 1，指数不会溢出
    return e / e.sum()          # 再各自除以总和：结果全是正数，加起来正好 1


logits = np.array([4.2, 0.8, 0.5])          # 模型给猫、狗、鸟三类打的原始分数
names = ["猫", "狗", "鸟"]
probs = softmax(logits)
print("① 分数:", logits, "→ 概率:", probs.round(3))
print("   概率加起来:", round(float(probs.sum()), 3), "，最大的是第",
      int(probs.argmax()), "类 → 判为", names[int(probs.argmax())])
