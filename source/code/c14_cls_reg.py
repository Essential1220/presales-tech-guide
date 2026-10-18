# 1.4 分类与回归：两个方向各跑一遍（正文两段代码就是这里的 ① 和 ②）
# 口径：分数是假设模型给的，不是真训练出来的；重点是看清"最后那一刀"发生在哪一步。
import numpy as np


def softmax(z):
    """把一排任意大小的分数，变成加起来等于 1 的概率"""
    e = np.exp(z - z.max())     # 先让每个分数减去最大值：最大的那个变成 e^0 = 1，指数不会溢出
    return e / e.sum()          # 再各自除以总和：结果全是正数，加起来正好 1


logits = np.array([4.2, 0.8, 0.5])          # 模型给猫、狗、鸟三类打的原始分数
names = ["猫", "狗", "鸟"]
probs = softmax(logits)
print("① 分数:", logits, "→ 概率:", probs.round(3))
print("   概率加起来:", round(float(probs.sum()), 3), "，最大的是第",
      int(probs.argmax()), "类 → 判为", names[int(probs.argmax())])

threshold = 60.0                             # 信用评分的分档线
for score in (72.5, 55.0):
    verdict = "合格" if score >= threshold else "不合格"
    print(f"② 评分 {score} 与阈值 {threshold} 比 → {verdict}")


def age_band(age):
    """两刀切三档：连续年龄变成三个类别，这就是回归转多分类"""
    if age < 18:
        return "未成年"
    elif age < 60:
        return "成年"
    else:
        return "老年"


for age in (12.0, 35.6, 67.0):
    print(f"③ 年龄 {age} → {age_band(age)}")
