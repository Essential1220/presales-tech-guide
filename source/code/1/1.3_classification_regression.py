# 1.1、1.3 共用示例：邮件打分、候选门槛、类别打分与连续值分档
# 口径：权重和 logits 是给定的；只有候选门槛是在六条标签上比较选择的。
import numpy as np


def softmax(z):
    """把一排有限分数转成概率估计；归一化不保证校准。"""
    z = np.asarray(z, dtype=float)
    if z.ndim != 1 or z.size == 0 or not np.isfinite(z).all():
        raise ValueError("需要非空的一维有限分数")
    e = np.exp(z - z.max())     # 先让每个分数减去最大值：最大的那个变成 e^0 = 1，指数不会溢出
    return e / e.sum()          # 再各自除以总和：结果全是正数，加起来正好 1


def spam_thresholds():
    """固定权重，比较四个候选门槛；返回错误数与按代价加权的损失。"""
    weights = np.array([0.5, 0.3, 0.1])
    scores = np.array([0.4, 0.7, 0.9, 1.3, 1.4, 2.3])
    labels = np.array([0, 0, 1, 0, 1, 1])
    examples = np.array([[1, 2, 3], [0, 5, 8]]) @ weights
    trials = []
    for threshold in (0.5, 0.8, 1.0, 1.35):
        prediction = scores >= threshold
        fp = int(np.sum(prediction & (labels == 0)))
        fn = int(np.sum(~prediction & (labels == 1)))
        trials.append((threshold, fp + fn, 5 * fp + fn))
    return examples, trials


examples, trials = spam_thresholds()
print("1.1 邮件得分:", examples.round(1))
for threshold, errors, cost in trials:
    print(f"    门槛 {threshold:g}：错 {errors} 封，误拦计5/漏放计1时损失 {cost}")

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
    """对连续年龄分档，不改变上游预测模型的训练目标。"""
    if age < 18:
        return "未成年"
    elif age < 60:
        return "成年"
    else:
        return "老年"


for age in (12.0, 35.6, 67.0):
    print(f"③ 年龄 {age} → {age_band(age)}")
