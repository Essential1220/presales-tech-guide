text = "今天天气很好适合出去走走"
chars = list(text)
n = len(chars)

# 做法一：自回归（GPT 的路子）——每个位置都用"前文"预测"下一个字"
ar = [("".join(chars[:i]), chars[i]) for i in range(1, n)]
# 做法二：掩码填空（BERT 的路子）——挖掉中间一个字，凭两边猜
mask = [("".join(chars[:i] + ["[M]"] + chars[i+1:]), chars[i])
        for i in range(1, n-1)]
# 做法三：对比（CLIP 的路子）——同一句的两个片段算正例，不同句的算负例
print(f"这句话 {n} 个字")
print(f"自回归出题 {len(ar)} 道，例：输入「{''.join(chars[:4])}」→ 答案「{chars[4]}」")
print(f"掩码出题 {len(mask)} 道，例：输入「{''.join(chars[:3] + ['[M]'] + chars[4:6])}」→ 答案「{chars[3]}」")

# 关键一笔账：一次前向不是只监督 1 个位置，而是一口气监督 n-1 个位置
win = "".join(chars[:6])                      # 拿前 6 个字当一个训练窗口
targets = chars[1:6]                          # 5 个位置同时有答案
print(f"\n一个 {len(win)} 字的窗口 = 1 次前向 = 同时监督 {len(targets)} 个位置：")
for i, t in enumerate(targets):
    print(f"  位置 {i+1}：看到「{win[:i+1]}」应猜出「{t}」")

# 语料规模换算：一句话的产出 → 全网的产出
per_sent = n - 1
print(f"\n每句话白送 {per_sent} 个监督信号")
for corpus in (1_000, 1_000_000, 1_000_000_000):
    print(f"  {corpus:>13,} 字语料 ≈ {corpus * per_sent // n:>15,} 个自监督样本（不用一条人工标注）")


import numpy as np

X = np.array([[1.0], [1.2], [1.4], [3.0], [3.2], [3.4]])   # 高低价值客户特征
y = np.array([0, 0, 0, 1, 1, 1])                            # 标签

# ① 监督学习：有标签 → 学"特征→标签"的映射（逻辑回归：梯度下降手写十行）
def logistic_fit(X, y, lr=1.0, epochs=500):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w -= lr * (X.T @ (p - y)) / len(y)
        b -= lr * float((p - y).mean())
    return w, b

def predict(x, w, b):
    p = 1 / (1 + np.exp(-(np.asarray(x) @ w + b)))
    return int(p.ravel()[0] > 0.5)

w, b = logistic_fit(X, y)
print("监督学习预测 3.1 →", predict([[3.1]], w, b))            # 1

# ② 无监督学习：没标签 → 只学数据本身的结构（K-Means：交替"挪中心、分样本"）
def kmeans(X, k=2, iters=20):
    C = X[[0, -1]].ravel().copy()                            # 取最左最右当初始中心
    for _ in range(iters):
        labels = np.abs(X.ravel()[:, None] - C[None, :]).argmin(1)
        for i in range(k):
            if (labels == i).any():
                C[i] = X[labels == i].mean()
    return np.sort(C)

print("无监督学习聚类中心 →", kmeans(X).round(2))             # [1.2 3.2]

# ③ 半监督：3 个有标签 + 3 个没标签 → 用模型给没标签的打"伪标签"再训练
X_l, y_l, X_u = X[:3], y[:3], X[3:]
pseudo = [predict(x, w, b) for x in X_u]                     # 模型给无标签数据打标签
w2, b2 = logistic_fit(np.vstack([X_l, X_u]), np.r_[y_l, pseudo])
print("半监督预测 3.1 →", predict([[3.1]], w2, b2))

# ④ 强化学习：没有现成标签，靠"奖励"反复试错学出同一目标的最优选择
np.random.seed(42)
q = {"low": 0.0, "high": 0.0}                                # 状态→价值表
for _ in range(20):                                          # 随机试错
    s = np.random.choice(["low", "high"])
    reward = 1.0 if s == "high" else 0.1                     # 不同选择的奖励
    q[s] += 0.1 * (reward - q[s])                            # Q-learning 更新
print("强化学习学到的最优状态 →", max(q, key=q.get))
