x = np.array([1, 2, 3, 4, 5, 6], dtype=float)
y = np.array([1.1, 1.3, 3.0, 3.2, 5.1, 5.4])
lr = 0.5            # 学习率 η：每棵树只走一小步，防止步子迈大冲过头


def fit_stump(target):
    """弱学习器：在相邻样本中点里找一刀，让两叶残差平方和最小"""
    best = None
    for i in range(len(x) - 1):
        th = (x[i] + x[i + 1]) / 2          # 候选切分点
        l, r = target[x < th], target[x >= th]
        sse = ((l - l.mean()) ** 2).sum() + ((r - r.mean()) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, th, l.mean(), r.mean())
    return best                              # (误差, 切分点, 左叶值, 右叶值)


pred = np.full_like(y, y.mean())             # 初始预测 = 全体均值
print("初始预测:", pred[0].round(3), " MSE:", ((y - pred) ** 2).mean().round(3))

for t in range(5):
    residual = y - pred                       # 残差 = 真实值 − 当前预测
    _, th, lv, rv = fit_stump(residual)       # 本轮树：拟合的是残差，不是 y 本身
    pred = pred + lr * np.where(x < th, lv, rv)   # 累加：旧预测 + η × 本轮预测
    print(f"第{t+1}轮 切在 x={th} 左叶{lv:+.3f} 右叶{rv:+.3f}  MSE:", round(((y - pred) ** 2).mean(), 3))

pred6 = np.array([0.0, 0.0, 2.5, 2.5, 6.0, 6.0])   # 假装这是当前的总预测
print("MSE 的负梯度(正比于 y-pred):", np.round(y - pred6, 2))
print("MAE 的负梯度 sign(y-pred):", np.sign(y - pred6))

y01 = np.array([1.0, 0.0, 1.0, 0.0])
p = np.array([0.7, 0.3, 0.4, 0.9])
print("对数损失的负梯度 y-p:", np.round(y01 - p, 2))


import numpy as np

# 6 个样本、1 个特征；目标值非线性，单棵树拟不全
x = np.array([1, 2, 3, 4, 5, 6], dtype=float)
y = np.array([1.1, 1.3, 3.0, 3.2, 5.1, 5.4])
lr = 0.5            # 学习率 η：每棵树只走一小步，防止步子迈大冲过头

def fit_stump(target):
    """弱学习器：在相邻样本中点里找一刀，让两叶残差平方和最小"""
    best = None
    for i in range(len(x) - 1):
        th = (x[i] + x[i + 1]) / 2          # 候选切分点
        l, r = target[x < th], target[x >= th]
        sse = ((l - l.mean()) ** 2).sum() + ((r - r.mean()) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, th, l.mean(), r.mean())
    return best                              # (误差, 切分点, 左叶值, 右叶值)

pred = np.full_like(y, y.mean())             # 初始预测 = 全体均值
print("初始预测:", pred[0].round(3), " MSE:", ((y - pred) ** 2).mean().round(3))

for t in range(5):
    residual = y - pred                       # 残差 = 真实值 − 当前预测
    _, th, lv, rv = fit_stump(residual)       # 本轮树：拟合的是残差，不是 y 本身
    pred = pred + lr * np.where(x < th, lv, rv)   # 累加：旧预测 + η × 本轮预测
    print(f"第{t+1}轮 切在 x={th} 左叶{lv:+.3f} 右叶{rv:+.3f}  MSE:", round(((y - pred) ** 2).mean(), 3))

# ---- 换个损失函数，"负梯度"就不再是残差 ----
pred6 = np.array([0.0, 0.0, 2.5, 2.5, 6.0, 6.0])   # 假装这是当前的总预测
print("MSE 的负梯度(正比于 y-pred):", np.round(y - pred6, 2))
print("MAE 的负梯度 sign(y-pred):", np.sign(y - pred6))

# 分类的对数损失：y 是 0/1 标签，p 是当前模型给的概率，负梯度 = y - p
y01 = np.array([1.0, 0.0, 1.0, 0.0])
p = np.array([0.7, 0.3, 0.4, 0.9])
print("对数损失的负梯度 y-p:", np.round(y01 - p, 2))
