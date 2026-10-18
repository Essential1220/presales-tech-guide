oob_counts = []
for _ in range(2000):
    idx = rng.integers(0, 10, 10)      # 有放回地抽 10 次
    oob = 10 - len(set(idx.tolist()))  # 一次都没被抽中的样本 = 袋外样本
    oob_counts.append(oob)
print('平均袋外样本数 =', round(np.mean(oob_counts), 2), '/ 10')


single = rng.normal(0, 1, 10000)       # 单个模型的预测噪声，方差 = 1
means = np.array([rng.normal(0, 1, 200).mean() for _ in range(5000)])
print('单模型方差 =', round(single.var(), 3),
      ' 200 个取平均后方差 =', round(means.var(), 4))


def fit_stump(x, r):
    """在残差 r 上找最优二分点：左右叶各预测本边残差的均值"""
    best = None
    for t in range(1, len(r)):          # 在第 t 个点后切开
        left, right = r[:t], r[t:]
        pred = np.concatenate([np.full(t, left.mean()),
                               np.full(len(r) - t, right.mean())])
        sse = float(((r - pred) ** 2).sum())
        if best is None or best[0] > sse:
            best = (sse, t, left.mean(), right.mean())
    return best

F = np.full(4, y.mean())               # 第 0 轮：先预测全体均值
print('第 0 轮预测 =', F, ' 残差 =', y - F,
      ' 误差 =', round(float(((y - F) ** 2).mean()), 2))
for k in (1, 2):
    r = y - F
    sse, t, lv, rv = fit_stump(x, r)
    bump = np.concatenate([np.full(t, lv), np.full(4 - t, rv)])
    F = F + bump                        # 把这棵树学到的“残差修正”加上去
    print('第', k, '轮切分点 x =', x[t - 1], '左叶 =', round(lv, 2),
          '右叶 =', round(rv, 2), ' 预测 =', np.round(F, 2),
          ' 残差 =', np.round(y - F, 2),
          ' 误差 =', round(float(((y - F) ** 2).mean()), 3))


# 代码验证：bootstrap 袋外样本比例、投票平均降方差、Boosting 逐轮拟合残差
import numpy as np

rng = np.random.default_rng(42)

# ---- 1) bootstrap 有放回抽样：10 个样本抽 10 次，看袋外(OOB)样本约占多少 ----
oob_counts = []
for _ in range(2000):
    idx = rng.integers(0, 10, 10)      # 有放回地抽 10 次
    oob = 10 - len(set(idx.tolist()))  # 一次都没被抽中的样本 = 袋外样本
    oob_counts.append(oob)
print('平均袋外样本数 =', round(np.mean(oob_counts), 2), '/ 10')

# ---- 2) 投票/平均为什么降方差：200 个“评委”各自带噪声估计同一个真值 0 ----
single = rng.normal(0, 1, 10000)       # 单个模型的预测噪声，方差 = 1
means = np.array([rng.normal(0, 1, 200).mean() for _ in range(5000)])
print('单模型方差 =', round(single.var(), 3),
      ' 200 个取平均后方差 =', round(means.var(), 4))

# ---- 3) Boosting：每轮拟合上一轮的残差（4 个点的小例子） ----
x = np.array([1, 2, 3, 4])
y = np.array([1.0, 2.0, 8.0, 9.0])

def fit_stump(x, r):
    """在残差 r 上找最优二分点：左右叶各预测本边残差的均值"""
    best = None
    for t in range(1, len(r)):          # 在第 t 个点后切开
        left, right = r[:t], r[t:]
        pred = np.concatenate([np.full(t, left.mean()),
                               np.full(len(r) - t, right.mean())])
        sse = float(((r - pred) ** 2).sum())
        if best is None or best[0] > sse:
            best = (sse, t, left.mean(), right.mean())
    return best

F = np.full(4, y.mean())               # 第 0 轮：先预测全体均值
print('第 0 轮预测 =', F, ' 残差 =', y - F,
      ' 误差 =', round(float(((y - F) ** 2).mean()), 2))
for k in (1, 2):
    r = y - F
    sse, t, lv, rv = fit_stump(x, r)
    bump = np.concatenate([np.full(t, lv), np.full(4 - t, rv)])
    F = F + bump                        # 把这棵树学到的“残差修正”加上去
    print('第', k, '轮切分点 x =', x[t - 1], '左叶 =', round(lv, 2),
          '右叶 =', round(rv, 2), ' 预测 =', np.round(F, 2),
          ' 残差 =', np.round(y - F, 2),
          ' 误差 =', round(float(((y - F) ** 2).mean()), 3))
