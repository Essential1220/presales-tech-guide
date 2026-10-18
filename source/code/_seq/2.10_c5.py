idx = np.arange(10)
for k in range(5):
    val = idx[k * 2: k * 2 + 2]          # 本折的验证集（2 个）
    train = np.concatenate([idx[:k * 2], idx[k * 2 + 2:]])  # 其余 8 个当训练集
    print('第', k + 1, '折 验证 =', val.tolist(), ' 训练 =', train.tolist())


labels = np.array([1] * 4 + [0] * 16)
perm = rng.permutation(20)
rand_folds = np.array_split(perm, 5)     # 随机切 5 折
print('随机切分后每折正例数 =', [int(labels[f].sum()) for f in rand_folds])
pos = np.array_split(np.arange(4), 5)    # 正例轮流撒进各折
neg = np.array_split(np.arange(4, 20), 5)  # 负例也均匀分
strat_folds = [np.concatenate([p, n]) for p, n in zip(pos, neg)]
print('分层切分后每折正例数 =', [int(labels[f].sum()) for f in strat_folds])


months = np.arange(1, 13)
perm2 = rng.permutation(12)
rand_train = sorted((perm2[:8] + 1).tolist())
rand_test = sorted((perm2[8:] + 1).tolist())
print('随机切分：训练月 =', rand_train, ' 测试月 =', rand_test)
print('按时间切分：训练月 =', months[:8].tolist(), ' 测试月 =', months[8:].tolist())


# 代码验证：5 折怎么轮、分层抽样保正例、时间序列随机切分会泄漏未来
import numpy as np

rng = np.random.default_rng(42)

# ---- 1) 5 折交叉验证：10 个样本编号，每折干什么 ----
idx = np.arange(10)
for k in range(5):
    val = idx[k * 2: k * 2 + 2]          # 本折的验证集（2 个）
    train = np.concatenate([idx[:k * 2], idx[k * 2 + 2:]])  # 其余 8 个当训练集
    print('第', k + 1, '折 验证 =', val.tolist(), ' 训练 =', train.tolist())

# ---- 2) 分层抽样为什么必要：20 个样本里只有 4 个正例，切 5 折 ----
labels = np.array([1] * 4 + [0] * 16)
perm = rng.permutation(20)
rand_folds = np.array_split(perm, 5)     # 随机切 5 折
print('随机切分后每折正例数 =', [int(labels[f].sum()) for f in rand_folds])
pos = np.array_split(np.arange(4), 5)    # 正例轮流撒进各折
neg = np.array_split(np.arange(4, 20), 5)  # 负例也均匀分
strat_folds = [np.concatenate([p, n]) for p, n in zip(pos, neg)]
print('分层切分后每折正例数 =', [int(labels[f].sum()) for f in strat_folds])

# ---- 3) 时间序列随机切分 = 未来信息泄漏：12 个月的数据 ----
months = np.arange(1, 13)
perm2 = rng.permutation(12)
rand_train = sorted((perm2[:8] + 1).tolist())
rand_test = sorted((perm2[8:] + 1).tolist())
print('随机切分：训练月 =', rand_train, ' 测试月 =', rand_test)
print('按时间切分：训练月 =', months[:8].tolist(), ' 测试月 =', months[8:].tolist())


import numpy as np
np.random.seed(0)
n = 500
X = np.column_stack([np.random.uniform(0, 10, n), np.ones(n)])
y = 2.5 * X[:, 0] + 3 + np.random.randn(n) * 1.5

folds = np.array_split(np.random.permutation(n), 5)
tr_rmse, te_rmse = [], []
for k in range(5):
    te_idx = folds[k]
    tr_idx = np.concatenate([folds[i] for i in range(5) if i != k])
    w, *_ = np.linalg.lstsq(X[tr_idx], y[tr_idx], rcond=None)
    tr_rmse.append(float(np.sqrt(np.mean((X[tr_idx] @ w - y[tr_idx]) ** 2))))
    te_rmse.append(float(np.sqrt(np.mean((X[te_idx] @ w - y[te_idx]) ** 2))))
print(f"训练 RMSE 均值 {np.mean(tr_rmse):.4f} | 测试 RMSE 均值 {np.mean(te_rmse):.4f} | 差距 {np.mean(te_rmse)-np.mean(tr_rmse):+.4f}")
print(f"各折测试 RMSE: {[round(v, 3) for v in te_rmse]}")
print(f"测试 RMSE std/mean = {np.std(te_rmse)/np.mean(te_rmse)*100:.1f}%（越小越稳）")
