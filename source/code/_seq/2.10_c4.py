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
