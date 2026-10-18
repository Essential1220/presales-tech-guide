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
