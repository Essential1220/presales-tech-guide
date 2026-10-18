single = rng.normal(0, 1, 10000)       # 单个模型的预测噪声，方差 = 1
means = np.array([rng.normal(0, 1, 200).mean() for _ in range(5000)])
print('单模型方差 =', round(single.var(), 3),
      ' 200 个取平均后方差 =', round(means.var(), 4))
