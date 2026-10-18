X = np.array([[1.70, 60.0], [1.80, 62.0], [1.60, 55.0], [1.75, 70.0]])
mu = X.mean(axis=0)                     # 每列的均值
sd = X.std(axis=0)                      # 每列的标准差
print('均值 =', mu, ' 标准差 =', np.round(sd, 4))
Z = (X - mu) / sd
print('标准化后两个人的距离 =', round(float(np.linalg.norm(Z[0] - Z[1])), 3))
