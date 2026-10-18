a = np.array([1.70, 60.0])              # 身高(米), 体重(公斤)
b = np.array([1.80, 62.0])
print('身高用米  两点距离 =', round(float(np.linalg.norm(a - b)), 3))
a_cm = np.array([170.0, 60.0])          # 身高改用厘米
b_cm = np.array([180.0, 62.0])
print('身高用厘米 两点距离 =', round(float(np.linalg.norm(a_cm - b_cm)), 3))


X = np.array([[1.70, 60.0], [1.80, 62.0], [1.60, 55.0], [1.75, 70.0]])
mu = X.mean(axis=0)                     # 每列的均值
sd = X.std(axis=0)                      # 每列的标准差
print('均值 =', mu, ' 标准差 =', np.round(sd, 4))
Z = (X - mu) / sd
print('标准化后两个人的距离 =', round(float(np.linalg.norm(Z[0] - Z[1])), 3))
