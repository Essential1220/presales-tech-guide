X = np.array([[1.0, 1.0], [1.5, 2.0], [2.2, 1.2], [3.0, 4.0], [4.0, 3.5]])
y = np.array(['猫', '猫', '猫', '狗', '狗'])
p = np.array([2.5, 2.6])
d = np.sqrt(((X - p) ** 2).sum(axis=1))     # 到五个点的距离，一行算完
order = np.argsort(d)                        # 按距离排队


income = rng.uniform(0, 100, n) * 1e4        # 无信息，但量级是坐标的十万倍
Xbig = np.column_stack([Xy, income])
Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd   # 标准化：把三列拉回同一条起跑线
