income = rng.uniform(0, 100, n) * 1e4        # 无信息，但量级是坐标的十万倍
Xbig = np.column_stack([Xy, income])
Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd   # 标准化：把三列拉回同一条起跑线
