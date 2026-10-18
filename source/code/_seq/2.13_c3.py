X = np.array([[1, 2], [2, 1], [3, 4], [4, 3]], dtype=float)
mean = X.mean(axis=0)
Xc = X - mean
print("均值:", mean)
C = Xc.T @ Xc / len(Xc)
print("协方差矩阵:\n", C.round(3))


vals, vecs = np.linalg.eigh(C)      # eigh 用于对称矩阵，返回升序
order = vals.argsort()[::-1]        # 按特征值从大到小排序
vals, vecs = vals[order], vecs[:, order]
print("特征值(各方向方差):", vals.round(3))
print("主成分方向:\n", vecs.round(3))

rate = vals / vals.sum()
print("贡献率:", (rate * 100).round(1), "%")
print("累计贡献率:", (rate.cumsum() * 100).round(1), "%")

Z = Xc @ vecs[:, :1]
print("降维后(只留 PC1):\n", Z.round(3))


Y = np.array([[100, 1.0], [100, 1.5], [100, 2.0]])
C_raw = Y.T @ Y / len(Y)                       # 不中心化直接算二阶矩
v_raw = np.linalg.eigh(C_raw)[1][:, ::-1][:, 0]
C_cen = (Y - Y.mean(0)).T @ (Y - Y.mean(0)) / len(Y)
v_cen = np.linalg.eigh(C_cen)[1][:, ::-1][:, 0]
print("不中心化 第一主成分:", v_raw.round(3))   # ≈ [-1. -0.015]，被均值方向带偏
print("中心化后 第一主成分:", v_cen.round(3))   # ≈ [0. 1.]，指向真实散开方向
