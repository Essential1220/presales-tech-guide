X = np.array([[1, 2], [2, 1], [3, 4], [4, 3]], dtype=float)
mean = X.mean(axis=0)
Xc = X - mean
print("均值:", mean)
C = Xc.T @ Xc / len(Xc)
print("协方差矩阵:\n", C.round(3))
