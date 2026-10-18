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
