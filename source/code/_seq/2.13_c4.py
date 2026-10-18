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


import numpy as np

# ---- 手算例子的 4 个二维样本：沿 (1,1) 方向拉长、沿 (1,-1) 方向略散 ----
X = np.array([[1, 2], [2, 1], [3, 4], [4, 3]], dtype=float)

# 第 1 步：中心化——每个特征减去自己的均值
mean = X.mean(axis=0)
Xc = X - mean
print("均值:", mean)
print("中心化后:\n", Xc)

# 第 2 步：协方差矩阵（这里除以样本数 n，教科书也有除 n-1 的版本，贡献率不变）
C = Xc.T @ Xc / len(Xc)
print("协方差矩阵:\n", C.round(3))

# 第 3 步：特征值分解——特征向量是主成分方向，特征值是该方向上的方差
vals, vecs = np.linalg.eigh(C)      # eigh 用于对称矩阵，返回升序
order = vals.argsort()[::-1]        # 按特征值从大到小排序
vals, vecs = vals[order], vecs[:, order]
print("特征值(各方向方差):", vals.round(3))     # [2.  0.5]
print("主成分方向:\n", vecs.round(3))           # [0.707 0.707] / [0.707 -0.707]

# 第 4 步：贡献率 = 该特征值 ÷ 所有特征值之和
rate = vals / vals.sum()
print("贡献率:", (rate * 100).round(1), "%")            # [80. 20.]
print("累计贡献率:", (rate.cumsum() * 100).round(1), "%")

# 第 5 步：投影到第 1 主成分上，2 维降到 1 维
Z = Xc @ vecs[:, :1]
print("降维后(只留 PC1):\n", Z.round(3))

# ---- 为什么要先中心化：3 个点全挤在 (100, 1~2) 一小块 ----
Y = np.array([[100, 1.0], [100, 1.5], [100, 2.0]])
C_raw = Y.T @ Y / len(Y)                       # 不中心化直接算二阶矩
v_raw = np.linalg.eigh(C_raw)[1][:, ::-1][:, 0]
C_cen = (Y - Y.mean(0)).T @ (Y - Y.mean(0)) / len(Y)
v_cen = np.linalg.eigh(C_cen)[1][:, ::-1][:, 0]
print("不中心化 第一主成分:", v_raw.round(3))
print("中心化后 第一主成分:", v_cen.round(3))

# ---- 真实一点的完整一轮：5 个人的身高/坐高/体重 ----
P = np.array([[160, 90, 55], [170, 95, 65], [180, 100, 80],
              [150, 85, 45], [175, 98, 72]], dtype=float)
mu2 = P.mean(axis=0)                       # 三列均值：167 / 93.6 / 63.4
Pc = P - mu2
print("均值:", mu2)
print("去中心化第一行(A):", Pc[0])          # [-7.  -3.6 -8.4]

# 协方差矩阵除以 n-1：贝塞尔修正，样本估计总体的无偏版本
C2 = Pc.T @ Pc / (len(Pc) - 1)
print("协方差矩阵:\n", C2.round(2))

vals2, vecs2 = np.linalg.eigh(C2)
o = vals2.argsort()[::-1]
vals2, vecs2 = vals2[o], vecs2[:, o]
if vecs2[0, 0] < 0:                        # 特征向量符号任意，统一翻成好看的方向
    vecs2[:, 0] *= -1                      # v1 全正 = 体型大
if vecs2[2, 1] < 0:
    vecs2[:, 1] *= -1                      # v2 体重分量为正 = 相对胖
print("特征值:", [round(float(v), 2) for v in vals2])   # [371.56, 1.0, 0.03]
print("贡献率(%):", (vals2 / vals2.sum() * 100).round(1))
print("v1(体型大小):", vecs2[:, 0].round(3))
print("v2(相对胖瘦):", vecs2[:, 1].round(3))

# 投影 Y = XW：取前两个主成分，5x3 变 5x2
Y2 = Pc @ vecs2[:, :2]
print("降维结果 A~E:\n", Y2.round(2))
