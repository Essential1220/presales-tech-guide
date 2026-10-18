Y = np.array([[100, 1.0], [100, 1.5], [100, 2.0]])
C_raw = Y.T @ Y / len(Y)                       # 不中心化直接算二阶矩
v_raw = np.linalg.eigh(C_raw)[1][:, ::-1][:, 0]
C_cen = (Y - Y.mean(0)).T @ (Y - Y.mean(0)) / len(Y)
v_cen = np.linalg.eigh(C_cen)[1][:, ::-1][:, 0]
print("不中心化 第一主成分:", v_raw.round(3))   # ≈ [-1. -0.015]，被均值方向带偏
print("中心化后 第一主成分:", v_cen.round(3))   # ≈ [0. 1.]，指向真实散开方向
