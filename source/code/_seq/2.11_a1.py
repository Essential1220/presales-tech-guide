a = np.array([1.70, 60.0])              # 身高(米), 体重(公斤)
b = np.array([1.80, 62.0])
print('身高用米  两点距离 =', round(float(np.linalg.norm(a - b)), 3))
a_cm = np.array([170.0, 60.0])          # 身高改用厘米
b_cm = np.array([180.0, 62.0])
print('身高用厘米 两点距离 =', round(float(np.linalg.norm(a_cm - b_cm)), 3))
