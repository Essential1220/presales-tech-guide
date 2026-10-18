pred = np.full_like(y, y.mean())             # 初始预测 = 全体均值
print("初始预测:", pred[0].round(3), " MSE:", ((y - pred) ** 2).mean().round(3))

for t in range(5):
    residual = y - pred                       # 残差 = 真实值 − 当前预测
    _, th, lv, rv = fit_stump(residual)       # 本轮树：拟合的是残差，不是 y 本身
    pred = pred + lr * np.where(x < th, lv, rv)   # 累加：旧预测 + η × 本轮预测
    print(f"第{t+1}轮 切在 x={th} 左叶{lv:+.3f} 右叶{rv:+.3f}  MSE:", round(((y - pred) ** 2).mean(), 3))

pred6 = np.array([0.0, 0.0, 2.5, 2.5, 6.0, 6.0])   # 假装这是当前的总预测
print("MSE 的负梯度(正比于 y-pred):", np.round(y - pred6, 2))
print("MAE 的负梯度 sign(y-pred):", np.sign(y - pred6))

y01 = np.array([1.0, 0.0, 1.0, 0.0])
p = np.array([0.7, 0.3, 0.4, 0.9])
print("对数损失的负梯度 y-p:", np.round(y01 - p, 2))
