import numpy as np

y_true = np.array([3.0, 5.0, 2.5, 7.0, 21.0])   # 真实值，最后一个当异常值看
y_pred = np.array([2.8, 5.2, 2.4, 6.8, 8.0])    # 模型预测

err = y_pred - y_true                        # 唯一的新东西：每个点"预测减真实"
sse = float((err ** 2).sum())                # 模型的误差平方和（R² 的分子）
sst = float(((y_true - y_true.mean()) ** 2).sum())   # 一直猜 7.7 的误差平方和（分母）
mae  = np.abs(err).mean()                    # 取绝对值再平均
mse  = (err ** 2).mean()                     # 先平方再平均
rmse = np.sqrt(mse)                          # 开根号把单位换回来
r2   = 1 - sse / sst
mape = float(np.mean(np.abs(err) / np.abs(y_true)) * 100)   # 每个点除以各自真实值
print(f"误差逐个: {np.round(err, 2)}   直接平均 = {err.mean():.2f}（被正负抵消，不能用）")
print(f"MAE={mae:.2f}  MSE={mse:.2f}  RMSE={rmse:.2f}  R²={r2:.3f}  MAPE={mape:.1f}%")
print(f"RMSE ÷ MAE = {rmse / mae:.2f} 倍   一直猜平均值猜的是 {y_true.mean():.2f}")
print(f"分子 sse={sse:.2f}  分母 sst={sst:.1f}   sse÷sst={sse / sst:.3f}")

keep = y_true < 10                           # 把真实值 21 那个点剔掉再看
e2 = err[keep]
rmse2 = float(np.sqrt((e2 ** 2).mean())); mae2 = float(np.abs(e2).mean())
print(f"去掉 21 那个点: MAE={mae2:.2f}  RMSE={rmse2:.2f}  比值={rmse2 / mae2:.2f}")
