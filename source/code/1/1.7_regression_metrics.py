# 1.7 配套示例：五点回归指标与 2000 条合成房价的基线对照
import numpy as np

print("=== 块一 ===")
y_true = np.array([3.0, 5.0, 2.5, 7.0, 21.0])
y_pred = np.array([2.8, 5.2, 2.4, 6.8, 8.0])
err = y_pred - y_true
sse = float((err ** 2).sum())
sst = float(((y_true - y_true.mean()) ** 2).sum())
mae = np.abs(err).mean(); mse = (err ** 2).mean(); rmse = np.sqrt(mse)
r2 = 1 - sse / sst
mape = float(np.mean(np.abs(err) / np.abs(y_true)) * 100)
print(f"误差逐个: {np.round(err, 2)}   直接平均 = {err.mean():.2f}（被正负抵消，不能用）")
print(f"MAE={mae:.2f}  MSE={mse:.2f}  RMSE={rmse:.2f}  R²={r2:.3f}  MAPE={mape:.1f}%")
print(f"RMSE ÷ MAE = {rmse / mae:.2f} 倍   R² 的评估集均值参照为 {y_true.mean():.2f}，不是部署基线")
print(f"分子 sse={sse:.2f}  分母 sst={sst:.1f}   sse÷sst={sse / sst:.3f}")
keep = y_true < 10
e2 = err[keep]
rmse2 = float(np.sqrt((e2 ** 2).mean())); mae2 = float(np.abs(e2).mean())
print(f"敏感性对照，暂不计入 21 那一点（正式评估不得据此删难例）: MAE={mae2:.2f}  RMSE={rmse2:.2f}  比值={rmse2 / mae2:.2f}")

print("=== 块二 ===")
np.random.seed(0)
n = 2000
income = np.random.uniform(0.5, 12, n)
age = np.random.uniform(1, 52, n)
rooms = np.random.uniform(2, 9, n)
y = 0.45*income - 0.008*age + 0.06*rooms + np.random.randn(n)*(0.05 + 0.06*income)
y = np.clip(y, 0.15, 5.0)
X = np.column_stack([income, age, rooms, np.ones(n)])
idx = np.random.permutation(n)
tr, te = idx[:1600], idx[1600:]
w, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
pred = X[te] @ w
res = y[te] - pred
skew = float(np.mean((res - res.mean())**3) / res.std()**3)
mae_b = float(np.mean(np.abs(res))); rmse_b = float(np.sqrt(np.mean(res ** 2)))
r2_b = 1 - float((res ** 2).sum()) / float(((y[te] - y[te].mean()) ** 2).sum())
naive = np.full_like(pred, y[tr].mean())
mae_n = float(np.mean(np.abs(y[te] - naive))); rmse_n = float(np.sqrt(np.mean((y[te] - naive) ** 2)))
r2_n = 1 - float(((y[te] - naive) ** 2).sum()) / float(((y[te] - y[te].mean()) ** 2).sum())
print(f"系数: 收入 {w[0]:.3f} 房龄 {w[1]:.3f} 房间 {w[2]:.3f} 截距 {w[3]:.3f}")
print(f"线性回归   MAE {mae_b:.4f}  RMSE {rmse_b:.4f}  R² {r2_b:.3f}  残差均值 {res.mean():+.4f} 偏度 {skew:+.3f}")
print(f"只会猜均值 MAE {mae_n:.4f}  RMSE {rmse_n:.4f}  R² {r2_n:.3f}")
print(f"真实值恰好 5.00 的样本: {(y[te] == 5.0).sum()} / {len(te)}（截断）")
lo, hi = res[y[te] < 2.5], res[y[te] >= 2.5]
print(f"低价段残差 std {lo.std():.4f} | 高价段残差 std {hi.std():.4f}（漏斗）")
print(f"RMSE ÷ MAE = {rmse_b / mae_b:.2f} 倍")
