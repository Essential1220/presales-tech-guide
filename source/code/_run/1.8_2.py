import numpy as np

np.random.seed(0)
n = 2000
income = np.random.uniform(0.5, 12, n)     # 家庭收入
age    = np.random.uniform(1, 52, n)       # 房龄
rooms  = np.random.uniform(2, 9, n)        # 房间数
# 真规律是线性的，但噪声随收入放大（越贵越飘）
y = 0.45*income - 0.008*age + 0.06*rooms + np.random.randn(n) * (0.05 + 0.06*income)
y = np.clip(y, 0.15, 5.0)                  # 采集口径：房价封顶 5.0，制造截断

X = np.column_stack([income, age, rooms, np.ones(n)])   # 最后一列给截距
idx = np.random.permutation(n)
tr, te = idx[:1600], idx[1600:]            # 1600 训练、400 测试
w, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)       # 基线模型：闭式解一行拟合
pred = X[te] @ w
res = y[te] - pred                         # 残差：真实减预测，残差分析从这行开始

skew = float(np.mean((res - res.mean())**3) / res.std()**3)
mae  = float(np.mean(np.abs(res)));  rmse = float(np.sqrt(np.mean(res ** 2)))
r2   = 1 - float((res ** 2).sum()) / float(((y[te] - y[te].mean()) ** 2).sum())
naive = np.full_like(pred, y[tr].mean())   # 笨办法：永远猜训练集平均房价
nres  = y[te] - naive
print(f"系数: 收入 {w[0]:.3f} 房龄 {w[1]:.3f} 房间 {w[2]:.3f} 截距 {w[3]:.3f}")
print(f"线性回归   MAE {mae:.4f}  RMSE {rmse:.4f}  R² {r2:.3f}  残差均值 {res.mean():+.4f} 偏度 {skew:+.3f}")
print(f"只会猜均值 MAE {np.mean(np.abs(nres)):.4f}  RMSE {np.sqrt(np.mean(nres ** 2)):.4f}  "
      f"R² {1 - float((nres ** 2).sum()) / float(((y[te] - y[te].mean()) ** 2).sum()):.3f}")
print(f"真实值恰好 5.00 的样本: {(y[te] == 5.0).sum()} / {len(te)}（截断）")
lo, hi = res[y[te] < 2.5], res[y[te] >= 2.5]
print(f"低价段残差 std {lo.std():.4f} | 高价段残差 std {hi.std():.4f}（漏斗）")
print(f"RMSE ÷ MAE = {rmse / mae:.2f} 倍")
