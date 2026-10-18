# 1.8 要用的三档数：①5 个点手算对账 ②10 个点的中间档（误差均匀时 RMSE 还比 MAE 大吗）③2000 单基线原样复现
import numpy as np

print("--- A: 本节那 5 个点 ---")
y_true = np.array([3.0, 5.0, 2.5, 7.0, 21.0])
y_pred = np.array([2.8, 5.2, 2.4, 6.8, 8.0])
err = y_pred - y_true
mae = np.abs(err).mean(); mse = (err ** 2).mean(); rmse = np.sqrt(mse)
r2 = 1 - (err ** 2).sum() / ((y_true - y_true.mean()) ** 2).sum()
mape = (np.abs(err) / np.abs(y_true)).mean() * 100
print("误差 =", err, " 平均 =", round(float(err.mean()), 4))
print("MAE=%.2f MSE=%.2f RMSE=%.2f R2=%.3f MAPE=%.1f%%" % (mae, mse, rmse, r2, mape))
print("RMSE/MAE = %.2f 倍" % (rmse / mae))
m = y_true < 10
e2 = err[m]
print("去掉异常值: MAE=%.2f RMSE=%.2f  比值=%.2f" % (np.abs(e2).mean(), np.sqrt((e2**2).mean()),
      np.sqrt((e2**2).mean()) / np.abs(e2).mean()))

print("--- B: 10 个点、误差都差不多大 ---")
e = np.array([0.2, -0.2, 0.1, 0.2, -0.3, 0.1, -0.2, 0.4, -0.2, 0.1])
sq = e ** 2
print("绝对值逐个 =", list(np.abs(e)))
print("平方逐个   =", [round(float(v), 2) for v in sq])
print("Σ|e|=%.2f ÷10 = MAE %.2f | Σe²=%.2f ÷10 = MSE %.3f | RMSE=√%.3f = %.3f"
      % (np.abs(e).sum(), np.abs(e).mean(), sq.sum(), sq.mean(), sq.mean(), np.sqrt(sq.mean())))
print("RMSE/MAE = %.2f 倍（本节日例子是 %.2f 倍）" % (np.sqrt(sq.mean()) / np.abs(e).mean(), rmse / mae))

print("--- C: 2000 单基线，照书里那段原样跑 ---")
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
print("系数: 收入 %.3f 房龄 %.3f 房间 %.3f 截距 %.3f" % tuple(w))
print("残差均值 %+.4f | 标准差 %.4f | 偏度 %+.3f" % (res.mean(), res.std(), skew))
print("真实值恰好 5.00 的样本: %d / %d" % ((y[te] == 5.0).sum(), len(te)))
lo, hi = res[y[te] < 2.5], res[y[te] >= 2.5]
print("低价段残差 std %.4f | 高价段残差 std %.4f" % (lo.std(), hi.std()))
m_, r_ = np.mean(np.abs(res)), np.sqrt(np.mean(res**2))
print("MAE %.4f vs RMSE %.4f，差 %.4f" % (m_, r_, r_ - m_))
sse = float((res ** 2).sum()); sst = float(((y[te] - y[te].mean()) ** 2).sum())
print("这份 400 个测试点上的 R² = %.3f" % (1 - sse / sst))
