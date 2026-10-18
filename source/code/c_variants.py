"""一次性算出 1.4~1.10 各节"换个数/改哪会坏"要用的真实数字。"""
import numpy as np

def softmax(z):
    e = np.exp(z - np.max(z)); return e / e.sum()

print("== 1.4 换一组分数 ==")
s = softmax(np.array([2.0, 1.0, 0.5]))
print("  softmax(2,1,0.5) =", s.round(3), "和 =", round(float(s.sum()), 3), " argmax =", int(s.argmax()))

print("== 1.5 换种子 / 更高次数 ==")
for seed in (0, 1):
    np.random.seed(seed)
    x = np.linspace(0, 1, 12); y = 2 * x + 1 + np.random.normal(0, 0.15, x.shape)
    xs = np.linspace(0, 1, 100)
    for deg in (1, 10, 20):
        p = np.poly1d(np.polyfit(x, y, deg))
        print("  seed=%d deg=%2d train=%.4f test=%.4f" % (
            seed, deg, np.mean((p(x) - y) ** 2), np.mean((p(xs) - (2 * xs + 1)) ** 2)))

print("== 1.6 加大 λ ==")
np.random.seed(0)
x = np.linspace(0, 1, 12); y = 2 * x + 1 + np.random.normal(0, 0.15, x.shape)
X = np.vander(x, 11); xs = np.linspace(0, 1, 100); Xs = np.vander(xs, 11); truth = 2 * xs + 1
def ridge(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)
for lam in (0.1, 1.0, 10.0):
    w = ridge(X, y, lam)
    print("  λ=%-5s 范数=%6.3f train=%.4f test=%.4f" % (
        lam, np.linalg.norm(w), np.mean((X @ w - y) ** 2), np.mean((Xs @ w - truth) ** 2)))
def lasso_cd(X, y, lam, iters=2000):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        for j in range(X.shape[1]):
            r = y - X @ w + X[:, j] * w[j]
            rho = X[:, j] @ r; z = X[:, j] @ X[:, j]
            w[j] = np.sign(rho) * max(abs(rho) - lam, 0) / z
    return w
for lam in (0.1, 0.5, 2.0):
    w1 = lasso_cd(X, y, lam)
    print("  L1 λ=%-4s 非零 %d/10" % (lam, np.count_nonzero(np.abs(w1) > 1e-3)))

print("== 1.7 改一个预测 ==")
yt = np.array([1,1,1,1,1,0,0,0,0,0]); yp = np.array([1,1,1,0,0,1,0,0,0,0])
for name, yp2 in (("原样", yp), ("把第 6 个 1 改成 0", np.array([1,1,1,0,0,0,0,0,0,0]))):
    TP=int(((yt==1)&(yp2==1)).sum()); FP=int(((yt==0)&(yp2==1)).sum())
    FN=int(((yt==1)&(yp2==0)).sum()); TN=int(((yt==0)&(yp2==0)).sum())
    pr = TP/(TP+FP) if TP+FP else 0
    print("  %-18s TP=%d FP=%d FN=%d TN=%d 精确率=%.2f 召回率=%.2f 准确率=%.2f" % (
        name, TP, FP, FN, TN, pr, TP/(TP+FN), (TP+TN)/10))

print("== 1.7 真实规模换阈值 ==")
rng = np.random.default_rng(42)
nf, kf = 2000, 40
yf = np.zeros(nf, dtype=int); yf[:kf] = 1; rng.shuffle(yf)
score = np.empty(nf)
score[yf == 1] = np.clip(rng.normal(0.60, 0.18, kf), 0, 1)
score[yf == 0] = np.clip(rng.normal(0.25, 0.15, nf - kf), 0, 1)
preds = score
np.random.seed(0)
n = 2000
income = np.random.uniform(0.5, 12, n); age = np.random.uniform(1, 52, n); rooms = np.random.uniform(2, 9, n)
y = 0.45*income - 0.008*age + 0.06*rooms + np.random.randn(n)*(0.05 + 0.06*income)
y = np.clip(y, 0.15, 5.0)
X = np.column_stack([income, age, rooms, np.ones(n)])
idx = np.random.permutation(n); tr, te = idx[:1600], idx[1600:]
w, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
pred = X[te] @ w; res = y[te] - pred
for th in (0.7, 0.9):
    p2 = (score >= th).astype(int) if False else (preds >= th).astype(int)
    TP=int(((yf==1)&(p2==1)).sum()); FP=int(((yf==0)&(p2==1)).sum())
    FN=int(((yf==1)&(p2==0)).sum()); TN=int(((yf==0)&(p2==0)).sum())
    print("  欺诈检测 阈值=%.2f: TP=%d FP=%d FN=%d TN=%d acc=%.3f prec=%.3f rec=%.3f" % (
        th,TP,FP,FN,TN,(TP+TN)/len(yf),TP/(TP+FP) if TP+FP else 0,TP/(TP+FN)))

print("== 1.8 把异常值从 21 改成 12 ==")
y_true = np.array([3.0, 5.0, 2.5, 7.0, 21.0]); y_pred = np.array([2.8, 5.2, 2.4, 6.8, 8.0])
for name, last in (("原样 21", 21.0), ("改成 12", 12.0), ("改成 9", 9.0)):
    yt2 = y_true.copy(); yt2[-1] = last
    err = y_pred - yt2
    sse = float((err**2).sum()); sst = float(((yt2 - yt2.mean())**2).sum())
    print("  %-8s MAE=%.2f RMSE=%.2f R²=%.3f 比值=%.2f" % (
        name, np.abs(err).mean(), np.sqrt(np.mean(err**2)), 1 - sse/sst,
        np.sqrt(np.mean(err**2))/np.abs(err).mean()))

print("== 1.9 换一种排法 ==")
liked = {"A", "C"}; N = 4
for name, ranked in (("B A D C E", ["B","A","D","C","E"]), ("D A B C E", ["D","A","B","C","E"]),
                     ("A B C D E", ["A","B","C","D","E"])):
    hits = [1 if it in liked else 0 for it in ranked[:N]]
    dcg = sum(h/np.log2(i+2) for i,h in enumerate(hits))
    idcg = sum(1/np.log2(i+2) for i in range(len(liked)))
    print("  %-10s hits=%s 精准率=%.2f 召回率=%.2f DCG=%.3f NDCG=%.3f" % (
        name, hits, sum(hits)/N, sum(hits)/len(liked), dcg, dcg/idcg))
