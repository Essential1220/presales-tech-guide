import numpy as np
from sklearn.svm import SVC

X = np.array([[-3.0], [-1.0], [0.8], [1.0], [3.0]])
y = np.array([0, 0, 1, 1, 1])

print("== 错位点实验：0.8 为正类但贴着负类，不是已知脏标签 ==")
for C in (0.1, 1.0, 1000.0):
    m = SVC(kernel="linear", C=C).fit(X, y)
    pred = m.predict(X)
    bnd = -m.intercept_[0] / m.coef_[0][0]
    margin = 2.0 / np.linalg.norm(m.coef_[0])
    n_wrong = int((pred != y).sum())
    print(f"C={C:>7}: 分界点={bnd:+.4f} 2/||w||={margin:.4f} "
          f"预测={pred.tolist()} 真值={y.tolist()} 分错数={n_wrong} "
          f"n_support={m.n_support_.tolist()}")
    d = X[:, 0] - bnd
    print(f"          到决策面的距离: 负类最近={min(abs(X[y==0,0]-bnd)):.4f} "
          f"正类最近={min(abs(X[y==1,0]-bnd)):.4f}")

print()
print("== 四个干净点（无叛徒）的支持向量数 ==")
X4 = np.array([[-3.0], [-1.0], [1.0], [3.0]])
y4 = np.array([0, 0, 1, 1])
for C in (0.1, 1.0, 1000.0):
    m = SVC(kernel="linear", C=C).fit(X4, y4)
    bnd = -m.intercept_[0] / m.coef_[0][0]
    print(f"C={C:>7}: 分界点={bnd:+.4f} 2/||w||={2.0/np.linalg.norm(m.coef_[0]):.4f} "
          f"n_support={m.n_support_.tolist()} 支持向量={X4[m.support_].ravel().tolist()}")

print()
print("== XOR：三种核的训练准确率 ==")
XX = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])
yy = np.array([0, 0, 1, 1])
for name, kv in [("linear", dict(kernel="linear")),
                 ("poly2", dict(kernel="poly", degree=2)),
                 ("rbf", dict(kernel="rbf"))]:
    m = SVC(**kv).fit(XX, yy)
    print(f"{name}: 训练准确率={m.score(XX, yy):.2f} n_support={m.n_support_.tolist()}")
