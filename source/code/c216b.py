import numpy as np
from sklearn.datasets import make_moons
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

X, y = make_moons(n_samples=600, noise=0.25, random_state=42)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
sc = StandardScaler().fit(Xtr)
Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
print(f"训练 {len(Xtr)} 点 / 测试 {len(Xte)} 点，标准化后 C=1，RBF 核")
print("gamma  训练准确率  测试准确率  支持向量数")
for g in (0.05, 0.5, 2, 10, 50):
    m = SVC(kernel='rbf', C=1, gamma=g).fit(Xtr, ytr)
    print(f"{g:>6}  {m.score(Xtr,ytr):.3f}       {m.score(Xte,yte):.3f}       "
          f"{m.n_support_.sum()}")

# 时间开销随样本数
import time
for n in (1000, 2000, 4000, 8000):
    Xb, yb = make_moons(n_samples=n, noise=0.3, random_state=1)
    t0 = time.perf_counter()
    SVC(kernel='rbf').fit(Xb, yb)
    print(f"n={n:>5}  训练 {time.perf_counter()-t0:.2f} 秒")
