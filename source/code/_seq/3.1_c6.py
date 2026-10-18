z = np.dot(self.w, xi) + self.b      # ① 加权求和
y_pred = 1 if z >= 0 else 0          # ② 判断：过线就是 1
error = yi - y_pred                  # ③ 误差：只有 -1、0、+1 三种
if error != 0:                       # ④ 错了才改，改的幅度正比于这个样本的输入
    self.w += self.lr * error * xi
    self.b += self.lr * error


X = (X - X.min(0)) / (X.max(0) - X.min(0))   # 每一列各自减最小、除以极差 → 全部落到 0~1


import numpy as np

class Perceptron:
    def __init__(self, lr=1.0, n_iterations=100):
        self.lr = lr                    # 学习率 η
        self.n_iterations = n_iterations

    def fit(self, X, y):
        self.w = np.zeros(X.shape[1])   # 权重从 0 开始
        self.b = 0.0
        for epoch in range(self.n_iterations):
            errors = 0
            for xi, yi in zip(X, y):
                z = np.dot(self.w, xi) + self.b      # ① 加权求和
                y_pred = 1 if z >= 0 else 0          # ② 激活判断
                error = yi - y_pred                  # ③ 算误差
                if error != 0:                       # ④ 错了才更新
                    self.w += self.lr * error * xi
                    self.b += self.lr * error
                    errors += 1
            if errors == 0:                          # 全对 = 学会了
                print(f"第 {epoch+1} 轮收敛，w={self.w.round(2)}, b={self.b:.2f}")
                return
            print(f"   第 {epoch+1} 轮：还有 {errors} 个样本判错，"
                  f"w={self.w.round(2)} b={self.b:.2f}")

# 身高体重 → 偏瘦(0)/偏胖(1)，先做 Min-Max 归一化再训练
X = np.array([[175,71],[160,63],[172,69],[162,65],[170,66],
              [164,67],[168,64],[166,69],[165,62],[168,72]])
X = (X - X.min(0)) / (X.max(0) - X.min(0))
y = np.array([0,1,0,1,0,1,0,1,0,1])
Perceptron(lr=1.0).fit(X, y)


w, b = np.zeros(2), 0.0
for _ in range(100):
    for xi, yi in zip(X, y):
        err = yi - step(xi @ w + b)
        w += err * xi; b += err          # 和上面感知机完全一样的规则


h_or  = step(X @ np.array([1, 1]) - 0.5)     # 至少一个是 1
h_and = step(X @ np.array([1, 1]) - 1.5)     # 两个都是 1
out   = step(h_or - h_and - 0.5)             # 是或、但不是与 = 异或


import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])                     # 异或：两个输入不同才是 1
step = lambda z: (z >= 0).astype(int)          # 感知机的判断：z ≥ 0 输出 1

# 1) 单层感知机：用 3.1 的更新规则练 100 轮
w, b = np.zeros(2), 0.0
for _ in range(100):
    for xi, yi in zip(X, y):
        err = yi - step(xi @ w + b)            # 猜对了 err=0，什么都不改
        w += err * xi
        b += err
print("单层感知机准确率:", np.mean(step(X @ w + b) == y))   # 一条直线最多分对一半

# 2) 两层：第一层两个神经元分别算"或""与"，第二层算"是或、但不是与"
h_or  = step(X @ np.array([1, 1]) - 0.5)       # 至少一个是 1
h_and = step(X @ np.array([1, 1]) - 1.5)       # 两个都是 1
out   = step(h_or - h_and - 0.5)
print("两层网络输出:", out, " 目标:", y)
