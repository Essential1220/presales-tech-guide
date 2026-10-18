# 2.2 补数字：线性模型硬拟合 0/1 标签会得到什么；以及 sigmoid 在 9 个点上的取值
import numpy as np
X = np.array([1., 2., 3., 4., 5.])
y_clf = np.array([0., 0., 0., 1., 1.])
y_reg = np.array([2.1, 3.9, 6.2, 7.8, 10.1])
sig = lambda z: 1 / (1 + np.exp(-z))

def gd(target, act, steps=2000, lr=0.01):
    w = b = 0.0; n = len(X)
    for _ in range(steps):
        pred = act(X * w + b)
        err = pred - target
        w -= lr * (err @ X) / n
        b -= lr * err.mean()
    return w, b

lw, lb = gd(y_clf, lambda z: z)
print("线性模型硬拟合 0/1：y = %.2fx + %.2f → x=1 得 %.2f、x=3 得 %.2f、x=5 得 %.2f"
      % (lw, lb, lw*1+lb, lw*3+lb, lw*5+lb))
print("  外推 x=8 → %.2f、x=12 → %.2f（概率不可能超过 1，这里已经越界）" % (lw*8+lb, lw*12+lb))
gw, gb = gd(y_reg, lambda z: z)
print("线性回归拟合房价：y = %.2fx + %.2f → x=6 得 %.1f、x=8 得 %.1f" % (gw, gb, gw*6+gb, gw*8+gb))
sw, sb = gd(y_clf, sig)
print("逻辑回归：w=%.2f b=%.2f → x=5 概率 %.2f、x=6 概率 %.2f、x=8 概率 %.2f"
      % (sw, sb, sig(sw*5+sb), sig(sw*6+sb), sig(sw*8+sb)))
print("sigmoid 取值表：", " ".join("z=%+d→%.3f" % (z, sig(z)) for z in range(-4, 5)))
print("交叉熵对比（真实=1 的两种预测）：")
for p in (0.9, 0.5, 0.1):
    print("  预测 p=%.1f → −ln(p) = %.2f" % (p, -np.log(p)))
