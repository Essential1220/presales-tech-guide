# -*- coding: utf-8 -*-
"""3.15 变体实测：基线、半径、隐藏层宽度、特征选错、阈值移动。"""
import numpy as np


def make(n=400, r=1.0, seed=0):
    np.random.seed(seed)          # 与正文同口径：旧版 np.random，撒点结果一致
    X = np.random.uniform(-2, 2, size=(n, 2))
    y = (np.sqrt((X ** 2).sum(1)) < r).astype(float)
    return X, y


sig = lambda z: 1 / (1 + np.exp(-z))


def logistic(F, y, steps=3000, lr=0.5, thr=0.5):
    F = np.c_[F, np.ones(len(F))]
    w = np.zeros(F.shape[1])
    for _ in range(steps):
        w -= lr * F.T @ (sig(F @ w) - y) / len(y)
    return np.mean((sig(F @ w) > thr) == y)


def twonet(X, y, hid=16, steps=5000, lr=1.0, act='tanh', seed=0):
    np.random.seed(seed)          # 正文在撒点后又用同一条随机流初始化，这里显式固定以便复现
    X, y = X.copy(), y.copy()
    W1 = np.random.randn(2, hid) * 0.5
    b1 = np.zeros(hid)
    W2 = np.random.randn(hid) * 0.5
    b2 = 0.0
    for _ in range(steps):
        a = X @ W1 + b1
        h = np.tanh(a) if act == 'tanh' else np.maximum(a, 0)
        p = sig(h @ W2 + b2)
        g = (p - y) / len(y)
        d = (1 - h ** 2) if act == 'tanh' else (a > 0).astype(float)
        gh = np.outer(g, W2) * d
        W2 -= lr * h.T @ g
        b2 -= lr * g.sum()
        W1 -= lr * X.T @ gh
        b1 -= lr * gh.sum(0)
    a = X @ W1 + b1
    h = np.tanh(a) if act == 'tanh' else np.maximum(a, 0)
    p = sig(h @ W2 + b2)
    alive = float(np.mean((h != 0).mean()))
    return float(np.mean((p > 0.5) == y)), alive


if __name__ == '__main__':
    X, y = make()
    print('=== A 正文口径复跑 ===')
    print(f'   圈内 {int(y.sum())} 个｜圈外 {int(len(y) - y.sum())} 个｜基线 1-y.mean() = {1 - y.mean():.3f}')
    print('   逻辑回归 + 原始特征:', round(logistic(X, y), 4))
    print('   逻辑回归 + 人工特征 r²:', round(logistic((X ** 2).sum(1, keepdims=True), y), 4))
    acc, alive = twonet(X, y)
    print('   两层网络 + 原始特征:', round(acc, 4), f'（对了 {round(acc * 400)}/400）')

    print('\n=== B 换个数：半径 1 → 1.5 / 0.5（类别比例变了，基线也变）===')
    for r in (0.5, 1.0, 1.5):
        Xr, yr = make(r=r)
        base = 1 - yr.mean()
        print(f'   半径 {r}: 圈内 {int(yr.sum())}｜圈外 {int(len(yr) - yr.sum())}｜"全猜圈外"基线 {base:.3f}'
              f'｜逻辑回归原始特征 {logistic(Xr, yr):.3f}｜加 r² {logistic((Xr ** 2).sum(1, keepdims=True), yr):.3f}')

    print('\n=== C 换个数：隐藏层宽度 1/2/4/16（seed 固定）===')
    for hid in (1, 2, 4, 16):
        a, al = twonet(X, y, hid=hid)
        print(f'   隐藏层 {hid:>2} 个神经元：准确率 {a:.4f}｜隐藏层非零激活比例 {al:.3f}')

    print('\n=== D 改哪会坏：人工特征选错了（只用 x1²，不含 x2²）===')
    print('   r² = x1² + x2²（正确）:', round(logistic((X ** 2).sum(1, keepdims=True), y), 4))
    print('   只给 x1²            :', round(logistic((X[:, 0:1] ** 2), y), 4))
    print('   只给 x1·x2（交叉项）  :', round(logistic((X[:, 0] * X[:, 1]).reshape(-1, 1), y), 4))
    print('   给 [x1², x2²] 两列    :', round(logistic(X ** 2, y), 4))

    print('\n=== E 改哪会坏：判阈从 0.5 挪到 0.3 / 0.7（类不平衡时后果不同）===')
    F2 = np.c_[X, np.ones(len(X))]
    for thr in (0.3, 0.5, 0.7):
        w = np.zeros(3)
        for _ in range(3000):
            w -= 0.5 * F2.T @ (sig(F2 @ w) - y) / len(y)
        p = sig(F2 @ w)
        print(f'   阈值 {thr}: 准确率 {np.mean((p > thr) == y):.3f}｜猜成圈内 {int((p > thr).sum())} 个点'
              f'（真实圈内 {int(y.sum())} 个）')

    print('\n=== F 改哪会坏：训练步数不够 / 学习率过大 ===')
    for steps, lr in ((30, 0.5), (3000, 0.5), (3000, 5.0)):
        print(f'   逻辑回归 steps={steps:<5} lr={lr}: 原始特征 {logistic(X, y, steps=steps, lr=lr):.4f}'
              f'｜加 r² {logistic((X ** 2).sum(1, keepdims=True), y, steps=steps, lr=lr):.4f}')

    print('\n=== G 改哪会坏：tanh 换成 relu（同一初始化、同一批数据）===')
    for act in ('tanh', 'relu'):
        a, al = twonet(X, y, act=act)
        print(f'   {act}: 准确率 {a:.4f}｜隐藏层非零激活比例 {al:.3f}')
