import numpy as np

rng = np.random.default_rng(0)
INTENTS = ["查询账单", "办理退订", "修改密码", "投诉处理", "开具发票", "更改套餐", "找回账号", "咨询资费"]
E = len(INTENTS)                      # 8 个意图
N_DIM, H = 64, 128                     # 词袋维度、隐藏层
W1 = rng.normal(0, 0.3, (N_DIM, H)); b1 = np.zeros(H)
W2 = rng.normal(0, 0.3, (H, E)); b2 = np.zeros(E)

def one_hot(i):
    x = np.zeros(N_DIM); x[i * 8:(i + 1) * 8] = 1.0   # 每个意图占词表的一段
    return x

def forward(X):
    h = np.maximum(X @ W1 + b1, 0)
    return h @ W2 + b2, h

def step(X, Y, lr):
    global W1, b1, W2, b2
    logits, h = forward(X)
    p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(len(Y)), Y] + 1e-9).mean()
    g = p; g[np.arange(len(Y)), Y] -= 1
    gW2, gb2 = h.T @ g / len(Y), g.mean(0)
    gh = g @ W2.T; gh[h <= 0] = 0
    gW1, gb1 = X.T @ gh / len(Y), gh.mean(0)
    W1 -= lr * gW1; b1 -= lr * gb1; W2 -= lr * gW2; b2 -= lr * gb2
    return loss

def make(n, noise, label_noise=0.0):
    X = np.stack([one_hot(i) for i in rng.integers(0, E, n)])
    for k in range(n):               # 模拟真实语料的"脏"：词袋里混进无关词
        X[k] += 0.5 * (rng.random(N_DIM) < noise)
    Y = X[:, :64].reshape(n, 8, 8).sum(2).argmax(1)
    for k in range(n):               # 标注噪声：同一句话标出两个意图——真实 SFT 数据的常态
        if rng.random() < label_noise:
            Y[k] = (Y[k] + 1 + rng.integers(0, E - 1)) % E
    return X, Y

Xtr, Ytr = make(240, 0.10, label_noise=0.10)   # 训练集：整理过的问法 + 一成标注噪声
Xva, Yva = make(80, 0.45)                      # 验证集：客户随口语气（更难，这才像上线）

def ce(X, Y):
    logits, _ = forward(X)
    p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    return -np.log(p[np.arange(len(Y)), Y] + 1e-9).mean()

best, best_w, best_ep, patience, bad = 9e9, None, 0, 4, 0
print("轮  训练loss  验证loss")
for ep in range(1, 61):
    idx = rng.permutation(len(Xtr))
    for s in range(0, len(Xtr), 16):  # batch=16
        sl = idx[s:s + 16]
        step(Xtr[sl], Ytr[sl], lr=0.06)
    tr, va = ce(Xtr, Ytr), ce(Xva, Yva)
    if ep % 3 == 0 or ep == 1:
        print(f"{ep:3d}   {tr:.3f}    {va:.3f}")
    if va < best - 1e-4:
        best, best_ep, bad = va, ep, 0
        best_w = (W1.copy(), b1.copy(), W2.copy(), b2.copy())   # ★ 存这一轮的权重
    else:
        bad += 1
        if bad >= patience:
            print(f"验证 loss 连续 {patience} 轮没创新低，早停于第 {ep} 轮（最佳在第 {best_ep} 轮，loss {best:.3f}）")
            W1, b1, W2, b2 = best_w                              # ★ 回滚到最佳那轮再交付
            break
logits, _ = forward(Xva)
acc = (logits.argmax(1) == Yva).mean()
print(f"验证集意图分类准确率: {acc:.0%}")
# 30 轮里验证 loss 最低的那一轮才是"该交付的模型"——不是最后一轮
