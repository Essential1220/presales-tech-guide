"""NumPy 从零训练的合成单标签分类 toy；不是 LLM 微调或 SFT 实验。"""
import numpy as np

INTENTS = ["查询账单", "办理退订", "修改密码", "投诉处理", "开具发票", "更改套餐", "找回账号", "咨询资费"]
E = len(INTENTS)
N_DIM, H = 64, 128


def one_hot(i):
    x = np.zeros(N_DIM)
    x[i * 8:(i + 1) * 8] = 1.0
    return x


def forward(X, weights):
    W1, b1, W2, b2 = weights
    h = np.maximum(X @ W1 + b1, 0)
    return h @ W2 + b2, h


def step(X, Y, lr, weights):
    W1, b1, W2, b2 = weights
    logits, h = forward(X, weights)
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(len(Y)), Y] + 1e-9).mean()
    g = p
    g[np.arange(len(Y)), Y] -= 1
    gW2, gb2 = h.T @ g / len(Y), g.mean(0)
    gh = g @ W2.T
    gh[h <= 0] = 0
    gW1, gb1 = X.T @ gh / len(Y), gh.mean(0)
    W1 -= lr * gW1
    b1 -= lr * gb1
    W2 -= lr * gW2
    b2 -= lr * gb2
    return loss


def make(n, noise, rng, label_noise=0.0):
    X = np.stack([one_hot(i) for i in rng.integers(0, E, n)])
    for k in range(n):  # 合成特征噪声，不代表真实语料分布
        X[k] += 0.5 * (rng.random(N_DIM) < noise)
    Y = X.reshape(n, E, 8).sum(2).argmax(1)
    for k in range(n):  # 随机替换成错误的单标签，不是多意图/多标签标注
        if rng.random() < label_noise:
            Y[k] = (Y[k] + 1 + rng.integers(0, E - 1)) % E
    return X, Y


def ce(X, Y, weights):
    logits, _ = forward(X, weights)
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return float(-np.log(p[np.arange(len(Y)), Y] + 1e-9).mean())


def train(max_epochs=60, patience=4, seed=0, verbose=True):
    """固定种子复现早停；任何停止路径均交付验证 loss 最低的权重。"""
    if max_epochs < 1 or patience < 1:
        raise ValueError("max_epochs 和 patience 必须为正整数")
    rng = np.random.default_rng(seed)
    weights = (rng.normal(0, 0.3, (N_DIM, H)), np.zeros(H),
               rng.normal(0, 0.3, (H, E)), np.zeros(E))
    Xtr, Ytr = make(240, 0.10, rng, label_noise=0.10)
    Xva, Yva = make(80, 0.45, rng)
    best, best_w, best_ep, bad = float('inf'), None, 0, 0
    history = []
    stop_reason = 'max_epochs'
    if verbose:
        print("合成分类 toy：演示验证集早停，不是 LLM/SFT 的效果证据")
        print("轮  训练loss  验证loss")
    for ep in range(1, max_epochs + 1):
        idx = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), 16):
            sl = idx[s:s + 16]
            step(Xtr[sl], Ytr[sl], lr=0.06, weights=weights)
        tr, va = ce(Xtr, Ytr, weights), ce(Xva, Yva, weights)
        history.append({'epoch': ep, 'training_loss': tr, 'validation_loss': va})
        if verbose and (ep % 3 == 0 or ep == 1):
            print(f"{ep:3d}   {tr:.3f}    {va:.3f}")
        # 记录严格最低 loss；min_delta 仅用于判断是否重置耐心。
        improved = va < best - 1e-4
        if va < best:
            best, best_ep = va, ep
            best_w = tuple(w.copy() for w in weights)
        bad = 0 if improved else bad + 1
        if bad >= patience:
            stop_reason = 'early_stop'
            if verbose:
                print(f"验证 loss 连续 {patience} 轮无显著改善，早停于第 {ep} 轮")
            break
    weights = best_w  # 无条件恢复：包括跑满 max_epochs 的路径
    restored_loss = ce(Xva, Yva, weights)
    logits, _ = forward(Xva, weights)
    acc = float((logits.argmax(1) == Yva).mean())
    if verbose:
        if stop_reason == 'max_epochs':
            print(f"达到最大训练轮数 {max_epochs}")
        print(f"已恢复最佳第 {best_ep} 轮：验证 loss {restored_loss:.12f}")
        print(f"验证集意图分类准确率: {acc:.0%}")
    return {'weights': weights, 'validation': (Xva, Yva), 'history': history,
            'epochs': ep, 'best_epoch': best_ep, 'best_loss': best,
            'restored_loss': restored_loss, 'accuracy': acc, 'stop_reason': stop_reason}


if __name__ == '__main__':
    train()
