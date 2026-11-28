import numpy as np

SENTENCES = ["我 吃 苹果", "我 吃 香蕉", "苹果 很 甜", "香蕉 很 甜",
             "汽车 跑 高速", "火车 跑 铁轨", "我 开 汽车", "我 坐 火车"]


def sigmoid(x):
    x = np.asarray(x)
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1 / (1 + e), e / (1 + e))


def one_step(v, u_pos, u_neg, lr):
    s_pos, s_neg = v @ u_pos, v @ u_neg
    loss = np.logaddexp(0, -s_pos) + np.logaddexp(0, s_neg)
    g_pos = sigmoid(s_pos) - 1.0
    g_neg = sigmoid(s_neg)
    grad_v = g_pos * u_pos + g_neg * u_neg
    new_u_pos = u_pos - lr * g_pos * v
    new_u_neg = u_neg - lr * g_neg * v
    new_v = v - lr * grad_v
    return {"s_pos": s_pos, "s_neg": s_neg, "loss": loss, "grad_v": grad_v,
            "new_v": new_v, "new_s_pos": new_v @ new_u_pos, "new_s_neg": new_v @ new_u_neg}


def pairs(window=1):
    vocab = sorted({w for s in SENTENCES for w in s.split()})
    idx = {w: i for i, w in enumerate(vocab)}
    out = []
    for s in SENTENCES:
        ws = s.split()
        for i, w in enumerate(ws):
            for j in range(max(0, i - window), min(len(ws), i + window + 1)):
                if j != i:
                    out.append((idx[w], idx[ws[j]]))
    return vocab, idx, out


def train(dim=8, epochs=300, lr=0.05, k=3, seed=0):
    rng = np.random.default_rng(seed)
    vocab, idx, data = pairs()
    V = len(vocab)
    W_in = rng.normal(0, 0.1, (V, dim))
    W_out = np.zeros((V, dim))
    for _ in range(epochs):
        for c, o in data:
            negs = rng.integers(0, V, k)
            targets = np.concatenate(([o], negs[negs != o]))
            v = W_in[c].copy()
            old_out = W_out[targets].copy()
            g = sigmoid(old_out @ v)
            g[0] -= 1.0
            grad_v = g @ old_out
            # Repeated negatives accumulate at the same pre-update state.
            np.add.at(W_out, targets, -lr * g[:, None] * v)
            W_in[c] -= lr * grad_v
    return vocab, idx, W_in


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    r = one_step(np.array([0.1, 0.2]), np.array([0.3, -0.1]), np.array([-0.2, 0.4]), lr=0.5)
    for key in ("s_pos", "s_neg", "loss", "new_s_pos", "new_s_neg"):
        print(key, round(float(r[key]), 4))
    print("grad_v", np.round(r["grad_v"], 4), "new_v", np.round(r["new_v"], 4))
    vocab, idx, W = train()
    for a, b in [("苹果", "香蕉"), ("汽车", "火车"), ("苹果", "汽车"), ("吃", "跑")]:
        print(f"cos({a},{b}) = {cos(W[idx[a]], W[idx[b]]):.3f}")


if __name__ == "__main__":
    main()
