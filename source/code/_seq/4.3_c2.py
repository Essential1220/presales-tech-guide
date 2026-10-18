import numpy as np
vocab = ['我', '喜欢', '吃', '苹果', '<EOS>']
E = np.array([[1.,0,0,0],[0,1.,0,0],[0,0,1.,0],[0,0,0,1.],[.5,.5,.5,.5]])
Wout = np.array([[0.1,1.0,0.4,0.3,0.0],
                 [0.2,0.3,1.0,0.4,0.0],
                 [0.3,0.2,0.4,1.0,0.0],
                 [0.9,0.4,0.3,0.2,1.2]])   # (d=4 → 词表 5)

def step_by_step(prompt_ids, next_true):
    print(f"输入: {' '.join(vocab[i] for i in prompt_ids)} → 预测下一个词")
    X = E[prompt_ids]
    print(f"① 向量化 X 形状 {X.shape}")
    Wq, Wk, Wv = np.eye(4)*1.2, np.eye(4)*0.8, np.eye(4)
    Q, K, V = X@Wq, X@Wk, X@Wv
    S = Q @ K.T / 2.0
    A = np.exp(S); A /= A.sum(axis=1, keepdims=True)
    H = A @ V
    print(f"② 注意力权重（最后一行=当前位置该看谁）:\n{A.round(2)}")
    print(f"③ 融合后最后一行表示: {H[-1].round(2)}")
    logits = H[-1] @ Wout
    p = np.exp(logits - logits.max()); p /= p.sum()
    print(f"④ 词表打分 softmax: {p.round(3)}")
    pred = vocab[int(p.argmax())]
    print(f"⑤ 选出: {pred}（真实答案: {next_true}）")
    print()

step_by_step([0], '喜欢')
step_by_step([0, 1], '吃')


import numpy as np
rng = np.random.default_rng(42)

tokens = ['吃', '读', '看', '听', '游泳']
logits = np.array([3.0, 2.2, 2.0, 1.8, 1.0])

def sample(logits, T, n=10000):
    p = np.exp(logits / T); p = p / p.sum()
    counts = rng.choice(len(tokens), size=n, p=p)
    freq = np.bincount(counts, minlength=len(tokens)) / n
    return p, freq

for T in (0.5, 1.0, 2.0):
    p, freq = sample(logits, T)
    top = tokens[int(p.argmax())]
    print(f"T={T}: 概率 {[round(float(x),3) for x in p]} | 采样 1 万次最高频='{top}' ({freq.max():.0%})")
print("贪心(直接取 argmax):", tokens[int(logits.argmax())])
