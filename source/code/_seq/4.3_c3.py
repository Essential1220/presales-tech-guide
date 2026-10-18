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


import torch

@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens=20, temperature=0.8, top_k=5):
    model.eval()
    ids = list(prompt_ids)                       # 已有的上下文
    for _ in range(max_new_tokens):
        # 每步把"目前全部文本"喂给模型，取最后一个位置的 logits
        logits = model(torch.tensor([ids]))[0, -1]

        # ── 采样策略：temperature 控随机性，top_k 截断长尾 ──
        logits = logits / temperature            # 温度高→更敢冒险
        vals, idxs = torch.topk(logits, top_k)   # 只在概率前 k 里选
        probs = torch.softmax(vals, dim=-1)
        next_id = idxs[torch.multinomial(probs, 1)].item()

        if next_id == EOS_ID:                    # 模型自己喊停
            break
        ids.append(next_id)                      # 拼到末尾，进入下一轮
    return ids

# 三个参数就是控制台上的三个旋钮：
# temperature=0 → 背书模式（几乎确定）；=1.2 → 天马行空（易胡说）
# top_k 越小输出越稳；max_new_tokens 直接换算成 API 账单上的钱
