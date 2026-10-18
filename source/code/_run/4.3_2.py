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
