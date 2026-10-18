import numpy as np

corpus = ["我 吃 苹果", "我 吃 香蕉", "苹果 很 甜", "香蕉 很 甜",
          "汽车 跑 高速", "火车 跑 铁轨", "我 开 汽车", "我 坐 火车"]
words = [w for s in corpus for w in s.split()]
vocab = sorted(set(words))
idx = {w: i for i, w in enumerate(vocab)}
V = len(vocab)

# 共现矩阵：窗口=1，统计每个词的左右邻居
C = np.zeros((V, V))
for s in corpus:
    ws = s.split()
    for i, w in enumerate(ws):
        for j in (i - 1, i + 1):
            if 0 <= j < len(ws):
                C[idx[w], idx[ws[j]]] += 1

def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

print('词表:', vocab)
print('sim(苹果, 香蕉) =', round(cos(C[idx['苹果']], C[idx['香蕉']]), 3))
print('sim(苹果, 汽车) =', round(cos(C[idx['苹果']], C[idx['汽车']]), 3))
print('sim(汽车, 火车) =', round(cos(C[idx['汽车']], C[idx['火车']]), 3))
print('sim(吃, 跑)     =', round(cos(C[idx['吃']], C[idx['跑']]), 3))
