import numpy as np
tokens = ['好', '的', '了', '啊']
logits = np.array([2.0, 1.8, 1.6, 1.2])

def gen(penalty=None, n=12):
    out, counts = [], {}
    for _ in range(n):
        l = logits.copy()
        if penalty:
            for tok, c in counts.items():
                if c:
                    l[tokens.index(tok)] /= penalty ** c   # 出现越多罚得越狠
        tok = tokens[int(l.argmax())]   # 贪心解码
        out.append(tok); counts[tok] = counts.get(tok, 0) + 1
    return ''.join(out)

print('贪心无惩罚:        ', gen())
print('重复惩罚=2.0:      ', gen(2.0))
print('重复惩罚=1.5:      ', gen(1.5))
