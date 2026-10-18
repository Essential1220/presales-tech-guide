import numpy as np, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

src = open('code/c42_embed_full.py', encoding='utf-8').read().split('print("词表大小:")')[0]
ns = {}
exec(src, ns)
vocab, idx, co, ppmi, sents = ns['vocab'], ns['idx'], ns['co'], ns['ppmi'], ns['sents']
print('总词位 =', sum(len(s) for s in sents), '| 词表', len(vocab), '| 格子', len(vocab) ** 2,
      '| 非零', int((co > 0).sum()), '| 空格占比 %.1f%%' % (100 * (co == 0).mean()))

pmi = np.log((co + 1e-9) * co.sum() / (co.sum(1)[:, None] * co.sum(0)[None, :] + 1e-9))


def build(mat, dim=16):
    U, S, _ = np.linalg.svd(mat)
    v = U[:, :dim] * S[:dim]
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def c(v, a, b):
    return float(v[idx[a]] @ v[idx[b]])


def top(v, w, k=3):
    s = v @ v[idx[w]]
    o = np.argsort(-s)
    return [(vocab[i], round(float(s[i]), 3)) for i in o if vocab[i] != w][:k]


P, N = build(ppmi), build(pmi)
print('\n[砍负分 PPMI] 悟空-行者 %.3f 悟空-金箍棒 %.3f 悟空-桌子 %.3f 在-金箍棒 %.3f'
      % (c(P, '悟空', '行者'), c(P, '悟空', '金箍棒'), c(P, '悟空', '桌子'), c(P, '在', '金箍棒')))
print('[留负分 PMI ] 悟空-行者 %.3f 悟空-金箍棒 %.3f 悟空-桌子 %.3f 在-金箍棒 %.3f'
      % (c(N, '悟空', '行者'), c(N, '悟空', '金箍棒'), c(N, '悟空', '桌子'), c(N, '在', '金箍棒')))
print('  近邻 悟空 PPMI', top(P, '悟空'), '| PMI', top(N, '悟空'))
print('  近邻 桌子 PPMI', top(P, '桌子'), '| PMI', top(N, '桌子'))
print('  PMI 最小值', round(float(pmi.min()), 3), '| 负格子数', int((pmi < 0).sum()))

s2 = [s for s in sents if '行者' not in s]
print('\n删掉含"行者"的句子：', len(sents), '→', len(s2), '句')


def pipeline(ss):
    v_ = sorted({w for s in ss for w in s})
    ix = {w: i for i, w in enumerate(v_)}
    m = np.zeros((len(v_), len(v_)))
    for s in ss:
        for i, w in enumerate(s):
            for u in s[max(0, i - 3):i + 4]:
                if u != w:
                    m[ix[w], ix[u]] += 1
    p = np.maximum(np.log((m + 1e-9) * m.sum() / (m.sum(1)[:, None] * m.sum(0)[None, :] + 1e-9)), 0)
    U, S, _ = np.linalg.svd(p)
    v = U[:, :16] * S[:16]
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    return v_, ix, v


v2, i2, V2 = pipeline(s2)
s = V2 @ V2[i2['悟空']]
o = np.argsort(-s)
print('词表', len(v2), '| 悟空近邻:', [(v2[i], round(float(s[i]), 3)) for i in o if v2[i] != '悟空'][:5])
print('悟空-桌子 %.3f' % float(V2[i2['悟空']] @ V2[i2['桌子']]))

# 换个数：删一句 vs 删一类
target = ['桌子', '上', '的', '水果', '被', '八戒', '吃', '光']
print('含"桌子"的句子数:', sum(1 for s in sents if '桌子' in s))
A = pipeline(sents)
B = pipeline([s for s in sents if s != target])
C = pipeline([s for s in sents if '桌子' not in s])
def cc(x, w1, w2):
    v_, ix, v = x
    return float(v[ix[w1]] @ v[ix[w2]])
print('原版      桌子-坐 %.3f 桌子-吃饭 %.3f 悟空-行者 %.3f' % (cc(A,'桌子','坐'), cc(A,'桌子','吃饭'), cc(A,'悟空','行者')))
print('删一句    桌子-坐 %.3f 桌子-吃饭 %.3f 悟空-行者 %.3f' % (cc(B,'桌子','坐'), cc(B,'桌子','吃饭'), cc(B,'悟空','行者')))
print('删 3 句   悟空-行者 %.3f｜词表 %d → %d｜桌子还在吗 %s｜含桌子的句子数 %d'
      % (cc(C,'悟空','行者'), len(A[0]), len(C[0]), '桌子' in C[0], sum(1 for s in sents if '桌子' in s)))
