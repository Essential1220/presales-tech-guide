# -*- coding: utf-8 -*-
"""3.8 变体实测：窗口大小、打破对称、共享上下文、查未登录词。"""
import numpy as np

BASE = ["我 吃 苹果", "我 吃 香蕉", "苹果 很 甜", "香蕉 很 甜",
        "汽车 跑 高速", "火车 跑 铁轨", "我 开 汽车", "我 坐 火车"]


def build(corpus, half=1):
    words = [w for s in corpus for w in s.split()]
    vocab = sorted(set(words))
    idx = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    C = np.zeros((V, V))
    for s in corpus:
        ws = s.split()
        for i, w in enumerate(ws):
            for j in range(i - half, i + half + 1):
                if 0 <= j < len(ws) and j != i:
                    C[idx[w], idx[ws[j]]] += 1
    return vocab, idx, C


def cos(a, b):
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d else 0.0


def sims(tag, corpus, half=1):
    vocab, idx, C = build(corpus, half)
    out = {p: round(cos(C[idx[p[0]]], C[idx[p[1]]]), 3) for p in
           (('苹果', '香蕉'), ('苹果', '汽车'), ('汽车', '火车'), ('吃', '跑'), ('苹果', '高速'), ('吃', '很'))}
    print(f'{tag}（窗口±{half}，词表 {len(vocab)}）:')
    for k, v in out.items():
        print(f'   sim{k} = {v}')
    return out


def build_lower_only(corpus):
    """只删下界检查：j < 0 时靠 Python 负索引静默绕到句尾。"""
    v = sorted({w for s in corpus for w in s.split()})
    ix = {w: i for i, w in enumerate(v)}
    M = np.zeros((len(v), len(v)))
    wrap = 0
    for s in corpus:
        ws = s.split()
        for i, w in enumerate(ws):
            for j in (i - 1, i + 1):
                if j < 0:
                    wrap += 1
                if j < len(ws):
                    M[ix[w], ix[ws[j]]] += 1
    return M, wrap


def main():
    print('=== A 正文口径复跑（窗口±1）===')
    sims('原版', BASE)

    print('\n=== B 换个数：窗口放大到 ±2 ===')
    sims('窗口±2', BASE, half=2)

    print('\n=== C 改哪会坏：加一句「苹果 很 酸」（打破苹果的上下文完全对称）===')
    sims('加了「苹果 很 酸」', BASE + ['苹果 很 酸'])

    print('\n=== D1 计数不变例：「我」出现在 6 句里，六项相似度不变 ===')
    heavy = BASE + ['我 去 高速', '我 看 铁轨']
    sims('「我」变高频', heavy)
    print('   窗口±1只计相邻词：「我」新增邻居是「去」「看」，不是「高速」「铁轨」。')
    print('   苹果、香蕉、汽车、火车、吃、跑、很的行计数不变；高速新增邻居「去」，与苹果仍无交集。')
    print('   因而这六项相似度不变，不能由全局词频升高推断相似度必然升高。')

    print('\n=== D2 共享上下文例：新增「苹果 我 汽车」（窗口±1）===')
    shared = BASE + ['苹果 我 汽车']
    sims('两行新增共享邻居「我」', shared)
    vocab, idx, C = build(shared)
    for w in ['苹果', '汽车']:
        nz = {vocab[j]: int(C[idx[w], j]) for j in range(len(vocab)) if C[idx[w], j] > 0}
        print(f'   {w}: {nz}')
    print('   两行仅共享「我」：点积 1，各自范数 sqrt(3)，余弦从 0 → 1/(sqrt(3)*sqrt(3)) = 1/3。')
    print('   变化来自具体窗口中的共享邻居，而不是全局词频本身；苹果与汽车在此窗口并不直接相邻。')

    print('\n=== E 各词的行向量（非零项），用来手算对账 ===')
    vocab, idx, C = build(BASE)
    for w in ['苹果', '香蕉', '汽车', '火车', '吃', '跑']:
        nz = {vocab[j]: int(C[idx[w], j]) for j in range(len(vocab)) if C[idx[w], j] > 0}
        print(f'   {w}: {nz}')

    print('\n=== F 查一个语料里没有的词 ===')
    try:
        C[idx['橘子']]
    except KeyError as e:
        print('   KeyError:', e, '→ 共现矩阵给未登录词连一个位置都没有')

    print('\n=== G 改哪会坏：删掉越界检查的两种后果 ===')
    vocab, idx, C_norm = build(BASE, half=1)
    V = len(vocab)
    M_bad, wrap = build_lower_only(BASE)
    fake = [(vocab[i], vocab[j]) for i in range(V) for j in range(V) if M_bad[i, j] > 0 and C_norm[i, j] == 0]
    print(f'   只删下界：静默 wrap {wrap} 次｜非零格子 {int((C_norm > 0).sum())} → {int((M_bad > 0).sum())}｜假配对 {fake}')
    for a, b in (('苹果', '香蕉'), ('苹果', '汽车'), ('汽车', '火车'), ('吃', '很')):
        print(f'   sim({a},{b}) 正常 {cos(C_norm[idx[a]], C_norm[idx[b]]):.3f} → 只删下界 {cos(M_bad[idx[a]], M_bad[idx[b]]):.3f}')

    try:
        C_all = np.zeros((V, V))
        for s in BASE:
            ws = s.split()
            for i, w in enumerate(ws):
                for j in (i - 1, i + 1):
                    C_all[idx[w], idx[ws[j]]] += 1        # 上下界都不检查
    except IndexError as e:
        print('   整个检查都删：当场 IndexError:', e)


if __name__ == '__main__':
    main()
