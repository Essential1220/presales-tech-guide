# -*- coding: utf-8 -*-
"""2.17 补充实测：换一封邮件走一遍 + 改哪会坏"""
import math
import random

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support

WORDS = ['免费', '中奖', '发票', '会议', '项目']
SPAM = [10, 8, 1, 1, 1]      # 垃圾类共 21 个词
HAM = [1, 0, 6, 10, 8]       # 正常类共 25 个词
NS, NH = sum(SPAM), sum(HAM)
prior = 0.5


def probs(alpha):
    ps = [(c + alpha) / (NS + alpha * len(WORDS)) for c in SPAM]
    ph = [(c + alpha) / (NH + alpha * len(WORDS)) for c in HAM]
    return ps, ph


print("=== A 换一封邮件自己走一遍（α=1）===")
ps, ph = probs(1.0)
print("平滑后 P(词|垃圾):", [round(p, 4) for p in ps])
print("平滑后 P(词|正常):", [round(p, 4) for p in ph])
for doc in ("免费 中奖 中奖 发票 会议", "发票 会议 会议 项目 项目"):
    cnt = [doc.split().count(w) for w in WORDS]
    ls = math.log(prior)
    lh = math.log(prior)
    parts = []
    for k, (w, n) in enumerate(zip(WORDS, cnt)):
        if n == 0:
            continue
        ls += n * math.log(ps[k])
        lh += n * math.log(ph[k])
        parts.append(f"{w}×{n}")
    mx = max(ls, lh)
    p_spam = math.exp(ls - mx) / (math.exp(ls - mx) + math.exp(lh - mx))
    print(f"\n邮件「{doc}」 计数 {cnt}（{'、'.join(parts)}）")
    print(f"  log(垃圾侧) = {ls:.4f}   log(正常侧) = {lh:.4f}")
    print(f"  P(垃圾|邮件) = {p_spam:.4f} → {'垃圾' if p_spam > 0.5 else '正常'}")

print("\n=== B1 关掉平滑（α=0），邮件里带一个正常类没见过的词 ===")
ps0, ph0 = probs(0.0)
print("α=0 时 P(中奖|正常) =", ph0[1], "→ log =", math.log(ph0[1]) if ph0[1] > 0 else "-inf")
cnt = [1, 1, 1, 0, 0]
lh0 = math.log(prior) + sum((math.log(p) if p > 0 else float('-inf')) * n
                            for p, n in zip(ph0, cnt))
print("邮件「免费 中奖 发票」正常侧连乘 =", 0.0 * 0, "数学上 = 0，log =", lh0, "→ 强制判垃圾")
p_raw = prior * ps0[0] * ps0[1] * ps0[2]
h_raw = prior * ph0[0] * ph0[1] * ph0[2]
print(f"不归一：垃圾侧原始概率 = {p_raw:.3e}，正常侧 = {h_raw:.3e}（一个 0 把整侧抹平）")

print("\n=== B2 不取对数、直接连乘会下溢吗（真实语料）===")
rng = random.Random(2024)
VOCAB = (['中奖', '免费', '点击', '领取', '发票', '代开', '礼品', '限时', '注册', '奖品', '速联', '试用']
         + ['会议', '项目', '预算', '排期', '议程', '合同', '法务', '培训', '报名', '季度', '报告', '附件']
         + [f'词{i}' for i in range(16)])
W_SPAM = [1.9 if w in VOCAB[:12] else (0.45 if w in VOCAB[12:24] else 1.0) for w in VOCAB]
W_HAM = [0.45 if w in VOCAB[:12] else (1.9 if w in VOCAB[12:24] else 1.0) for w in VOCAB]


def norm(w):
    t = sum(w)
    return [x / t for x in w]


P_SPAM, P_HAM = norm(W_SPAM), norm(W_HAM)


def make_corpus(n):
    docs, labels = [], []
    for _ in range(n):
        spam = rng.random() < 0.35
        probs_ = P_SPAM if spam else P_HAM
        chosen = [rng.choices(range(len(VOCAB)), weights=probs_)[0] for _ in range(14)]
        docs.append(' '.join(VOCAB[i] for i in chosen))
        labels.append(1 if spam else 0)
    return docs, np.array(labels)


docs, y = make_corpus(2400)
Xtr, Xte, ytr, yte = train_test_split(docs, y, test_size=0.3, random_state=0, stratify=y)
vec = CountVectorizer(analyzer=lambda s: s.split())
Ctr, Cte = vec.fit_transform(Xtr), vec.transform(Xte)
sk = MultinomialNB(alpha=1.0).fit(Ctr, ytr)
CP = np.exp(sk.class_log_prior_)
lg = sk.predict_log_proba(Cte)


def naive_product(rows, k):
    """把 log_proba 还原成概率再逐词连乘，模拟'不取对数'的写法"""
    lp = np.exp(sk.feature_log_prob_[k])
    out = []
    for r in rows:
        v = float(CP[k])
        for w, c in r:
            v *= lp[w] ** c
        out.append(v)
    return np.array(out)


for L in (14, 60, 120, 300, 800):
    bag = [(0, L)]          # 单个词重复 L 次，模拟长文档
    got = naive_product([bag], 1)
    print(f"文档长度 {L:>4} 个证据：直连乘 = {got[0]:.3e} → 是否等于 0：{got[0] == 0.0}")

print("\n=== B3 平滑分母加两遍的 bug 会偏多少 ===")


class MyNB:
    def __init__(self, alpha=1.0, double_bug=False):
        self.alpha = alpha
        self.double = double_bug

    def fit(self, C, y):
        V = C.shape[1]
        self.lik_, self.log_prior_ = {}, {}
        for cls in (0, 1):
            sub = C[y == cls]
            self.log_prior_[cls] = math.log(sub.shape[0] / C.shape[0])
            raw = np.asarray(sub.sum(axis=0)).ravel()
            sm = raw + self.alpha
            den = sm.sum() + (self.alpha * V if self.double else 0.0)
            self.lik_[cls] = np.log(sm / den)
        return self

    def predict_proba(self, C):
        lgm = np.stack([self.log_prior_[0] + C @ self.lik_[0],
                        self.log_prior_[1] + C @ self.lik_[1]], axis=1)
        e = np.exp(lgm - lgm.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)


right = MyNB(1.0).fit(Ctr, ytr).predict_proba(Cte)
buggy = MyNB(1.0, True).fit(Ctr, ytr).predict_proba(Cte)
skp = sk.predict_proba(Cte)
print(f"手写正确版 vs sklearn：{np.abs(right - skp).max():.2e}")
print(f"手写有 bug 版 vs sklearn：{np.abs(buggy - skp).max():.2e}")
flip = int(((buggy[:, 1] > .5) != (skp[:, 1] > .5)).sum())
print(f"有 bug 版判错的条数：{flip} 条（测试集共 {len(yte)} 条）")
print(f"有 bug 版 AUC = {roc_auc_score(yte, buggy[:,1]):.4f}，正确版 = {roc_auc_score(yte, right[:,1]):.4f}")

print("\n=== B4 先验被写错（真实 33.6%，手填 0.5）===")
lik = sk.feature_log_prob_
for tag, pr in (("真实 " + f"{CP[1]:.3f}", float(CP[1])),
                ("手填 0.5", 0.5), ("手填 0.05", 0.05)):
    ls = math.log(pr) + Cte @ lik[1]
    lh = math.log(1 - pr) + Cte @ lik[0]
    e = np.stack([lh, ls], 1)
    e = np.exp(e - e.max(1, keepdims=True))
    pp = (e / e.sum(1, keepdims=True))[:, 1]
    pred = (pp > 0.5).astype(int)
    p_, r_, f_, _ = precision_recall_fscore_support(yte, pred, average='binary', zero_division=0)
    print(f"  先验={tag}: 判为垃圾 {pred.sum():>3} 条｜精确率 {p_:.3f}｜召回率 {r_:.3f}｜F1 {f_:.3f}")

print("\n=== B5 测试时词表里没有这个词，会怎样 ===")
extra = vec.transform(['未知词 未知词 中奖 免费 点击'])
print(f"  已知词命中 {int((np.asarray(extra.todense()) > 0).sum())} 个（词表外的词直接不占列）")
print("  →  unseen 词被静默忽略；若线上词分布漂移，模型看不见新词的证据")

print("\n=== B6 把词频压成 0/1（只用伯努利口径）在重复词多的语料上 ===")
sk01 = MultinomialNB(alpha=1.0).fit((Ctr > 0).astype(int), ytr)
print(f"  多项式（用次数）AUC = {roc_auc_score(yte, sk.predict_proba(Cte)[:,1]):.4f}")
print(f"  把次数压成 0/1 后 AUC = {roc_auc_score(yte, sk01.predict_proba((Cte > 0).astype(int))[:,1]):.4f}")
bn = BernoulliNB(alpha=1.0).fit(Ctr.toarray(), ytr)
print(f"  BernoulliNB（训练集也只用 0/1）在测试集上 AUC = {roc_auc_score(yte, bn.predict_proba(Cte.toarray())[:,1]):.4f}")
