# 2.17-B 规模化：自己实现的多项式贝叶斯，和 sklearn 对账，并补齐全套指标
import math
import random

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, MultinomialNB

rng = random.Random(2024)

# ── 语料：40 个词。12 个偏垃圾、12 个偏正常、16 个纯噪声；两类分布刻意重叠 ──
VOCAB = (['中奖', '免费', '点击', '领取', '发票', '代开', '礼品', '限时', '注册', '奖品', '速联', '试用']
         + ['会议', '项目', '预算', '排期', '议程', '合同', '法务', '培训', '报名', '季度', '报告', '附件']
         + [f'词{i}' for i in range(16)])
# 权重差 1.9 倍 + 每条只抽 9 个词：信号真实但单条判不准，指标才有分辨力
W_SPAM = [1.9 if w in VOCAB[:12] else (0.45 if w in VOCAB[12:24] else 1.0) for w in VOCAB]
W_HAM = [0.45 if w in VOCAB[:12] else (1.9 if w in VOCAB[12:24] else 1.0) for w in VOCAB]


def _normalize(w):
    t = sum(w)
    return [x / t for x in w]


P_SPAM, P_HAM = _normalize(W_SPAM), _normalize(W_HAM)


def make_corpus(n):
    """每条文档 = 按类别词分布有放回抽 14 个词（所以是真正的计数，不是 0/1）"""
    docs, labels = [], []
    for _ in range(n):
        spam = rng.random() < 0.35
        probs = P_SPAM if spam else P_HAM
        chosen = [rng.choices(range(len(VOCAB)), weights=probs)[0] for _ in range(14)]
        docs.append(' '.join(VOCAB[i] for i in chosen))
        labels.append(1 if spam else 0)
    return docs, np.array(labels)


docs, y = make_corpus(2400)
Xtr, Xte, ytr, yte = train_test_split(docs, y, test_size=0.3, random_state=0, stratify=y)
vec = CountVectorizer(analyzer=lambda s: s.split())     # 中文按预切好的空格词
Ctr, Cte = vec.fit_transform(Xtr), vec.transform(Xte)
print(f'① 语料 {len(docs)} 条｜词表 {len(vec.vocabulary_)} 个词｜'
      f'垃圾占比 {y.mean():.1%}｜训练 {len(Xtr)} / 测试 {len(Xte)}')


class MyMultinomialNB:
    """教学版多项式朴素贝叶斯：数频率 + 拉普拉斯平滑 + 对数域判决"""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, C, y):
        self.prior_ = {}
        self.lik_ = {}
        V = C.shape[1]
        for cls in (0, 1):
            sub = C[y == cls]
            self.prior_[cls] = sub.shape[0] / C.shape[0]
            raw = np.asarray(sub.sum(axis=0)).ravel()            # 原始次数
            smoothed = raw + self.alpha                          # 分子 +α
            # 分母是“原始总次数 + α × 词表大小”，只加一次；加两遍就会和库实现对不上
            self.lik_[cls] = np.log(smoothed / smoothed.sum())   # 直接存对数
            self.log_prior_ = {c: math.log(p) for c, p in self.prior_.items()}
        return self

    def predict_log_proba(self, C):
        # 对数域相加，天然规避下溢（对应 ③ 里“取对数把连乘变加法”）
        sp = self.log_prior_[1] + C @ self.lik_[1]
        sh = self.log_prior_[0] + C @ self.lik_[0]
        return np.stack([np.asarray(sh), np.asarray(sp)], axis=1)

    def predict_proba(self, C):
        lg = self.predict_log_proba(C)
        mx = lg.max(axis=1, keepdims=True)
        e = np.exp(lg - mx)
        return e / e.sum(axis=1, keepdims=True)


mine = MyMultinomialNB(alpha=1.0).fit(Ctr, ytr)
sk = MultinomialNB(alpha=1.0).fit(Ctr, ytr)
bn = BernoulliNB(alpha=1.0).fit(Ctr, ytr)

pm, ps = mine.predict_proba(Cte), sk.predict_proba(Cte)
print(f'\n② 与 sklearn 对账：两份概率矩阵最大差 = {np.abs(pm - ps).max():.2e}'
      f'（应接近机器精度，说明手写实现无误）')


def report(name, proba):
    pred = (proba[:, 1] > 0.5).astype(int)
    acc = (pred == yte).mean()
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average='binary', zero_division=0)
    aucr = roc_auc_score(yte, proba[:, 1])
    print(f'   {name:<26}准确率 {acc:.3f}｜精确率 {p:.3f}｜召回率 {r:.3f}｜F1 {f1:.3f}｜AUC {aucr:.3f}')
    return acc, p, r, f1, aucr


print('\n③ 三个模型在同一份测试集上（正类=垃圾）：')
report('我的实现（多项 + 平滑）', pm)
report('sklearn MultinomialNB', ps)
report('sklearn BernoulliNB', bn.predict_proba(Cte))

# ④ 阈值挪杠杆：呼应 1.7
print('\n④ 同一个模型，挪阈值就是在精确率和召回率之间换（对应 1.7 那根跷跷板）：')
sp = ps[:, 1]
print(f"   {'阈值':>6}{'判为垃圾数':>10}{'精确率':>9}{'召回率':>9}{'F1':>8}")
for t in (0.3, 0.5, 0.7, 0.9):
    pred = (sp > t).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average='binary', zero_division=0)
    print(f'   {t:>6.1f}{pred.sum():>10}{p:>9.3f}{r:>9.3f}{f1:>8.3f}')

# ⑤ 数据量与平滑的关系：小数据时平滑更明显
print('\n⑤ 训练数据越少，平滑的影响越大（看 AUC）：')
for n in (20, 60, 200, 800, 1600):
    idx = np.arange(n)
    for alpha, tag in ((0.0, 'α≈0（数值epsilon）'), (1.0, 'α=1')):
        m = MyMultinomialNB(alpha=max(alpha, 1e-9)).fit(Ctr[idx], ytr[idx])
        try:
            a = roc_auc_score(yte, m.predict_proba(Cte)[:, 1])
        except Exception:
            a = float('nan')
        print(f'    训练 {n:>4} 条｜{tag}  AUC {a:.3f}', end='   ')
    print()
print('  → 数据薄的时候，α≈0 会因未出现词得到极小概率、AUC 明显受损；数据够了以后两者接近。')
print('     这里用 1e-9 避免 log(0) 与 0/0，因此不是严格 α=0 的零概率实验。')
