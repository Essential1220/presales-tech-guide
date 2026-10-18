vocab = ['免费', '中奖', '发票', '会议', '项目']
spam = [[3, 2, 0, 0, 0], [2, 3, 0, 0, 1], [4, 1, 0, 1, 0], [1, 2, 1, 0, 0]]
ham  = [[0, 0, 2, 3, 2], [1, 0, 0, 2, 3], [0, 0, 3, 1, 1], [0, 0, 1, 4, 2]]
doc_s = sum(sum(r) for r in spam)      # 垃圾类总词数 = 21
doc_h = sum(sum(r) for r in ham)       # 正常类总词数 = 25


def cond(corpus, total, alpha):
    w = [sum(r[i] for r in corpus) for i in range(len(vocab))]
    return w, [(c + alpha) / (total + alpha * len(vocab)) for c in w]


mail = [2, 0, 1, 1, 0]
ls = math.log(0.5) + sum(c * math.log(p) for c, p in zip(mail, ps) if c)
lh = math.log(0.5) + sum(c * math.log(p) for c, p in zip(mail, ph) if c)
post = math.exp(ls) / (math.exp(ls) + math.exp(lh))


# 2.17-A 朴素贝叶斯手算一遍：小语料、条件概率、判决、平滑的必要性、独立假设的代价
import math
import random

vocab = ['免费', '中奖', '发票', '会议', '项目']
spam = [[3, 2, 0, 0, 0],
        [2, 3, 0, 0, 1],
        [4, 1, 0, 1, 0],
        [1, 2, 1, 0, 0]]
ham = [[0, 0, 2, 3, 2],
       [1, 0, 0, 2, 3],
       [0, 0, 3, 1, 1],      # “中奖”在正常类一次都没出现
       [0, 0, 1, 4, 2]]

doc_s = sum(sum(r) for r in spam)
doc_h = sum(sum(r) for r in ham)
print(f'① 语料：垃圾 {len(spam)} 封共 {doc_s} 个词，正常 {len(ham)} 封共 {doc_h} 个词；'
      f'先验各 {len(spam) / (len(spam) + len(ham)):.3f}')


def cond(corpus, total, alpha):
    w = [sum(r[i] for r in corpus) for i in range(len(vocab))]
    return w, [(c + alpha) / (total + alpha * len(vocab)) for c in w]


for alpha, tag in ((0.0, '不平滑'), (1.0, '拉普拉斯平滑 α=1')):
    ws, ps = cond(spam, doc_s, alpha)
    wh, ph = cond(ham, doc_h, alpha)
    print(f'\n   {tag}：P(词|类) = (该词次数 + α) / (该类词数总量 + α × 词表大小)')
    print(f"    {'词':<5}{'垃圾次数':>9}{'P(词|垃圾)':>12}{'正常次数':>9}{'P(词|正常)':>12}")
    for i, v in enumerate(vocab):
        print(f'    {v:<5}{ws[i]:>9}{ps[i]:>12.4f}{wh[i]:>9}{ph[i]:>12.4f}')

mail = [2, 0, 1, 1, 0]
print('\n② 新邮件「免费 免费 发票 会议」：取对数把连乘变成加法')
for alpha, tag in ((0.0, '不平滑'), (1.0, '平滑 α=1')):
    _, ps = cond(spam, doc_s, alpha)
    _, ph = cond(ham, doc_h, alpha)
    ls = math.log(0.5) + sum(c * math.log(p) for c, p in zip(mail, ps) if c)
    lh = math.log(0.5) + sum(c * math.log(p) for c, p in zip(mail, ph) if c)
    mx = max(ls, lh)
    post = math.exp(ls - mx) / (math.exp(ls - mx) + math.exp(lh - mx))
    print(f'   {tag}：log(垃圾侧) = {ls:.3f}｜log(正常侧) = {lh:.3f}｜P(垃圾|邮件) = {post:.3f} '
          f'→ {"垃圾" if post > 0.5 else "正常"}')

print('\n③ 平滑为什么必须')
wh, _ = cond(ham, doc_h, 0.0)
print(f'   “中奖”在正常类出现 {wh[1]} 次 → 不平滑 P(中奖|正常) = 0，'
      f'任何含该词的邮件，正常侧连乘直接归零（log = -inf），一票否决')
_, ph1 = cond(ham, doc_h, 1.0)
print(f'   平滑：分子 +1、分母加 α×词表大小 = {doc_h}+{len(vocab)} = {doc_h + len(vocab)}，'
      f'P(中奖|正常) = {ph1[1]:.4f}（小而不为 0，可以参与投票）')

print('\n④ 独立假设的代价：做一个对照实验（特征独立 vs 特征共现）')
rng = random.Random(7)
words = 8          # 8 个 0/1 特征词


def make(cooccur):
    """cooccur=False：所有特征彼此独立；True：词 6 与词 0 在垃圾邮件里高度绑定"""
    rows = []
    for _ in range(6000):
        is_spam = rng.random() < 0.5
        x = [0] * words
        if is_spam:
            hit = [rng.random() < 0.35 for _ in range(6)]
            for j in range(6):
                x[j] = int(hit[j])
            if cooccur:
                x[6] = int(hit[0] and rng.random() < 0.95) or int(hit[0])   # 词 0 出现基本必带词 6
            else:
                x[6] = int(rng.random() < 0.35)
            x[7] = int(rng.random() < 0.3)
        else:
            x = [int(rng.random() < 0.12) for _ in range(words)]
        rows.append((is_spam, x))
    return rows


def fit(rows):
    ps, ph = [0] * words, [0] * words
    ns = nh = 0
    for y, x in rows:
        tgt = ps if y else ph
        if y:
            ns += 1
        else:
            nh += 1
        for j, v in enumerate(x):
            tgt[j] += v
    ps = [(c + 1) / (ns + 2) for c in ps]
    ph = [(c + 1) / (nh + 2) for c in ph]
    return ps, ph, ns / (ns + nh)


def score_all(ps, ph, prior, rows):
    out = []
    for y, x in rows:
        ls = math.log(prior) + sum(math.log(p if v else 1 - p) for p, v in zip(ps, x))
        lh = math.log(1 - prior) + sum(math.log(p if v else 1 - p) for p, v in zip(ph, x))
        out.append((math.exp(ls) / (math.exp(ls) + math.exp(lh)), y))
    return out


def calibration(scored, bins=((0, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01))):
    gaps, detail = [], []
    for lo, hi in bins:
        sub = [(p, y) for p, y in scored if lo <= p < hi]
        if not sub:
            continue
        pm = sum(p for p, _ in sub) / len(sub)
        am = sum(1 for _, y in sub if y) / len(sub)
        gaps.append(abs(pm - am))
        detail.append((lo, hi, len(sub), pm, am))
    return sum(gaps) / len(gaps), detail


print(f"   {'数据集':<22}{'平均绝对偏差':>12}{'最大单箱偏差':>12}{'准确率':>9}")
for tag, cooc in (('特征全独立（假设成立）', False), ('词 0 与词 6 强共现（假设破了）', True)):
    data = make(cooc)
    ps, ph, prior = fit(data[:2000])
    scored = score_all(ps, ph, prior, data[2000:])
    mae, detail = calibration(scored)
    acc = sum(1 for p, y in scored if (p > 0.5) == y) / len(scored)
    worst = max(d[3] - d[4] for d in detail)
    print(f'   {tag:<22}{mae:>12.3f}{abs(worst):>12.3f}{acc:>9.3f}')
    if cooc:
        print('     分箱明细（预测均值 vs 实际比例）：')
        for lo, hi, n_, pm, am in detail:
            print(f'       [{lo:.1f}, {hi:.1f}) n={n_:>4}  预测 {pm:.3f}  实际 {am:.3f}  差 {pm - am:+.3f}')
print('   → 结论看数：共现让同一个证据被连乘两遍，概率刻度偏离实际频率；')
print('     而准确率（排序+阈值）几乎不掉。所以朴素贝叶斯的分数适合做排序和切阈值，')
print('     不适合直接当“可信概率”报给客户——要报概率就得再做一层概率校准。')


W_SPAM = [1.9 if w in VOCAB[:12] else (0.45 if w in VOCAB[12:24] else 1.0) for w in VOCAB]
W_HAM  = [0.45 if w in VOCAB[:12] else (1.9 if w in VOCAB[12:24] else 1.0) for w in VOCAB]
chosen = [rng.choices(range(len(VOCAB)), weights=probs)[0] for _ in range(14)]


raw = np.asarray(sub.sum(axis=0)).ravel()          # 原始次数
smoothed = raw + self.alpha                          # 分子 +α
self.lik_[cls] = np.log(smoothed / smoothed.sum())   # 分母只加这一次，直接存对数
sp = self.log_prior_[1] + C @ self.lik_[1]           # 矩阵乘法 = 全部文档一次判完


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
    for alpha, tag in ((0.0, 'α=0'), (1.0, 'α=1')):
        m = MyMultinomialNB(alpha=max(alpha, 1e-9)).fit(Ctr[idx], ytr[idx])
        try:
            a = roc_auc_score(yte, m.predict_proba(Cte)[:, 1])
        except Exception:
            a = float('nan')
        print(f'    训练 {n:>4} 条｜{tag}  AUC {a:.3f}', end='   ')
    print()
print('  → 数据薄的时候，α=0 会因为某个词没出现过而一票否决（③ 里那个 -inf），AUC 明显受损；'
      '数据够了以后两者接近。')
