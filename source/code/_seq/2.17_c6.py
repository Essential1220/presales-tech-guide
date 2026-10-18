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
