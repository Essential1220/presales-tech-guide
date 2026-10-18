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
