def cond(corpus, total, alpha):
    w = [sum(r[i] for r in corpus) for i in range(len(vocab))]
    return w, [(c + alpha) / (total + alpha * len(vocab)) for c in w]
