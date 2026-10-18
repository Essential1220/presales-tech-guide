mail = [2, 0, 1, 1, 0]
ls = math.log(0.5) + sum(c * math.log(p) for c, p in zip(mail, ps) if c)
lh = math.log(0.5) + sum(c * math.log(p) for c, p in zip(mail, ph) if c)
post = math.exp(ls) / (math.exp(ls) + math.exp(lh))
