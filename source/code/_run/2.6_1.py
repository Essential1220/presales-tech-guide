def make_data(n, flip=0):
    """真实规律: x > 0.5 -> 1; flip = 故意翻转 flip 个标签, 模拟标注噪声"""
    xs = [round(random.uniform(0, 1), 3) for _ in range(n)]
    ys = [1 if x > 0.5 else 0 for x in xs]
    idx = list(range(n))
    random.shuffle(idx)
    for i in idx[:flip]:
        ys[i] = 1 - ys[i]
    return xs, ys
