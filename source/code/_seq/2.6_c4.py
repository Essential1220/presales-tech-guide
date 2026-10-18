def make_data(n, flip=0):
    """真实规律: x > 0.5 -> 1; flip = 故意翻转 flip 个标签, 模拟标注噪声"""
    xs = [round(random.uniform(0, 1), 3) for _ in range(n)]
    ys = [1 if x > 0.5 else 0 for x in xs]
    idx = list(range(n))
    random.shuffle(idx)
    for i in idx[:flip]:
        ys[i] = 1 - ys[i]
    return xs, ys


def build(xs, ys, depth, max_depth):
    """一维特征的递归切分树: 每次选信息增益最大的阈值"""
    maj = 1 if sum(ys) * 2 >= len(ys) else 0
    if depth >= max_depth or len(set(ys)) == 1 or len(ys) < 2:
        return ("leaf", maj)                      # 停机: 到深度/纯了/样本太少 -> 叶
    cand = sorted(set(xs))
    cuts = [(a + b) / 2 for a, b in zip(cand, cand[1:])]
    best, best_g = None, -1.0
    H = entropy(ys)
    for t in cuts:
        left = [y for x, y in zip(xs, ys) if x <= t]
        right = [y for x, y in zip(xs, ys) if x > t]
        if not left or not right:
            continue
        g = H - (len(left) * entropy(left) + len(right) * entropy(right)) / len(ys)
        if g > best_g:
            best_g, best = g, t
    if best is None or best_g <= 0:
        return ("leaf", maj)
    lx, ly = zip(*[(x, y) for x, y in zip(xs, ys) if x <= best])
    rx, ry = zip(*[(x, y) for x, y in zip(xs, ys) if x > best])
    return ("split", best,
            build(list(lx), list(ly), depth + 1, max_depth),
            build(list(rx), list(ry), depth + 1, max_depth))


def predict(tree, x):
    while tree[0] == "split":
        tree = tree[2] if x <= tree[1] else tree[3]
    return tree[1]

def acc(tree, xs, ys):
    return sum(1 for x, y in zip(xs, ys) if predict(tree, x) == y) / len(ys)

train_x, train_y = make_data(24, flip=4)   # 24 条训练样本, 其中 4 条标签被标错
test_x, test_y = make_data(400, flip=0)    # 400 条干净测试样本, 代表真实规律

print(f"{'最大深度':>8} {'训练准确率':>10} {'测试准确率':>10}")
for d in (1, 2, 3, 100):
    tree = build(train_x, train_y, 0, d)   # max_depth=100 当作"不限深"
    print(f"{d:>8} {acc(tree, train_x, train_y):>10.2%} {acc(tree, test_x, test_y):>10.2%}")


import math
import random

random.seed(7)

def make_data(n, flip=0):
    """真实规律: x > 0.5 -> 1; flip = 故意翻转 flip 个标签, 模拟标注噪声"""
    xs = [round(random.uniform(0, 1), 3) for _ in range(n)]
    ys = [1 if x > 0.5 else 0 for x in xs]
    idx = list(range(n))
    random.shuffle(idx)
    for i in idx[:flip]:
        ys[i] = 1 - ys[i]
    return xs, ys

def entropy(ys):
    if not ys:
        return 0.0
    p = sum(ys) / len(ys)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))

def build(xs, ys, depth, max_depth):
    """一维特征的递归切分树: 每次选信息增益最大的阈值"""
    maj = 1 if sum(ys) * 2 >= len(ys) else 0
    if depth >= max_depth or len(set(ys)) == 1 or len(ys) < 2:
        return ("leaf", maj)                      # 停机: 到深度/纯了/样本太少 -> 叶
    cand = sorted(set(xs))
    cuts = [(a + b) / 2 for a, b in zip(cand, cand[1:])]
    best, best_g = None, -1.0
    H = entropy(ys)
    for t in cuts:
        left = [y for x, y in zip(xs, ys) if x <= t]
        right = [y for x, y in zip(xs, ys) if x > t]
        if not left or not right:
            continue
        g = H - (len(left) * entropy(left) + len(right) * entropy(right)) / len(ys)
        if g > best_g:
            best_g, best = g, t
    if best is None or best_g <= 0:
        return ("leaf", maj)
    lx, ly = zip(*[(x, y) for x, y in zip(xs, ys) if x <= best])
    rx, ry = zip(*[(x, y) for x, y in zip(xs, ys) if x > best])
    return ("split", best,
            build(list(lx), list(ly), depth + 1, max_depth),
            build(list(rx), list(ry), depth + 1, max_depth))

def predict(tree, x):
    while tree[0] == "split":
        tree = tree[2] if x <= tree[1] else tree[3]
    return tree[1]

def acc(tree, xs, ys):
    return sum(1 for x, y in zip(xs, ys) if predict(tree, x) == y) / len(ys)

train_x, train_y = make_data(24, flip=4)   # 24 条训练样本, 其中 4 条标签被标错
test_x, test_y = make_data(400, flip=0)    # 400 条干净测试样本, 代表真实规律

print(f"{'最大深度':>8} {'训练准确率':>10} {'测试准确率':>10}")
for d in (1, 2, 3, 100):
    tree = build(train_x, train_y, 0, d)   # max_depth=100 当作"不限深"
    print(f"{d:>8} {acc(tree, train_x, train_y):>10.2%} {acc(tree, test_x, test_y):>10.2%}")
# 不限深(100 层)训练 100%, 但把 4 条错标也背了下来, 测试反而掉到 80% 以下
