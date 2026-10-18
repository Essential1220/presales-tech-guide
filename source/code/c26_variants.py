# -*- coding: utf-8 -*-
"""2.6 核实：正文那段深树背答案代码的真实输出、深度全扫、噪声条数影响、sklearn 对账、
以及 CCP 临界 α 的手算校验。"""
import math
import random

random.seed(7)


def make_data(n, flip=0):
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
    maj = 1 if sum(ys) * 2 >= len(ys) else 0
    if depth >= max_depth or len(set(ys)) == 1 or len(ys) < 2:
        return ("leaf", maj)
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


def n_leaves(tree):
    return 1 if tree[0] == "leaf" else n_leaves(tree[2]) + n_leaves(tree[3])


def depth_of(tree):
    return 0 if tree[0] == "leaf" else 1 + max(depth_of(tree[2]), depth_of(tree[3]))


train_x, train_y = make_data(24, flip=4)
test_x, test_y = make_data(400, flip=0)

print("== 正文代码块真实输出（深度 1/2/3/100）==")
print(f"{'最大深度':>8} {'训练准确率':>10} {'测试准确率':>10}")
for d in (1, 2, 3, 100):
    tree = build(train_x, train_y, 0, d)
    print(f"{d:>8} {acc(tree, train_x, train_y):>10.2%} {acc(tree, test_x, test_y):>10.2%}")

print("\n== 中间档：深度 1~8 全扫，附上叶子数和真实深度 ==")
print(f"{'最大深度':>8} {'训练':>9} {'测试':>9} {'叶数':>5} {'实际深度':>7} {'训练错几条':>8}")
for d in range(1, 9):
    tree = build(train_x, train_y, 0, d)
    a_tr = acc(tree, train_x, train_y)
    print(f"{d:>8} {a_tr:>9.2%} {acc(tree, test_x, test_y):>9.2%} {n_leaves(tree):>5} "
          f"{depth_of(tree):>7} {round((1 - a_tr) * 24):>8}")
tree = build(train_x, train_y, 0, 100)
print(f"{'不限深':>8} {acc(tree, train_x, train_y):>9.2%} {acc(tree, test_x, test_y):>9.2%} "
      f"{n_leaves(tree):>5} {depth_of(tree):>7} {0:>8}")

print("\n== 改噪声条数 flip ==")
for flip in (0, 2, 4, 6, 8):
    random.seed(7)
    tx, ty = make_data(24, flip=flip)
    for d in (2, 100):
        t = build(tx, ty, 0, d)
        print(f"  flip={flip} 深度{d:>3}: 训练={acc(t, tx, ty):>7.2%} 测试={acc(t, test_x, test_y):>7.2%} "
              f"叶数={n_leaves(t)}")

print("\n== 改训练样本数（flip 仍为 4）==")
for n in (12, 24, 60, 200):
    random.seed(7)
    tx, ty = make_data(n, flip=4)
    t100 = build(tx, ty, 0, 100)
    t2 = build(tx, ty, 0, 2)
    print(f"  训练 {n:>3} 条：不限深 训练={acc(t100, tx, ty):>7.2%} 测试={acc(t100, test_x, test_y):>7.2%} 叶数={n_leaves(t100)}"
          f" | 深度2 测试={acc(t2, test_x, test_y):>7.2%}")

print("\n== 和 sklearn 对账（同一份 train/test）==")
from sklearn.tree import DecisionTreeClassifier
Xtr = [[v] for v in train_x]
Xte = [[v] for v in test_x]
for d in (1, 2, 3, 100, None):
    c = DecisionTreeClassifier(max_depth=d, random_state=0).fit(Xtr, train_y)
    print(f"  sklearn max_depth={str(d):>4}: 训练={c.score(Xtr, train_y):>7.2%} "
          f"测试={c.score(Xte, test_y):>7.2%} 叶数={c.get_n_leaves()} 深度={c.get_depth()}")
print("  sklearn 开了 ccp_alpha 后剪枝（α=0.02）:")
for a in (0.0, 0.02, 0.05, 0.1, 0.2):
    c = DecisionTreeClassifier(random_state=0, ccp_alpha=a).fit(Xtr, train_y)
    print(f"    α={a:<5}: 叶数={c.get_n_leaves():>3} 深度={c.get_depth():>2} "
          f"训练={c.score(Xtr, train_y):>7.2%} 测试={c.score(Xte, test_y):>7.2%}")

print("\n== CCP 手算校验：正文那两组 + 临界 α ==")
for (e_before, l_before, e_after, l_after) in ((2, 10, 3, 6), (1, 12, 4, 5), (2, 10, 3, 6)):
    for a in (0.1, 0.5):
        print(f"  剪前误差{e_before} 叶{l_before} / 剪后误差{e_after} 叶{l_after}: α={a} "
              f"剪前={e_before + a * l_before:.2f} 剪后={e_after + a * l_after:.2f} "
              f"{'剪' if e_after + a * l_after < e_before + a * l_before else '不剪'}")
    # 临界 α：让两者相等
    dl = l_before - l_after
    de = e_after - e_before
    print(f"    临界 α = Δ误差/Δ叶数 = {de}/{dl} = {de / dl:.4f}")
