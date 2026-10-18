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
