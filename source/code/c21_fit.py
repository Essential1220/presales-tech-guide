# 2.1：查表 vs 最小二乘学规律，含"改哪会坏"两个变体
def fit(xs, ys, xq):
    n = len(xs); xb, yb = sum(xs)/n, sum(ys)/n
    w = sum((x-xb)*(y-yb) for x, y in zip(xs, ys)) / sum((x-xb)**2 for x in xs)
    b = yb - w*xb
    return w, b, w*xq + b
for name, xs, ys in (("原样 4 对", [1,2,3,4], [3,5,7,9]),
                     ("x=10 新题", [1,2,3,4], [3,5,7,9]),
                     ("最后一个 y 录成 100", [1,2,3,4], [3,5,7,100]),
                     ("加一个噪声点 (5,11.5)", [1,2,3,4,5], [3,5,7,9,11.5])):
    xq = 10 if name == "x=10 新题" else 6
    w, b, p = fit(xs, ys, xq)
    print("%-22s w=%.4f b=%.4f → y=%.4gx + %.4g → 预测 x=%d 得 %.2f" % (name, w, b, w, b, xq, p))
