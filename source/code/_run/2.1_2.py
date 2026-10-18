n = len(xs)
xb, yb = sum(xs) / n, sum(ys) / n
w = sum((x - xb) * (y - yb) for x, y in zip(xs, ys)) / sum((x - xb) ** 2 for x in xs)
b = yb - w * xb
print(f"学出的规律: y = {w:.0f}x + {b:.0f}")
print("预测 x=6:", w * 6 + b)      # 见过规律就能答新题
