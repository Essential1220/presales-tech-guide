xs = [1, 2, 3, 4]
ys = [3, 5, 7, 9]                 # 例子里藏着规律 y = 2x + 1
table = dict(zip(xs, ys))         # {1: 3, 2: 5, 3: 7, 4: 9}
print("查表预测 x=6:", table.get(6, "没见过，答不出"))


n = len(xs)
xb, yb = sum(xs) / n, sum(ys) / n
w = sum((x - xb) * (y - yb) for x, y in zip(xs, ys)) / sum((x - xb) ** 2 for x in xs)
b = yb - w * xb
print(f"学出的规律: y = {w:.0f}x + {b:.0f}")
print("预测 x=6:", w * 6 + b)      # 见过规律就能答新题


xs = [1, 2, 3, 4]
ys = [3, 5, 7, 9]                 # 例子里藏着规律 y = 2x + 1

# 方式一：死记硬背（查表）
table = dict(zip(xs, ys))
print("查表预测 x=6:", table.get(6, "没见过，答不出"))

# 方式二：学规律——最小二乘拟合 y = wx + b
n = len(xs)
xb, yb = sum(xs) / n, sum(ys) / n
w = sum((x - xb) * (y - yb) for x, y in zip(xs, ys)) / sum((x - xb) ** 2 for x in xs)
b = yb - w * xb
print(f"学出的规律: y = {w:.0f}x + {b:.0f}")
print("预测 x=6:", w * 6 + b)      # 见过的没答出，没见过的反而答得出
