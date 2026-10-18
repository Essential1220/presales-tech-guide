xs = [1, 2, 3, 4]
ys = [3, 5, 7, 9]                 # 例子里藏着规律 y = 2x + 1
table = dict(zip(xs, ys))         # {1: 3, 2: 5, 3: 7, 4: 9}
print("查表预测 x=6:", table.get(6, "没见过，答不出"))
