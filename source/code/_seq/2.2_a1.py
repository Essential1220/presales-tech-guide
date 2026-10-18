np.random.seed(0)                       # 定死随机数，读者跑出来和本文一模一样
area = np.random.uniform(90, 150, 100)
y = 2.5 * area + 30 + np.random.randn(100) * 15
x = area / 100                          # 换算成百平米，缩小 w、b 的量纲差异
