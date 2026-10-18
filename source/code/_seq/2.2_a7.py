lin_w, lin_b = gd(y_reg, lambda z: z)                # 线性回归：不加激活
sig = lambda z: 1 / (1 + np.exp(-z))                 # sigmoid：压到 0~1
log_w, log_b = gd(y_clf.astype(float), sig)          # .astype(float)：整数标签会截断小数

print(f"线性回归: y = {lin_w:.2f}x + {lin_b:.2f}  → 预测 x=6 → {lin_w*6+lin_b:.1f}")
print(f"逻辑回归: P(买|x=6) = {sig(log_w*6+log_b):.2f}  → 大于 0.5 判为买")
