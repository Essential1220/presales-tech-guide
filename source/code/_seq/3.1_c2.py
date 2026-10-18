z = np.dot(self.w, xi) + self.b      # ① 加权求和
y_pred = 1 if z >= 0 else 0          # ② 判断：过线就是 1
error = yi - y_pred                  # ③ 误差：只有 -1、0、+1 三种
if error != 0:                       # ④ 错了才改，改的幅度正比于这个样本的输入
    self.w += self.lr * error * xi
    self.b += self.lr * error


X = (X - X.min(0)) / (X.max(0) - X.min(0))   # 每一列各自减最小、除以极差 → 全部落到 0~1
