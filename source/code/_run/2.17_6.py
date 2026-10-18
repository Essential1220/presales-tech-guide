raw = np.asarray(sub.sum(axis=0)).ravel()          # 原始次数
smoothed = raw + self.alpha                          # 分子 +α
self.lik_[cls] = np.log(smoothed / smoothed.sum())   # 分母只加这一次，直接存对数
sp = self.log_prior_[1] + C @ self.lik_[1]           # 矩阵乘法 = 全部文档一次判完
