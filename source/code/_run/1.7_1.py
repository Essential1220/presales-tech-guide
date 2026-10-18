import numpy as np

y_true = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])   # 真实身份：前 5 个是正类
y_pred = np.array([1, 1, 1, 0, 0, 1, 0, 0, 0, 0])   # 模型判断：前 3 个抓对，第 6 个冤枉

# 四个格子各数一次：先同时满足两个条件，再 .sum() 把 True 的个数加起来
TP = int(((y_true == 1) & (y_pred == 1)).sum())   # 抓对的：第 1、2、3 个
FP = int(((y_true == 0) & (y_pred == 1)).sum())   # 冤枉的：第 6 个
FN = int(((y_true == 1) & (y_pred == 0)).sum())   # 漏掉的：第 4、5 个
TN = int(((y_true == 0) & (y_pred == 0)).sum())   # 放对的：第 7~10 个

acc  = (TP + TN) / len(y_true)     # 准确率：整体猜对的比例（会被不平衡骗）
prec = TP / (TP + FP)              # 精确率：报警里几成是真的（别冤枉好人）
rec  = TP / (TP + FN)              # 召回率：真坏人抓住了几成（别漏放）
f1   = 2 * prec * rec / (prec + rec)
print(f"混淆矩阵 TP={TP} FP={FP} FN={FN} TN={TN}")
print(f"acc={acc:.2f} precision={prec:.2f} recall={rec:.2f} f1={f1:.2f}")
# 准确率 0.70 看着还行，召回率 0.60 才说清失败：5 个坏人只抓到 3 个
