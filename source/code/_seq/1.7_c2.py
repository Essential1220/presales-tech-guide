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


import numpy as np

rng = np.random.default_rng(42)          # 固定种子，输出可复现
n, k = 2000, 40                          # 2000 笔交易，40 笔真欺诈：正类只占 2%
y = np.zeros(n, dtype=int); y[:k] = 1    # 前 40 行标成欺诈
rng.shuffle(y)                           # 打乱顺序，别让正类挤在前面

score = np.empty(n)                      # 模型给每笔交易打的"像欺诈吗"分（0~1）
score[y == 1] = np.clip(rng.normal(0.60, 0.18, k), 0, 1)        # 欺诈：整体偏高但很散
score[y == 0] = np.clip(rng.normal(0.25, 0.15, n - k), 0, 1)    # 正常：整体偏低

print("真实规模：2000 笔交易、40 笔欺诈（正类占 2%）")
for th in (0.5, 0.35):                   # 只改这一个数，看四个格子怎么重排
    p = (score >= th).astype(int)        # 打分不低于阈值就报欺诈
    TP = int(((y == 1) & (p == 1)).sum()); FP = int(((y == 0) & (p == 1)).sum())
    FN = int(((y == 1) & (p == 0)).sum()); TN = int(((y == 0) & (p == 0)).sum())
    acc = (TP + TN) / n
    prec = TP / (TP + FP); rec = TP / (TP + FN)
    print(f"阈值={th:.2f}  TP={TP:2d} FP={FP:3d} FN={FN:2d} TN={TN:4d}"
          f"  acc={acc:.3f}  prec={prec:.3f}  rec={rec:.3f}")
nothing = (y == 0).sum() / n             # 一个模型都不干：全猜正常
print(f"全猜正常：acc={nothing:.3f}  召回=0.000")
