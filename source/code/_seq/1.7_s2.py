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
