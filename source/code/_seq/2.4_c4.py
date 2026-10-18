data = [("晴", 0, 0), ("晴", 1, 1), ("阴", 0, 1), ("阴", 1, 1), ("雨", 0, 0),
        ("雨", 1, 0), ("晴", 0, 0), ("阴", 1, 1), ("雨", 0, 1), ("晴", 1, 1)]
labels = np.array([d[2] for d in data])


def entropy(y):
    p = np.mean(y)                       # 正类占比
    if p in (0, 1): return 0.0           # 全是一类 → 不确定性为 0
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def info_gain(feature_idx):
    H = entropy(labels)                  # 切分前的熵
    rem = 0.0
    for v in {d[feature_idx] for d in data}:
        sub = labels[[d[feature_idx] == v for d in data]]
        rem += len(sub) / len(labels) * entropy(sub)   # 切分后的加权熵
    return H - rem                       # 信息增益 = 不确定性减少量

print(f"总熵={entropy(labels):.3f}")
print(f"按天气切的信息增益={info_gain(0):.3f}")
print(f"按周末切的信息增益={info_gain(1):.3f}")
# 增益大的特征先出现在树根——这就是决策树"贪心生长"的全部秘密


import numpy as np

# 10 个样本：天气/周末 → 是否出去玩
data = [("晴", 0, 0), ("晴", 1, 1), ("阴", 0, 1), ("阴", 1, 1), ("雨", 0, 0),
        ("雨", 1, 0), ("晴", 0, 0), ("阴", 1, 1), ("雨", 0, 1), ("晴", 1, 1)]
labels = np.array([d[2] for d in data])

def entropy(y):
    p = np.mean(y)                       # 正类占比
    if p in (0, 1): return 0.0           # 全是一类 → 不确定性为 0
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))

def info_gain(feature_idx):
    H = entropy(labels)                  # 切分前的熵
    rem = 0.0
    for v in {d[feature_idx] for d in data}:
        sub = labels[[d[feature_idx] == v for d in data]]
        rem += len(sub) / len(labels) * entropy(sub)   # 切分后的加权熵
    return H - rem                       # 信息增益 = 不确定性减少量

print(f"总熵={entropy(labels):.3f}")
print(f"按天气切的信息增益={info_gain(0):.3f}")
print(f"按周末切的信息增益={info_gain(1):.3f}")
