X = np.array([[1.0, 1.0], [1.5, 2.0], [2.2, 1.2], [3.0, 4.0], [4.0, 3.5]])
y = np.array(['猫', '猫', '猫', '狗', '狗'])
p = np.array([2.5, 2.6])
d = np.sqrt(((X - p) ** 2).sum(axis=1))     # 到五个点的距离，一行算完
order = np.argsort(d)                        # 按距离排队


income = rng.uniform(0, 100, n) * 1e4        # 无信息，但量级是坐标的十万倍
Xbig = np.column_stack([Xy, income])
Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd   # 标准化：把三列拉回同一条起跑线


# 2.18-A KNN：距离怎么投票、一列无信息的大数怎么毁掉模型、k 怎么选
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

X = np.array([[1.0, 1.0], [1.5, 2.0], [2.2, 1.2], [3.0, 4.0], [4.0, 3.5]])
y = np.array(['猫', '猫', '猫', '狗', '狗'])
names = ['A(1,1)猫', 'B(1.5,2)猫', 'C(2.2,1.2)猫', 'D(3,4)狗', 'E(4,3.5)狗']
p = np.array([2.5, 2.6])

print('① 手算一轮：新点 P(2.5, 2.6) 判给谁')
d = np.sqrt(((X - p) ** 2).sum(axis=1))
order = np.argsort(d)
for i in order:
    print(f'   {names[i]:<14} 距离 {d[i]:.3f}')
for k in (1, 3, 5):
    idx = order[:k]
    cats, cnt = np.unique(y[idx], return_counts=True)
    majority = str(cats[int(cnt.argmax())])
    w = {c: 0.0 for c in ('猫', '狗')}
    for j in idx:
        w[str(y[j])] += 1.0 / d[j]
    print(f'   k={k}：多数投票 → {majority}｜按 1/距离 加权 → {max(w, key=w.get)}'
          f'（猫 {w["猫"]:.3f} vs 狗 {w["狗"]:.3f}）')
print('   → 第 3 近的 D 是狗（1.487），但两个猫更近，票还是猫的。')
print('     k 太小会被单个近邻绑架，太大又把远处异类拉进来投票——k 是必须调的超参。')

print('\n② 一列“完全无信息但数值很大”的特征，能让 KNN 直接失效')
rng = np.random.default_rng(0)
n = 200
c0 = rng.normal([0.0, 0.0], 1.0, (n // 2, 2))
c1 = rng.normal([2.6, 2.6], 1.0, (n // 2, 2))
Xy = np.vstack([c0, c1])
yy = np.array([0] * (n // 2) + [1] * (n // 2))
income = rng.uniform(0, 100, n) * 1e4          # 与类别完全无关，但量级是坐标的十万倍
Xbig = np.column_stack([Xy, income])
Xtr, Xte, ytr, yte = train_test_split(Xbig, yy, test_size=0.4, random_state=1, stratify=yy)


def knn_acc(Atr, atr, Ate, Ate_yte, k=15):
    dd = np.sqrt(((Ate[:, None, :] - Atr[None, :, :]) ** 2).sum(-1))
    near = np.argsort(dd, axis=1)[:, :k]
    pred = np.array([int(np.bincount(atr[q], minlength=2).argmax()) for q in near])
    return (pred == Ate_yte).mean()


acc_raw = knn_acc(Xtr, ytr, Xte, yte)
mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
acc_z = knn_acc(Ztr, ytr, Zte, yte)
print(f'   不标准化（k=15）：测试准确率 {acc_raw:.3f}')
print(f'   标准化后（k=15）：测试准确率 {acc_z:.3f}')
sq = ((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1)
part = np.array([((Xte[:, None, j] - Xtr[None, :, j]) ** 2).sum() for j in range(3)])
print('   三列各自贡献了多少“距离平方”：'
      + '，'.join(f'坐标{i+1} {part[i] / part.sum():.1%}' for i in range(2))
      + f'，无信息的大数列 {part[2] / part.sum():.1%}')
sqz = np.array([((Zte[:, None, j] - Ztr[None, :, j]) ** 2).sum() for j in range(3)])
print('   标准化后：' + '，'.join(f'第{i+1}列 {sqz[i] / sqz.sum():.1%}' for i in range(3)))
print('   → 一列跟答案毫无关系的数据，因为数值大，就占走了 99% 以上的距离话语权，')
print('     等于把前两列真正有用的信息抹平了。标准化不改变谁有用谁没用，只是把权重还给它们。')

print('\n③ k 怎么选：两个月牙（边界是弯的），扫 k 看测试准确率')
Xm, ym = make_moons(n_samples=800, noise=0.15, random_state=3)
Xtr2, Xte2, ytr2, yte2 = train_test_split(Xm, ym, test_size=0.35, random_state=0, stratify=ym)
near = np.argsort(np.sqrt(((Xte2[:, None, :] - Xtr2[None, :, :]) ** 2).sum(-1)), axis=1)
res = []
for k in (1, 3, 5, 7, 11, 15, 25, 51, 101, 201):
    pred = np.array([int(np.bincount(ytr2[q[:k]], minlength=2).argmax()) for q in near])
    res.append((k, float((pred == yte2).mean())))
print('   ' + '  '.join(f'k={k}:{a:.3f}' for k, a in res))
best = max(res, key=lambda t: t[1])
print(f'   最优 k = {best[0]}（{best[1]:.3f}）；k=1 只有 {res[0][1]:.3f}，k=201 掉到 {res[-1][1]:.3f}')
print('   → k=1 时每个训练点自己就是自己的近邻，等于把训练集原样背下来，测试必然更差；')
print('     k 大到 201（占训练点的一半）时，弯曲的边界被平均成一刀切，欠拟合。')
print('     两头都差、中间有峰值——所以 k 要靠交叉验证找（2.10），不能凭手感。')


pred = np.where((x > t) == pos_right, 1, -1)
err = float(w[pred != y].sum())                  # 加权错误率：错的地方的权重加起来
alpha = 0.5 * np.log((1 - err) / max(err, 1e-12))   # 错得少 → α 大 → 说话大声


score += alpha * pred
w = w * np.exp(-alpha * y * pred)    # y·pred：判对=+1（降权），判错=-1（升权）
w /= w.sum()                         # 重新归一，权重继续加起来等于 1
