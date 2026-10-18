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


# 2.18-B AdaBoost：逐轮手算与联合准确率轨迹；Bagging/Boosting 各自在治什么
import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split

x = np.arange(10) * 0.2                        # 0.0, 0.2, ... 1.8
y = np.array([-1, -1, -1, 1, 1, 1, 1, -1, -1, -1])   # 中间一段是 +1，单个阈值桩必然错

print('① 手算：一维数据“中间是 +1”，看每一轮在改什么')


def best_stump(x, y, w):
    # 桩有两种朝向：x>t 判 +1，或 x<t 判 +1；取加权错误率最小的
    best = (None, None, np.inf)
    for t in np.unique(x):
        for pos_right in (True, False):
            pred = np.where((x > t) == pos_right, 1, -1)
            err = float(w[pred != y].sum())
            if err < best[2]:
                best = (t, pred, err)
    return best


w = np.ones(len(x)) / len(x)
acc_traj, score = [], np.zeros(len(x))
for rnd in range(1, 7):
    t, pred, err = best_stump(x, y, w)
    alpha = 0.5 * np.log((1 - err) / max(err, 1e-12))
    score += alpha * pred
    acc = float((np.where(score >= 0, 1, -1) == y).mean())
    acc_traj.append(acc)
    mark = ' '.join(f'{xi:.1f}{"✓" if p == yi else "✗"}' for xi, yi, p in zip(x, y, pred))
    print(f'   第 {rnd} 轮：桩「x {"<" if pred[0] == 1 else ">"} {t:.1f} 判 +1」'
          f'｜加权错误率 {err:.4f}｜α={alpha:.4f}｜联合训练准确率 {acc:.3f}')
    if rnd <= 2:
        print(f'      逐点：{mark}')
        print('      本轮之前各点权重：' + ' '.join(f'{v:.3f}' for v in w))
    w = w * np.exp(-alpha * y * pred)
    w /= w.sum()
print(f'   联合准确率轨迹：{" → ".join(f"{a:.2f}" for a in acc_traj)}')
print('   → 每轮只干一件事：把上一轮判错的点权重抬上去，逼下一轮去照顾它们。')
print('     看第 1 轮之后：三个错点(1.4/1.6/1.8)权重从 0.100 抬到 0.167，其余压到 0.071，')
print('     所以第 2 轮的桩立刻反了方向（改成“x < 1.2 判 +1”）。')
print('     单个桩只能画一条直线，学不会“中间是 +1”；一个桩不够就再加，')
print('     到第 3 轮补上“x > 1.8”这个桩，三个反向叠加才把区间拼出来（0.70 → 1.00）。')

print('\n② Bagging 在治方差：同一份带噪声数据，看树的数量（1 棵 → 300 棵）')
Xm, ym = make_moons(n_samples=600, noise=0.35, random_state=1)
rng = np.random.default_rng(6)
ym_n = np.where(rng.random(len(ym)) < 0.10, 1 - ym, ym)          # 再掺 10% 标签噪声
Xtr, Xte, ytr, yte = train_test_split(Xm, ym_n, test_size=0.4, random_state=0)
print(f"   {'树的数量':<10}{'训练准确率':>12}{'测试准确率':>12}")
for m in (1, 5, 30, 300):
    rf = RandomForestClassifier(n_estimators=m, max_depth=None, random_state=0).fit(Xtr, ytr)
    print(f'   {m:>8} 棵{rf.score(Xtr, ytr):>13.3f}{rf.score(Xte, yte):>13.3f}')
print('   → 一棵树把噪声原样背下来（训练满分、测试最差）；树多起来测试回升并稳住——')
print('     自助采样 + 每层随机选特征，让每棵树的错法不一样，投票一平均就抵消了。这就是“Bagging 降方差”。')

print('\n③ Boosting 在削偏差：轮数有最优值，错标签会压低天花板')
Xtr, Xte, ytr_c, yte_c, ytr_n, _ = train_test_split(Xm, ym, ym_n, test_size=0.4, random_state=0)
for tag, ytr_x in (('标签干净', ytr_c), ('掺了 10% 错标签', ytr_n)):
    line = []
    for m in (5, 20, 60, 200, 500):
        ab = AdaBoostClassifier(n_estimators=m, random_state=0).fit(Xtr, ytr_x)
        line.append(f'{m}轮 {ab.score(Xtr, ytr_x):.3f}/{ab.score(Xte, yte_c):.3f}')
    print(f'   {tag}（训练/测试）：' + '｜'.join(line))
print('   → 两条能被上面数字直接支持的结论：')
print('     一、轮数不是越多越好。标签干净时测试先到峰值（60 轮 0.875），再加到 500 轮反落到 0.858——')
print('        后面的轮在削训练误差，但已经不换成测试上的收益了。所以轮数得用验证集定（2.10 + 2.6 早停）。')
print('     二、错标签压的是天花板。掺 10% 错标签后训练准确率卡在 0.82 上不去（那些点怎么学都不对），')
print('        测试也整体比干净那组差（500 轮 0.846 对 0.858）。')
print('     注意 ② 和 ③ 的准确率不能横着比：② 的测试标签掺了噪声，③ 用干净标签。')
print('     换模型必须在同一份测试集上比，这就是 2.8 那条“同一把尺”原则。')
