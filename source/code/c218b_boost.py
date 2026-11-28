# 2.18-B AdaBoost：逐轮手算与联合准确率轨迹；Bagging/Boosting 各自在治什么
import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split

x = np.arange(10) * 0.2                        # 0.0, 0.2, ... 1.8
y = np.array([-1, -1, -1, 1, 1, 1, 1, -1, -1, -1])   # 中间一段是 +1，单个阈值桩必然错

print('① 手算：一维数据“中间是 +1”，看每一轮在改什么')


def best_stump(x, y, w):
    """桩有两种朝向：x>t 判 +1，或 x<t 判 +1；取加权错误率最小的"""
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
print('   → 本例一棵深树训练准确率 0.869、测试 0.713；增加到 300 棵后训练 1.000、测试 0.771。')
print('     这说明该噪声设置下集成提高了测试表现，但不能把单树描述成训练满分，也不能保证所有数据都升方差。')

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
print('     二、错标签改变拟合目标。掺 10% 错标签后训练准确率最低约 0.794、500 轮为 0.819，')
print('         不能简单说“怎么学都不对”；500 轮测试 0.846 与干净组 0.858 的差异也只是本例。')
print('     注意 ② 和 ③ 的准确率不能横着比：② 的测试标签掺了噪声，③ 用干净标签。')
print('     换模型必须在同一份测试集上比，这就是 2.8 那条“同一把尺”原则。')
