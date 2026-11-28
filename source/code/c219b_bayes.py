# 2.19-B 贝叶斯优化的最小可跑版：高斯过程当"地图"，UCB 决定下一步试哪
# 口径：目标是真的——两个超参代进 SGD 逻辑回归跑固定 3 折交叉验证取准确率。
# 两种搜索使用同一组折与随机种子，避免把评估噪声误当成搜索收益。
import time
import warnings
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

warnings.filterwarnings("ignore", category=ConvergenceWarning)

X, y = make_classification(n_samples=600, n_features=40, n_informative=6,
                           n_redundant=4, flip_y=0.04, class_sep=0.8,
                           weights=[0.65, 0.35], random_state=3)
LO_E, HI_E = np.log10(1e-6), np.log10(1e-1)     # 学习率 eta0：1e-6 ~ 1e-1（对数轴）
LO_A, HI_A = np.log10(1e-6), np.log10(1e-1)     # L2 强度 alpha：1e-6 ~ 1e-1（对数轴）
n_calls = 0                                     # 评估次数计数器，顺手当噪声种子


def val_acc(eta, alpha):
    """把候选超参代进模型，返回交叉验证准确率——这就是被优化的真实目标"""
    global n_calls
    n_calls += 1
    folds = list(StratifiedKFold(3, shuffle=True, random_state=0).split(X, y))
    accs = []
    for tr, te in folds:
        m = make_pipeline(StandardScaler(),
                          SGDClassifier(loss="log_loss", learning_rate="constant",
                                        eta0=eta, alpha=alpha, max_iter=1000,
                                        tol=1e-4, random_state=0))
        m.fit(X[tr], y[tr])
        accs.append(m.score(X[te], y[te]))
    return float(np.mean(accs))


t0 = time.perf_counter()
BUDGET, REPS = 20, 8
print(f"搜索空间：eta0 ∈ [1e-6, 1e-1] × alpha ∈ [1e-6, 1e-1]（两条都是对数轴）")
print(f"固定 3 折交叉验证；全网格按每轴 8 档算是 8×8 = 64 个点；本次预算 {BUDGET} 次评估\n")


def penalize_repeat(cand, ucb, tried, gap=0.35):
    """已试过的点附近直接扣掉：预算不花在原地打转上（工程实现里靠 jitter 或禁止重复评估）"""
    if not tried:
        return ucb
    L = np.log10(cand)                              # (n,2) 候选点的对数坐标
    T = np.log10(np.asarray(tried, dtype=float))    # 已试过的点
    d = np.abs(L[:, None, :] - T[None, :, :]).sum(-1).min(axis=1)   # 到最近已试点的坐标距离
    out = ucb.copy()
    out[d < gap] = -np.inf      # gap=0.35：对数轴每格约 0.17，所以这个半径挡掉自己加紧邻
    return out


def bayes_search(seed):
    """贝叶斯优化循环：已有点拟合代理模型 → 最大化采集函数选下一个点 → 真评估 → 并入"""
    r = np.random.default_rng(seed)
    pts = [(10 ** r.uniform(LO_E, HI_E), 10 ** r.uniform(LO_A, HI_A))
           for _ in range(2)]                                # 随机点 2 个打底
    ys = [val_acc(*p) for p in pts]
    while len(pts) < BUDGET:
        # 固定折后没有重复评估噪声；WhiteKernel 仅作微小数值稳定项。
        gp = GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(1e-6),
            normalize_y=True, alpha=1e-8, random_state=0)
        gp.fit(np.log10(pts), ys)
        cand = np.array([(10 ** e, 10 ** a) for e in np.linspace(LO_E, HI_E, 30)
                         for a in np.linspace(LO_A, HI_A, 30)])           # 面切成 900 个候选点
        mu, sd = gp.predict(np.log10(cand), return_std=True)
        ucb = penalize_repeat(cand, mu + 2.0 * sd, pts)   # 预测好+没去过一起加分，再扣掉试过的邻域
        i = int(np.argmax(ucb))
        pts.append(tuple(cand[i]))
        ys.append(val_acc(*pts[-1]))
    return ys


def random_search(seed):
    r = np.random.default_rng(seed)
    return [val_acc(10 ** r.uniform(LO_E, HI_E), 10 ** r.uniform(LO_A, HI_A))
            for _ in range(BUDGET)]


bb = [max(bayes_search(500 + i)) for i in range(REPS)]
rb = [max(random_search(900 + i)) for i in range(REPS)]
bb, rb = np.array(bb), np.array(rb)
print(f"── 同样预算 {BUDGET} 次评估，各跑 {REPS} 轮 ──")
print(f"  贝叶斯：最好值 均值 {bb.mean():.4f}｜中位 {np.median(bb):.4f}｜"
      f"最低 {bb.min():.4f}｜最高 {bb.max():.4f}")
print(f"  随机  ：最好值 均值 {rb.mean():.4f}｜中位 {np.median(rb):.4f}｜"
      f"最低 {rb.min():.4f}｜最高 {rb.max():.4f}")
print(f"  贝叶斯赢过随机的轮数：{(bb > rb).sum()}/{REPS}｜平均高出 {bb.mean() - rb.mean():+.4f}")

print("\n  贝叶斯其中一轮的过程（前 2 次随机打底，之后每步都问代理模型"
      "“哪儿既可能好又没试过”）：")
r = np.random.default_rng(500)
pts = [(10 ** r.uniform(LO_E, HI_E), 10 ** r.uniform(LO_A, HI_A)) for _ in range(2)]
ys = [val_acc(*p) for p in pts]
while len(pts) < 12:                     # 只演示前 12 步，看趋势够用
    gp = GaussianProcessRegressor(kernel=ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(1e-6),
                                 normalize_y=True, alpha=1e-8, random_state=0)
    gp.fit(np.log10(pts), ys)
    cand = np.array([(10 ** e, 10 ** a) for e in np.linspace(LO_E, HI_E, 30)
                     for a in np.linspace(LO_A, HI_A, 30)])
    mu, sd = gp.predict(np.log10(cand), return_std=True)
    i = int(np.argmax(penalize_repeat(cand, mu + 2.0 * sd, pts)))
    pts.append(tuple(cand[i]))
    ys.append(val_acc(*pts[-1]))
for k, ((e, a), v) in enumerate(zip(pts, ys), 1):
    tag = "随机打底" if k <= 2 else "代理模型选的"
    print(f"    第{k:2d} 次  eta0={e:<9.3g} alpha={a:<9.3g} 验证准确率={v:.4f}"
          f"  目前最好 {max(ys[:k]):.4f}  {tag}")
print(f"\n  合计真评估 {n_calls} 次｜耗时 {time.perf_counter() - t0:.1f}s")
