# 1.10-A 差 2 个点算不算真的好：置信区间、两比例检验、以及“测 20 次总有最好”的陷阱
import math

# ── ① 一次评估的抽样误差有多大 ──
print('① 1000 条测试集上，82% 的准确率意味着什么')
n, hits = 1000, 820
p = hits / n
se = math.sqrt(p * (1 - p) / n)
lo, hi = p - 1.96 * se, p + 1.96 * se
print(f"  样本准确率 {p:.3f}｜标准误 {se:.4f}｜95% 置信区间 [{lo:.3f}, {hi:.3f}]")
print(f"  区间宽 {(hi - lo) * 100:.1f} 个百分点 → 对手的 80% 完全落在区间内，不能说谁更好")

print('\n  要把区间压到 ±1 个百分点以内，需要多少条测试样本？')
for target in (0.02, 0.01, 0.005):
    need = 1.96 ** 2 * p * (1 - p) / target ** 2
    print(f"    ±{target * 100:.1f} 个点 → 至少 {need:,.0f} 条")
print('  → 反比平方关系：区间宽度减半，要 4 倍样本；减到四分之一，要 16 倍。')

# ── ② 两个模型的对比：手算两比例 z 检验 ──
print('\n② A：1000 条对 820｜B：1000 条对 800，差 2 个点，显著吗')
n1, h1, n2, h2 = 1000, 820, 1000, 800
p1, p2 = h1 / n1, h2 / n2
pool = (h1 + h2) / (n1 + n2)
se_d = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
z = (p1 - p2) / se_d
two_sided = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
print(f"  差值 {p1 - p2:+.3f}｜合并比例 {pool:.3f}｜差值标准误 {se_d:.4f}")
print(f"  z = {z:.3f}，双尾 p 值 ≈ {two_sided:.3f}")
print(f"  → 按常用的 0.05 门槛：{'显著' if two_sided < 0.05 else '不显著，不能下结论'}")

print('\n  同样的 2 个点，样本量变大后会怎样：')
for N in (1000, 4000, 10000, 40000):
    pp = 0.82, 0.80
    pl = (0.82 * N + 0.80 * N) / (2 * N)
    sed = math.sqrt(pl * (1 - pl) * (2 / N))
    zz = 0.02 / sed
    ps = 2 * (1 - 0.5 * (1 + math.erf(zz / math.sqrt(2))))
    print(f"    每组 {N:>6,} 条：z={zz:>5.2f}，p={ps:.4f} → {'显著' if ps < 0.05 else '不显著'}")
print('  → 差值没变，只是测量更精细了。所以“显著”不等于“重要”，只等于“不太可能是抽样抖动”。')

# ── ③ 多次比较：测 20 个模型，总有一个“最好”是运气 ──
print('\n③ 20 个模型横向比，最小的 p 值会不会天生“显著”')
rng_seed = 12345
random_state = rng_seed


def erf_ppf_like(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


for K in (2, 5, 20, 100):
    # 每个模型 1000 条、真实准确率都是 0.80，纯抽样差异
    # 用正态近似估“至少一个超过 2σ”的概率
    single = 1 - erf_ppf_like(2.0)          # 单侧 2σ 之外的概率
    at_least_one = 1 - (1 - single) ** K
    print(f"  {K:>3} 个模型并列：至少一个高出 2σ 的概率 ≈ {at_least_one:.2f}")
print('  → 20 个同水平模型里，“最好那个”有约四成概率只是运气。')
print('    处置办法：Bonferroni（门槛除以比较次数），或只做预先指定的两两对比。')

# ── ④ 业务侧的排序指标：Lift 与 KS ──
print('\n④ 风控不看准确率，看“前 10% 抓住多少坏人”（Lift）与 KS')
# 10 万个客户，坏人率 2%；两个模型的分数分箱后各箱坏人率
bins = ['10(最高分)', '9', '8', '7', '6', '5', '4', '3', '2', '1']
bad_rate_a = [0.14, 0.08, 0.05, 0.03, 0.02, 0.015, 0.01, 0.007, 0.005, 0.003]
bad_rate_b = [0.050, 0.045, 0.040, 0.038, 0.036, 0.034, 0.032, 0.030, 0.028, 0.027]
for tag, br in (('模型 A', bad_rate_a), ('模型 B', bad_rate_b)):
    base = sum(br) / len(br)                       # 各箱等分，平均即整体坏人率
    cum_bad, ks = 0.0, 0.0
    for i, r in enumerate(br):
        cum_bad += r / (base * len(br))            # 该箱抓到的坏人 / 全部坏人
        ks = max(ks, abs(cum_bad - (i + 1) / len(br)))
    print(f"  {tag}：前 10% 人群坏人率 {br[0]:.1%}｜整体基准 {base:.1%}｜"
          f"Lift {br[0] / base:.1f} 倍｜前 10% 抓到全部坏人的 {br[0] / (base * len(br)):.1%}"
          f"｜KS {ks:.2f}")
print('  → 两个模型的“准确率”可能几乎一样（都是把多数好人判对），但 A 把坏人排到了前面。')
print('    同样只看分数最高的 10%（审 1000 份）：A 抓到约 '
      f'{bad_rate_a[0] * 1000:.0f} 个坏人，B 约 {bad_rate_b[0] * 1000:.0f} 个——'
      '同样的工作量，业务结果差近三倍。')
print('    这就是风控为什么报 Lift 和 KS，而不是准确率（呼应 1.7 与 2.9）。')
