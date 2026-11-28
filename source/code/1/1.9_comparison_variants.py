"""1.9 对照变体：差值减半、比较次数减少、同一交易池的头部命中减半。"""
from importlib import util
from pathlib import Path


# 节号文件名含点号，不能用常规模块名导入；按本文件位置载入，不依赖 cwd。
_spec = util.spec_from_file_location(
    "statistics_1_9", Path(__file__).with_name("1.9_statistics.py")
)
_statistics = util.module_from_spec(_spec)
_spec.loader.exec_module(_statistics)
ztest = _statistics.ztest
head_metrics = _statistics.head_metrics
independent_exceedance_probability = _statistics.independent_exceedance_probability


def main():
    print("① 独立两组：差值从 2 个点缩到 1 个点（同目标分布、组内独立）")
    for p1, p2, n in ((0.82, 0.80, 1000), (0.81, 0.80, 1000),
                      (0.81, 0.80, 10000), (0.82, 0.80, 10000)):
        z, p_value = ztest(p1, p2, n, n)
        decision = "拒绝 H0" if p_value < 0.05 else "未拒绝 H0（不代表等效）"
        print(f"  A={p1:.0%} B={p2:.0%}，各 {n:,} 条：z={z:.3f}，"
              f"双侧 p={p_value:.6g}；α=0.05：{decision}")
    print("  p 是零差及抽样假设下的极端结果概率，不是‘差异纯属运气’的概率。")

    print("\n② 同水平模型、标准正态且独立的误差：至少一个单侧高出真实水平 2σ")
    for k in (20, 2):
        probability = independent_exceedance_probability(k)
        print(f"  比 {k} 个：概率 {probability:.4f}")
    print("  这不是对最好模型‘纯属运气’的后验概率；同批题误差相关时不能照搬。")

    print("\n③ 同一批 10,000 笔交易、360 笔欺诈：复核最高分 1,000 笔（构造例）")
    for tag, caught in (("A 原样", 140), ("B", 50), ("A 头部命中减半", 70)):
        metrics = head_metrics(10000, 360, 1000, caught)
        print(f"  {tag}：抓到 {caught} 笔，基准 {metrics['base_rate']:.1%}，"
              f"精确率 {metrics['precision']:.1%}，召回率 {metrics['recall']:.1%}，"
              f"Lift {metrics['lift']:.4f}")
    print("  A 少抓的 70 笔仍在同一交易池、只是排到头部之外；总欺诈数不变。")
    print("  所以 Lift 从 3.8889 降至 1.9444，而不是因基准跟着变成 2.4。")
    print("  只有头部计数，不能反推出整条曲线的 KS。")


if __name__ == "__main__":
    main()
