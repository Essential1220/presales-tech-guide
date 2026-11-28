#!/usr/bin/env python3
"""PPO-Clip 数值计算器与 GRPO 组内优势算例；不训练模型。"""

from __future__ import annotations

import math


def clip_objective(ratio: float, advantage: float, epsilon: float = 0.2) -> float:
    if ratio <= 0.0:
        raise ValueError("概率比率必须为正")
    if not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon 必须在 (0, 1) 内")
    clipped_ratio = min(max(ratio, 1.0 - epsilon), 1.0 + epsilon)
    return min(ratio * advantage, clipped_ratio * advantage)


def sigmoid(value: float) -> float:
    """数值稳定的 logistic 函数。"""
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def reward_model_example() -> tuple[float, float]:
    """返回优选概率与 Bradley–Terry 负对数损失。"""
    winner_score = 2.0
    loser_score = 0.5
    probability = sigmoid(winner_score - loser_score)
    loss = -math.log(probability)
    print("\n奖励模型：优选 2.0，拒绝 0.5，分数差 1.5")
    print(f"优选概率={probability:.6f}，损失={loss:.6f}")
    return probability, loss


def kl_divergence(current: list[float], reference: list[float]) -> float:
    """计算 D_KL(current || reference)，要求两个分布有效且等长。"""
    if len(current) != len(reference) or not current:
        raise ValueError("两个概率分布必须非空且等长")
    if any(value < 0.0 for value in current + reference):
        raise ValueError("概率不能为负")
    if not math.isclose(sum(current), 1.0, abs_tol=1e-12):
        raise ValueError("当前概率之和必须为 1")
    if not math.isclose(sum(reference), 1.0, abs_tol=1e-12):
        raise ValueError("参考概率之和必须为 1")
    total = 0.0
    for current_probability, reference_probability in zip(current, reference):
        if current_probability == 0.0:
            continue
        if reference_probability == 0.0:
            raise ValueError("当前分布有正概率而参考分布为零时，KL 为无穷")
        total += current_probability * math.log(current_probability / reference_probability)
    return total


def kl_estimators(current_probability: float, reference_probability: float) -> tuple[float, float]:
    """单次 log(p/q) 与非负估计 q/p-log(q/p)-1；均非完整 KL。

    对相同支撑集、按当前 p 采样时，两者期望均为 D_KL(p||q)。
    来源：https://arxiv.org/html/2402.03300v3#S4.E4
    """
    if any(not math.isfinite(p) or not 0.0 < p <= 1.0 for p in (current_probability, reference_probability)):
        raise ValueError("两个采样动作概率必须为有限数且在 (0, 1] 内")
    log_ratio = math.log(current_probability) - math.log(reference_probability)
    return log_ratio, math.expm1(-log_ratio) + log_ratio


def rlhf_kl_example() -> tuple[float, float, float]:
    """返回 KL、beta 惩罚与带 KL 的目标值。"""
    current = [0.6, 0.3, 0.1]
    reference = [0.5, 0.3, 0.2]
    divergence = kl_divergence(current, reference)
    beta = 0.1
    expected_reward = 0.8
    penalty = beta * divergence
    objective = expected_reward - penalty
    print("\nRLHF 的 KL：参考 [0.5, 0.3, 0.2]，当前 [0.6, 0.3, 0.1]")
    print(f"KL={divergence:.6f}，beta={beta:.1f}，惩罚={penalty:.6f}")
    print(f"期望奖励={expected_reward:.1f}，带 KL 惩罚的目标={objective:.6f}")
    return divergence, penalty, objective


def ppo_example() -> None:
    print("PPO-Clip：epsilon=0.2，裁剪区间 [0.8, 1.2]；目标越大越好")
    print("旧概率 | 新概率 | 比率 | 优势 | 普通项 | 截断项 | PPO目标")
    cases = [(0.20, 0.50, 2.0), (0.20, 0.90, 2.0)]
    for old_probability, new_probability, advantage in cases:
        ratio = new_probability / old_probability
        ordinary = ratio * advantage
        clipped = min(max(ratio, 0.8), 1.2) * advantage
        objective = clip_objective(ratio, advantage, 0.2)
        print(
            f"{old_probability:.2f} | {new_probability:.2f} | {ratio:.1f} | {advantage:+.0f} | "
            f"{ordinary:+.1f} | {clipped:+.1f} | {objective:+.1f}"
        )
    print("新概率从 0.50 增至 0.90，普通项从 5.0 增至 9.0，但 PPO 目标保持 2.4。")
    print("Clip 让这个样本在上界外不再提供额外激励，不保证比率或参数更新被硬锁住。")

    print("\n四种分支：优势正负与比率上下界")
    print("优势 | 比率 | 普通项 | 截断项 | PPO目标")
    for advantage, ratio in ((2.0, 1.3), (2.0, 0.7), (-2.0, 0.7), (-2.0, 1.3)):
        ordinary = ratio * advantage
        clipped = min(max(ratio, 0.8), 1.2) * advantage
        objective = clip_objective(ratio, advantage, 0.2)
        print(f"{advantage:+.0f} | {ratio:.1f} | {ordinary:+.1f} | {clipped:+.1f} | {objective:+.1f}")


def group_advantages(
    rewards: list[float], epsilon: float = 1e-8, *, ddof: int = 0
) -> tuple[float, float, list[float]]:
    """显式指定总体(ddof=0)或样本(ddof=1)标准差；不冒充 TRL 运行结果。"""
    if not rewards or any(not math.isfinite(value) for value in rewards):
        raise ValueError("奖励必须非空且均为有限数")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon 必须为有限正数")
    if ddof not in (0, 1) or len(rewards) <= ddof:
        raise ValueError("ddof 只能为 0 或 1，且组大小必须大于 ddof")
    group_mean = sum(rewards) / len(rewards)
    group_std = math.sqrt(sum((value - group_mean) ** 2 for value in rewards) / (len(rewards) - ddof))
    advantages = [(value - group_mean) / (group_std + epsilon) for value in rewards]
    return group_mean, group_std, advantages


def grpo_example() -> None:
    print("\nGRPO：同题四份回答奖励 [0, 0, 1, 1]，使用总体标准差")
    center, spread, advantages = group_advantages([0.0, 0.0, 1.0, 1.0])
    print(f"组均值={center:.4f}，组标准差={spread:.4f}")
    print("优势=" + ", ".join(f"{value:+.4f}" for value in advantages))
    _, flat_std, flat_advantages = group_advantages([1.0, 1.0, 1.0, 1.0])
    print(f"全对组标准差={flat_std:.4f}，优势=" + ", ".join(f"{value:+.4f}" for value in flat_advantages))
    print("全对或全错时没有组内奖励相对差异；KL 项或其他组仍可能产生更新。")
    _, sample_std, sample_advantages = group_advantages([0, 0, 1, 1], ddof=1)
    print(f"若改用样本标准差(ddof=1)：std={sample_std:.6f}，正优势={sample_advantages[-1]:.6f}")
    print("总体标准差与样本标准差不是同一约定，epsilon 也会改变精确值。")
    p, q = [0.6, 0.3, 0.1], [0.5, 0.3, 0.2]
    signed, nonnegative = zip(*(kl_estimators(a, b) for a, b in zip(p, q)))
    print("\n单动作 KL 估计：log(p/q) 与 q/p-log(q/p)-1")
    for a, b in zip(signed, nonnegative):
        print(f"{a:+.6f} | {b:.6f}")
    print(f"按当前 p 加权：{sum(a * b for a, b in zip(p, signed)):.6f}")
    print(f"保持 log(p/q) 而按参考 q 加权：{sum(a * b for a, b in zip(q, signed)):.6f}，是负的反向 KL。")


def main() -> None:
    reward_model_example()
    rlhf_kl_example()
    ppo_example()
    grpo_example()


if __name__ == "__main__":
    main()
