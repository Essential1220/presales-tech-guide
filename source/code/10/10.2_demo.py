#!/usr/bin/env python3
"""两状态两动作 Q-learning，以及带基线的策略梯度方差算例。"""

from __future__ import annotations

import math


def q_learning_update(
    old_value: float,
    reward: float,
    gamma: float,
    next_values: list[float],
    done: bool,
    alpha: float,
    truncated: bool = False,
) -> tuple[float, float]:
    """done 专指 terminated，不是 terminated or truncated；终止优先。

    两个标志可以同时为真，例如恰在外部时间上限完成任务。
    truncated 不清零自举，next_values 必须来自重置前的实际下一状态。
    依据：https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/
    """
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma 必须在 0 到 1 之间")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha 必须在 (0, 1] 内")
    if not done and not next_values:
        raise ValueError("非终止状态至少需要一个下一状态价值")
    future_value = 0.0 if done else max(next_values)
    target = reward + gamma * future_value
    new_value = old_value + alpha * (target - old_value)
    return target, new_value


def reinforce_gradient(scores: list[float], returns: list[float], gamma: float) -> float:
    """起点折扣目标 J=E[G0] 的单轨迹标量梯度：sum gamma^t score_t G_t。

    scores 是调用方提供的对数概率导数；不对抽样动作或回报求导。
    """
    if len(scores) != len(returns):
        raise ValueError("score 与回报必须等长")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma 必须在 0 到 1 之间")
    return sum(gamma**t * score * value for t, (score, value) in enumerate(zip(scores, returns)))


def gae_advantages(
    rewards: list[float],
    values: list[float],
    next_values: list[float],
    terminated: list[bool],
    truncated: list[bool],
    gamma: float = 0.9,
    lam: float = 0.8,
) -> list[float]:
    """一步自举只屏蔽真终止，GAE 链在终止/截断重置边界均切断。

    next_values 是每次转移后、reset 前的 V，不能用自动重置的新初态替代。
    最后一步之后没有已采残差，尾部 advantage 设零，但 delta 仍可自举。
    """
    if any(len(items) != len(rewards) for items in (values, next_values, terminated, truncated)):
        raise ValueError("奖励、价值和两个边界标志序列必须等长")
    if not 0.0 <= gamma <= 1.0 or not 0.0 <= lam <= 1.0:
        raise ValueError("gamma 和 lambda 必须在 0 到 1 之间")
    advantages = [0.0] * len(rewards)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        bootstrap = 0.0 if terminated[t] else next_values[t]
        delta = rewards[t] + gamma * bootstrap - values[t]
        continuation = 0.0 if terminated[t] or truncated[t] else running
        running = delta + gamma * lam * continuation
        advantages[t] = running
    return advantages


def boundary_example() -> None:
    print("\n自举边界；r=1，下一状态 max Q=2，gamma=0.9，alpha=0.5，旧 Q=0")
    for terminal, cutoff in ((False, False), (False, True), (True, False), (True, True)):
        target, updated = q_learning_update(0, 1, 0.9, [2], terminal, 0.5, truncated=cutoff)
        print(f"terminated={terminal}, truncated={cutoff}: target={target:.4f}, Q={updated:.4f}")
    advantages = gae_advantages(
        [-0.1, -0.1, 1], [0.5, 0.7, 0.9], [0.7, 0.9, 0],
        [False, False, True], [False] * 3,
    )
    print("GAE(gamma=0.9, lambda=0.8)=" + ", ".join(f"{value:.5f}" for value in advantages))
    print(f"起点折扣梯度示例={reinforce_gradient([0.4, -0.6], [0.8, 1], 0.9):.5f}")


def sigmoid(value: float) -> float:
    """数值稳定的 logistic 函数。"""
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def population_variance(values: list[float]) -> float:
    center = mean(values)
    return sum((value - center) ** 2 for value in values) / len(values)


def q_learning_example() -> dict[str, list[float]]:
    """状态 S、T；动作 试探、到达。T 为吸收状态。"""
    print("Q-learning：两状态 S/T，两动作 试探/到达；alpha=0.5，gamma=0.9")
    print("S 试探：奖励 -0.1，留在 S；S 到达：奖励 1，进入并终止于 T")
    q = {"S": {"试探": 0.0, "到达": 0.0}, "T": {"试探": 0.0, "到达": 0.0}}
    samples = [
        ("S", "试探", -0.1, "S", False),
        ("S", "到达", 1.0, "T", True),
        ("S", "试探", -0.1, "S", False),
        ("S", "到达", 1.0, "T", True),
    ]
    print("步骤 | 状态-动作 | 奖励 | 终止 | Bellman目标 | 旧Q | 新Q")
    for index, (state, action, reward, next_state, done) in enumerate(samples, start=1):
        old_value = q[state][action]
        target, new_value = q_learning_update(
            old_value, reward, 0.9, list(q[next_state].values()), done, 0.5
        )
        q[state][action] = new_value
        print(
            f"{index} | {state}-{action} | {reward:+.1f} | {done} | "
            f"{target:.4f} | {old_value:.4f} | {new_value:.4f}"
        )
    print(
        "最终 Q："
        f"S-试探={q['S']['试探']:.4f}，S-到达={q['S']['到达']:.4f}，"
        f"T-试探={q['T']['试探']:.4f}，T-到达={q['T']['到达']:.4f}"
    )
    print("第三步目标使用更新后的 max Q(S)=0.5000，不是旧表的全零估计。")
    return {f"{state}-{action}": [value] for state, actions in q.items() for action, value in actions.items()}


def policy_gradient_example() -> dict[str, float]:
    """标量 softmax 策略，两个动作的回报分别为 0 和 3。"""
    probability_first = 0.6
    probabilities = [probability_first, 1.0 - probability_first]
    returns = [0.0, 3.0]
    baseline = sum(p * value for p, value in zip(probabilities, returns))
    scores = [1.0 - probability_first, -probability_first]
    raw_terms = [score * value for score, value in zip(scores, returns)]
    centered_terms = [score * (value - baseline) for score, value in zip(scores, returns)]
    raw_mean = sum(p * value for p, value in zip(probabilities, raw_terms))
    centered_mean = sum(p * value for p, value in zip(probabilities, centered_terms))
    raw_variance = sum(p * (value - raw_mean) ** 2 for p, value in zip(probabilities, raw_terms))
    centered_variance = sum(
        p * (value - centered_mean) ** 2 for p, value in zip(probabilities, centered_terms)
    )
    print("\n策略梯度：pi(甲)=0.6，pi(乙)=0.4，回报分别为 0 和 3")
    print(f"baseline=E[G]={baseline:.4f}")
    print("动作 | 概率 | 回报 | d log(pi)/d theta | log概率梯度×回报 | 乘(回报-baseline)")
    names = ["甲", "乙"]
    for name, p, value, score, raw, centered in zip(
        names, probabilities, returns, scores, raw_terms, centered_terms
    ):
        print(f"{name} | {p:.1f} | {value:.0f} | {score:+.1f} | {raw:+.4f} | {centered:+.4f}")
    print(f"未减基线：期望梯度={raw_mean:.4f}，方差={raw_variance:.4f}")
    print(f"减基线后：期望梯度={centered_mean:.4f}，方差={centered_variance:.4f}")
    print(f"方差降到原来的 {centered_variance / raw_variance:.4f}；期望梯度保持不变。")
    print("这里用固定状态基线 b(s)=1.2；它不是依赖当前动作的任意函数。")
    theta = math.log(probability_first / (1.0 - probability_first))
    step_size = 0.1
    theta_after_step = theta + step_size * raw_terms[1]
    probability_after_step = sigmoid(theta_after_step)
    print(
        f"采到乙的单样本小步：theta={theta:.6f}，学习率={step_size:.1f}，"
        f"theta'={theta_after_step:.6f}，pi(甲)={probability_after_step:.6f}，"
        f"pi(乙)={1.0 - probability_after_step:.6f}"
    )
    return {
        "baseline": baseline,
        "raw_mean": raw_mean,
        "centered_mean": centered_mean,
        "raw_variance": raw_variance,
        "centered_variance": centered_variance,
        "theta": theta,
        "theta_after_step": theta_after_step,
        "probability_after_step": probability_after_step,
    }


def main() -> None:
    q_learning_example()
    policy_gradient_example()
    boundary_example()


if __name__ == "__main__":
    main()
