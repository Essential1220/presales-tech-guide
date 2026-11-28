#!/usr/bin/env python3
"""网格轨迹的折扣回报与双臂老虎机更新；只使用 Python 标准库。"""

from __future__ import annotations


def discounted_returns(
    rewards: list[float], gamma: float, *, bootstrap_value: float = 0.0
) -> list[float]:
    """逆序计算回报或自举目标；真终止用尾值 0，外部截断可传 V(s_T)。"""
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma 必须在 0 到 1 之间")
    returns = [0.0] * len(rewards)
    running = bootstrap_value
    for index in range(len(rewards) - 1, -1, -1):
        running = rewards[index] + gamma * running
        returns[index] = running
    return returns


def bandit_update(old_value: float, reward: float, alpha: float) -> float:
    """固定学习率的增量更新。"""
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha 必须在 (0, 1] 内")
    return old_value + alpha * (reward - old_value)


def gridworld_example() -> tuple[list[float], list[float]]:
    """两列三行网格：起点 S，经 A、B，连续向上进入终点 G。"""
    trajectory = [
        ("S=(0,0)", "向右", -0.1, "A=(1,0)"),
        ("A=(1,0)", "向上", -0.1, "B=(1,1)"),
        ("B=(1,1)", "向上", 1.0, "G=(1,2)"),
    ]
    rewards = [step[2] for step in trajectory]
    returns = discounted_returns(rewards, 0.9)
    print("网格轨迹；普通移动奖励 -0.1，进入终点奖励 1，gamma=0.9")
    print("(1,2) 终点 G")
    print("  ↑")
    print("(1,1) 中途 B")
    print("  ↑")
    print("(1,0) 中途 A ← (0,0) 起点 S")
    print("步骤 | 状态 | 动作 | 奖励 | 下一状态 | 从该步起的回报")
    for index, (state, action, reward, next_state) in enumerate(trajectory):
        print(f"{index} | {state} | {action} | {reward:+.1f} | {next_state} | {returns[index]:.4f}")
    print("G0 = -0.1 + 0.9*(-0.1) + 0.9^2*1 = 0.6200")
    prefix = discounted_returns([-0.1], 0.9, bootstrap_value=0.8)
    print(f"仅采到 S→A 且外部截断：-0.1+0.9*V(A)={prefix[0]:.4f}；V(A)=0.8")
    print("误当终止会得到 -0.1000；真终止时尾值才为 0。")
    return rewards, returns


def bandit_example() -> dict[str, float]:
    """固定动作序列，只展示更新算术，不估计真实中奖率。"""
    print("\n双臂老虎机；初始 Q=0，alpha=0.5")
    print("甲每次奖励 1，乙每次奖励 0；先各试一次，之后按当前估计利用")
    actions = ["甲", "乙", "甲", "甲", "乙", "甲"]
    reward_by_action = {"甲": 1.0, "乙": 0.0}
    values = {"甲": 0.0, "乙": 0.0}
    print("回合 | 动作 | 奖励 | 更新前 Q | 更新后 Q")
    for turn, action in enumerate(actions, start=1):
        reward = reward_by_action[action]
        old_value = values[action]
        values[action] = bandit_update(old_value, reward, 0.5)
        print(f"{turn} | {action} | {reward:.0f} | {old_value:.4f} | {values[action]:.4f}")
    print(f"最终估计：Q(甲)={values['甲']:.4f}，Q(乙)={values['乙']:.4f}")
    print("探索得到新信息，利用沿用当前最好估计；这个固定序列不是随机实验。")
    return values


def main() -> None:
    gridworld_example()
    bandit_example()


if __name__ == "__main__":
    main()
