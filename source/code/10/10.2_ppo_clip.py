"""PPO-Clip 单样本目标；不训练策略，也不依赖外部包。"""


def clip_objective(ratio: float, advantage: float, epsilon: float = 0.2) -> float:
    """返回需要最大化的单样本裁剪目标。"""
    if ratio <= 0.0:
        raise ValueError("概率比率必须为正")
    if not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon 必须在 (0, 1) 内")
    clipped_ratio = min(max(ratio, 1 - epsilon), 1 + epsilon)
    return min(ratio * advantage, clipped_ratio * advantage)


def main():
    print("PPO-Clip 单样本算例；目标越大越好，不是完整 PPO 训练。epsilon=0.2")
    print("优势    比率    普通项     直接截断项    PPO目标     对比率的局部斜率")
    for advantage, ratio in ((2.0, 0.7), (2.0, 1.3), (-2.0, 0.7), (-2.0, 1.3)):
        ordinary = ratio * advantage
        clipped = min(max(ratio, 0.8), 1.2) * advantage
        objective = clip_objective(ratio, advantage)
        delta = 1e-5
        slope = (
            clip_objective(ratio + delta, advantage)
            - clip_objective(ratio - delta, advantage)
        ) / (2 * delta)
        print(
            f"{advantage:+.0f}      {ratio:.1f}     {ordinary:+.1f}        "
            f"{clipped:+.1f}         {objective:+.1f}          {slope:+.1f}"
        )
    print("正优势只在上界外变平，负优势只在下界外变平；不是把所有比率硬锁在区间内。")
    print("这里的斜率只对比率求差分，不是神经网络参数梯度，也未测 KL 或训练效果。")


if __name__ == "__main__":
    main()
