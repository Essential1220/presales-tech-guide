"""审计确定性整数奖励；不调用模型，不访问网络，也不执行训练。"""

import re


def proxy_reward(completions: list[str], ground_truth: list[str]) -> list[float]:
    """复现教学脚本的弱奖励：只比较回答中最后一个整数。"""
    if len(completions) != len(ground_truth):
        raise ValueError("回答与标准答案的数量必须一致")
    rewards: list[float] = []
    for completion, answer in zip(completions, ground_truth):
        numbers = re.findall(r"-?\d+", completion)
        try:
            correct = bool(numbers) and int(numbers[-1]) == int(answer)
        except ValueError:
            correct = False
        rewards.append(1.0 if correct else 0.0)
    return rewards


def _contract_integer(text: str) -> int | None:
    """按完整整数契约解析；拒绝全角数字、小数和多余正文。"""
    if len(text) > 64 or re.fullmatch(r"[+-]?[0-9]+", text) is None:
        return None
    return int(text)


def whole_integer_reward(completion: str, answer: str) -> float:
    """只有完整输出等于标准答案时才给 1 分。"""
    candidate = _contract_integer(completion.strip())
    expected = _contract_integer(answer.strip())
    if candidate is None or expected is None:
        return 0.0
    return float(candidate == expected)


def audit_scores(completions: list[str], answers: list[str]) -> dict[str, float | int]:
    """同批输出的代理均分、完整任务契约均分及误收数量；不是模型评测。"""
    if not completions or len(completions) != len(answers):
        raise ValueError("回答与答案必须非空且等长")
    proxy = proxy_reward(completions, answers)
    contract = [whole_integer_reward(text, answer) for text, answer in zip(completions, answers)]
    return {
        "proxy_mean": sum(proxy) / len(proxy),
        "contract_mean": sum(contract) / len(contract),
        "false_accepts": sum(p == 1.0 and c == 0.0 for p, c in zip(proxy, contract)),
    }


def main():
    examples = ["5", "6", "", "-3.5", "2+3=6，所以答案5", "5 5 5", " +5 ", "５"]
    answer = "5"
    scores = proxy_reward(examples, [answer] * len(examples))
    print("任务契约：2+3，只输出一个 ASCII 十进制整数；首尾空白可忽略，正文最多64字符。")
    print("样本 | 末尾整数奖励 | 完整整数契约分")
    for text, score in zip(examples, scores):
        print(f"{text!r} | {score:.0f} | {whole_integer_reward(text, answer):.0f}")
    print("末尾整数奖励把 -3.5 的最后一段 5 判为正确；完整整数契约拒绝它。")
    print("弱奖励的 Unicode 数字匹配还会接受全角数字；严格契约只接受 0 到 9。")
    print("这里只审计确定性解析；未训练模型，不能证明模型学会了作弊，也不评价推理过程。")
    print("完整整数解析不支持小数、分数、单位或自然语言等价表达，不是通用数学验证器。")
    before = audit_scores(["5", "6", "", " +5 "], ["5"] * 4)
    after = audit_scores(["-3.5", "2+3=6，所以答案5", "5 5 5", "５"], ["5"] * 4)
    print(f"构造分布甲：代理均分={before['proxy_mean']:.2f}，任务契约均分={before['contract_mean']:.2f}")
    print(f"构造分布乙：代理均分={after['proxy_mean']:.2f}，任务契约均分={after['contract_mean']:.2f}，误收={after['false_accepts']}")
    print("这两个固定输出集合不是训练前后模型；独立任务指标不得由代理奖励自行宣布通过。")


if __name__ == "__main__":
    main()
