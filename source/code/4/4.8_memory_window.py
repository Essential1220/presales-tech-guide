"""Six-turn fixed-window bookkeeping and two memory policies.

Token counts are assigned teaching values, not tokenizer measurements.
"""
from dataclasses import dataclass


WINDOW = 1000
FIXED_OVERHEAD = 100
TURNS = (
    (1, 180, "用户：合同 A-17 的验收截止日是 2026-09-30；以后都用这个日期。助手：已记录。"),
    (2, 160, "用户：先列三项验收材料。助手：给出材料清单。"),
    (3, 220, "用户：第二项需要盖章吗？助手：需要盖章。"),
    (4, 140, "用户：把第三项改成扫描件。助手：确认修改。"),
    (5, 200, "用户：再给一个提交邮箱。助手：提供邮箱。"),
    (6, 260, "用户：验收截止日是哪天？第二项要盖章吗？"),
)


@dataclass(frozen=True)
class Snapshot:
    turn: int
    added: int
    before_eviction: int
    retained_tokens: int
    visible: tuple
    key_visible: bool


def trim_whole_turns(history, budget):
    retained = list(history)
    while retained and sum(item[1] for item in retained) > budget:
        retained.pop(0)
    return retained


def run_window():
    budget = WINDOW - FIXED_OVERHEAD
    history = []
    snapshots = []
    for turn, added, _ in TURNS:
        history.append((turn, added))
        before = sum(item[1] for item in history)
        history = trim_whole_turns(history, budget)
        visible = tuple(item[0] for item in history)
        snapshots.append(Snapshot(
            turn=turn,
            added=added,
            before_eviction=before,
            retained_tokens=sum(item[1] for item in history),
            visible=visible,
            key_visible=1 in visible,
        ))
    return snapshots


SUMMARY_TEXT = (
    "合同 A-17 验收截止日为 2026-09-30；第二项需要盖章；"
    "第三项已改为扫描件；提交邮箱见第 5 轮原文。"
)


def summary_policy():
    """Keep recent turns and a hand-written summary; token count is assigned."""
    snapshots = run_window()
    final = snapshots[-1]
    recent_tokens = final.retained_tokens
    summary_tokens = 70
    return {
        "recent_tokens": recent_tokens,
        "summary_tokens": summary_tokens,
        "total_tokens": recent_tokens + summary_tokens,
        "raw_final_tokens": final.before_eviction,
        "saved_tokens": final.before_eviction - recent_tokens - summary_tokens,
        "summary_text": SUMMARY_TEXT,
        "key_visible": "2026-09-30" in SUMMARY_TEXT,
    }


def main():
    print("固定窗口 1000 token；系统提示与输出预留共 100 token；对话预算 900 token。")
    print("每轮 token 数是教学设定，不是真实分词器测量。")
    for row in run_window():
        visible = f"{row.visible[0]}-{row.visible[-1]}" if row.visible else "无"
        print(f"第 {row.turn} 轮: 新增 {row.added}；裁剪前 {row.before_eviction}；"
              f"保留 {row.retained_tokens}；可见轮次 {visible}；"
              f"关键日期在输入中={row.key_visible}")
    summary = summary_policy()
    print("摘要策略（第 6 轮）:", summary)
    print("摘要正文:", SUMMARY_TEXT)
    print("70 token 是教学设定，不是对这段中文进行真实分词的结果。")
    print("原始六轮总 token:", sum(turn[1] for turn in TURNS))
    print("整轮窗口策略保留:", run_window()[-1].retained_tokens)
    print("摘要策略保留:", summary["total_tokens"],
          "节省:", summary["saved_tokens"])


if __name__ == "__main__":
    main()
