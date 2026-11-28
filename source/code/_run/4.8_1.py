# 对话模拟：每轮往上下文里塞 1800 tokens，窗口 128K，看第 1 轮什么时候被挤出
window, per_turn, turns = 128000, 1800, 120
history = []
evicted_at = None
for t in range(1, turns + 1):
    history.append([t, per_turn])
    total = sum(x[1] for x in history)
    while total > window:
        evicted, tok = history.pop(0)
        total -= tok
        if evicted == 1 and evicted_at is None:
            evicted_at = t
    if t in (1, 60, 71, 72, 120):
        print(f"第 {t:>3} 轮: 窗口内 {total/1000:.1f}K tokens | 最早可见: 第 {history[0][0]} 轮")
print(f"第 1 轮的内容在第 {evicted_at} 轮被挤出窗口；本次窗口已不含第1轮，外部记录可重新读取")

# 大海捞针：关键句占窗口的比例
for win, needle in [(32000, 80), (128000, 80)]:
    print(f"{win//1000}K 窗口里一条 {needle} tokens 的关键句，占比 {needle/win*100:.3f}%")
