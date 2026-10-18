text = "今天天气很好适合出去走走"
chars = list(text)
n = len(chars)

# 做法一：自回归（GPT 的路子）——每个位置都用"前文"预测"下一个字"
ar = [("".join(chars[:i]), chars[i]) for i in range(1, n)]
# 做法二：掩码填空（BERT 的路子）——挖掉中间一个字，凭两边猜
mask = [("".join(chars[:i] + ["[M]"] + chars[i+1:]), chars[i])
        for i in range(1, n-1)]
# 做法三：对比（CLIP 的路子）——同一句的两个片段算正例，不同句的算负例
print(f"这句话 {n} 个字")
print(f"自回归出题 {len(ar)} 道，例：输入「{''.join(chars[:4])}」→ 答案「{chars[4]}」")
print(f"掩码出题 {len(mask)} 道，例：输入「{''.join(chars[:3] + ['[M]'] + chars[4:6])}」→ 答案「{chars[3]}」")

# 关键一笔账：一次前向不是只监督 1 个位置，而是一口气监督 n-1 个位置
win = "".join(chars[:6])                      # 拿前 6 个字当一个训练窗口
targets = chars[1:6]                          # 5 个位置同时有答案
print(f"\n一个 {len(win)} 字的窗口 = 1 次前向 = 同时监督 {len(targets)} 个位置：")
for i, t in enumerate(targets):
    print(f"  位置 {i+1}：看到「{win[:i+1]}」应猜出「{t}」")

# 语料规模换算：一句话的产出 → 全网的产出
per_sent = n - 1
print(f"\n每句话白送 {per_sent} 个监督信号")
for corpus in (1_000, 1_000_000, 1_000_000_000):
    print(f"  {corpus:>13,} 字语料 ≈ {corpus * per_sent // n:>15,} 个自监督样本（不用一条人工标注）")
