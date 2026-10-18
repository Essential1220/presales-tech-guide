from collections import Counter

# 语料：6 个词（中文按字切开作为起点）
words = [list(w) for w in ["我喜欢", "我喜欢", "我喜欢学习", "苹果", "香蕉", "学习"]]

def train_bpe(words, n_merges):
    words = [w[:] for w in words]
    for step in range(n_merges):
        pairs = Counter()
        for w in words:
            for a, b in zip(w, w[1:]):
                pairs[(a, b)] += 1
        if not pairs:
            break
        (a, b), cnt = pairs.most_common(1)[0]
        merged = a + b
        new_words = []
        for w in words:
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                    out.append(merged); i += 2
                else:
                    out.append(w[i]); i += 1
            new_words.append(out)
        words = new_words
        print(f"第 {step+1} 次合并: ({a}, {b}) 频次={cnt} → 新 token「{merged}」")
    return words

print("初始（按字切）:", ['|'.join(w) for w in words], f"共 {sum(len(w) for w in words)} 个 token")
result = train_bpe(words, 3)
print("三次合并后:", ['|'.join(w) for w in result], f"共 {sum(len(w) for w in result)} 个 token")
