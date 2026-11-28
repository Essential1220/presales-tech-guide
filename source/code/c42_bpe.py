from collections import Counter

def train_bpe(words, n_merges, show=True):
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
        if show:
            print(f"第 {step+1} 次合并: ({a}, {b}) 频次={cnt} → 新 token「{merged}」")
    return words

def rep(tag, words, n):
    print(f'=== {tag} ===')
    print("初始（按字切）:", ['|'.join(w) for w in words], f"共 {sum(len(w) for w in words)} 个 token")
    r = train_bpe(words, n)
    print(f'{n} 次合并后:', ['|'.join(w) for w in r], f"共 {sum(len(w) for w in r)} 个 token\n")

def main():
    base = [list(w) for w in ["我喜欢", "我喜欢", "我喜欢学习", "苹果", "香蕉", "学习"]]
    rep('正文版：6 个词合并 3 次', base, 3)
    rep('改哪会坏：合并次数 3 → 5', base, 5)
    rep('换个数：苹果出现两次（7 个词）', [list(w) for w in ["我喜欢", "我喜欢", "我喜欢学习", "苹果", "苹果", "香蕉", "学习"]], 3)
    rep('换个数：同一句写法的频次效应（我喜欢学习 出现两次）', [list(w) for w in ["我喜欢", "我喜欢", "我喜欢学习", "我喜欢学习", "苹果", "香蕉", "学习"]], 3)
    rep('换个数：英文语料 low low low lower widest newest', [list(w) for w in ["low low low lower widest newest"]], 4)

    # 改哪会坏：一轮合并两对（同轮撞车的规则被吞掉）
    print('=== 改哪会坏：most_common(2) ===')
    words = [list(w) for w in ["我喜欢", "我喜欢", "我喜欢学习", "苹果", "香蕉", "学习"]]
    for step in range(3):
        pairs = Counter()
        for w in words:
            for a, b in zip(w, w[1:]):
                pairs[(a, b)] += 1
        if not pairs:
            break
        tops = [p for p, _ in pairs.most_common(2)]
        new_words = []
        for w in words:
            out, i = [], 0
            while i < len(w):
                hit = None
                for (a, b) in tops:
                    if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                        hit = (a, b)
                        break
                if hit:
                    out.append(hit[0] + hit[1]); i += 2
                else:
                    out.append(w[i]); i += 1
            new_words.append(out)
        words = new_words
        print(f'第 {step+1} 轮同时合并 {tops} →', ['|'.join(w) for w in words],
              f'共 {sum(len(w) for w in words)} 个 token')


if __name__ == "__main__":
    main()
