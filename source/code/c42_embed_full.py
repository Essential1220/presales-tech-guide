import numpy as np

# 内置小语料（已切好词）：真实项目换成 jieba 分词后的大文本
sents = [
    "悟空 举起 金箍棒 打 妖怪",       "行者 举起 金箍棒 打 妖怪",
    "悟空 一个 跟头 翻 到 云端",      "行者 一个 跟头 翻 到 云端",
    "悟空 保护 师傅 去 西天 取经",    "行者 保护 师傅 去 西天 取经",
    "悟空 用 火眼金睛 认出 妖怪",     "行者 用 火眼金睛 认出 妖怪",
    "悟空 请来 观音 菩萨 降妖",      "行者 请来 观音 菩萨 降妖",
    "悟空 打败 了 牛魔王",           "行者 打败 了 牛魔王",
    "悟空 把 金箍棒 藏 在 耳朵 里",   "金箍棒 变 成 一根 绣花针",
    "金箍棒 重 一万三千 五百 斤",     "唐僧 念 起 紧箍咒 悟空 头疼",
    "唐僧 骑 着 白马 走 在 大路 上",  "八戒 拿 着 钉耙 走 在 后面",
    "沙僧 挑 着 行李 跟 着 师傅",     "师傅 被 妖怪 抓 走 了",
    "悟空 急忙 追赶 妖怪",           "行者 急忙 追赶 妖怪",
    "八戒 偷懒 躺 在 树 下 睡觉",     "红孩儿 喷出 三昧真火",
    "桌子 上 放 着 一盘 水果",        "八戒 坐 在 桌子 旁边 吃饭",
    "桌子 上 的 水果 被 八戒 吃 光",  "板凳 靠 在 墙角",
    "板凳 坏 了 需要 修理",          "妖怪 想 吃 唐僧 肉",
]
sents = [s.split() for s in sents]

# ① 统计共现：窗口内的词两两算一次同现次数
vocab = sorted({w for s in sents for w in s})
idx = {w: i for i, w in enumerate(vocab)}
co = np.zeros((len(vocab), len(vocab)))
for s in sents:
    for i, w in enumerate(s):
        for u in s[max(0, i - 3): i + 4]:
            if u != w:
                co[idx[w], idx[u]] += 1

# ② PPMI 加权：把"高频虚词"的水分挤掉，只留"显著同现"
pmi = np.log((co + 1e-9) * co.sum() / (co.sum(1)[:, None] * co.sum(0)[None, :] + 1e-9))
ppmi = np.maximum(pmi, 0)

# ③ SVD 降维：每个词得到一个 16 维稠密向量——这就是 Embedding
U, S, _ = np.linalg.svd(ppmi)
vec = U[:, :16] * S[:16]


def cos(a, b):
    a, b = vec[idx[a]], vec[idx[b]]
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def nearest(w, k=8):
    v = vec / np.linalg.norm(vec, axis=1, keepdims=True)
    sims = v @ v[idx[w]]
    order = [i for i in np.argsort(-sims) if vocab[i] != w][:k]
    return ', '.join(f'{vocab[i]} {sims[i]:.3f}' for i in order)


print("词表大小:", len(vocab))
print("悟空 vs 行者   :", round(cos("悟空", "行者"), 3))    # 高，同一人的不同称呼
print("悟空 vs 金箍棒 :", round(cos("悟空", "金箍棒"), 3))  # 中，强关联
print("悟空 vs 桌子   :", round(cos("悟空", "桌子"), 3))    # 低，语义无关
print("悟空 最近邻:", nearest('悟空'))
print("桌子 最近邻:", nearest('桌子'))
print("妖怪 最近邻:", nearest('妖怪'))
