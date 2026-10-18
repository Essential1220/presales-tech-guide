import numpy as np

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

vocab = sorted({w for s in sents for w in s})
idx = {w: i for i, w in enumerate(vocab)}
co = np.zeros((len(vocab), len(vocab)))
for s in sents:
    for i, w in enumerate(s):
        for u in s[max(0, i - 3): i + 4]:
            if u != w:
                co[idx[w], idx[u]] += 1

pmi = np.log((co + 1e-9) * co.sum() / (co.sum(1)[:, None] * co.sum(0)[None, :] + 1e-9))
ppmi = np.maximum(pmi, 0)

U, S, _ = np.linalg.svd(ppmi)
vec = U[:, :16] * S[:16]

def cos(a, b):
    a, b = vec[idx[a]], vec[idx[b]]
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

print("词表大小:", len(vocab))
print("悟空 vs 行者   :", round(cos("悟空", "行者"), 3))
print("悟空 vs 金箍棒 :", round(cos("悟空", "金箍棒"), 3))
print("悟空 vs 桌子   :", round(cos("悟空", "桌子"), 3))


def topk(w, k=8):
    v = vec[idx[w]]
    v = v / np.linalg.norm(v)
    M = vec / np.linalg.norm(vec, axis=1, keepdims=True)
    sims = M @ v
    order = np.argsort(-sims)
    out = [(vocab[i], round(float(sims[i]), 3)) for i in order if vocab[i] != w][:k]
    return out


print('\n-- 与"悟空"最近的词 --')
for w, s in topk('悟空'):
    print(f'  {w} {s}')
print('-- 与"桌子"最近的词 --')
for w, s in topk('桌子'):
    print(f'  {w} {s}')
print('-- 与"妖怪"最近的词 --')
for w, s in topk('妖怪', 5):
    print(f'  {w} {s}')

# 改哪会坏 1：不做 PPMI，直接用裸共现计数
U2, S2, _ = np.linalg.svd(co)
vec2 = U2[:, :16] * S2[:16]


def cos2(a, b):
    a, b = vec2[idx[a]], vec2[idx[b]]
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


print('\n[A 裸共现，不挤水分] 悟空-行者 %.3f｜悟空-金箍棒 %.3f｜悟空-桌子 %.3f' % (
    cos2('悟空', '行者'), cos2('悟空', '金箍棒'), cos2('悟空', '桌子')))
# 改哪会坏 2：维度从 16 降到 2
for dim in (2, 4, 16):
    Ud, Sd, _ = np.linalg.svd(ppmi)
    v = Ud[:, :dim] * Sd[:dim]

    def cosd(a, b):
        a, b = v[idx[a]], v[idx[b]]
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    print('[B dim=%-2d] 悟空-行者 %.3f｜悟空-金箍棒 %.3f｜悟空-桌子 %.3f' % (
        dim, cosd('悟空', '行者'), cosd('悟空', '金箍棒'), cosd('悟空', '桌子')))

# 改哪会坏 3：把窗口从 ±3 收窄到 ±1
for half in (1, 3):
    c = np.zeros((len(vocab), len(vocab)))
    for s in sents:
        for i, w in enumerate(s):
            for u in s[max(0, i - half): i + half + 1]:
                if u != w:
                    c[idx[w], idx[u]] += 1
    p = np.log((c + 1e-9) * c.sum() / (c.sum(1)[:, None] * c.sum(0)[None, :] + 1e-9))
    Ux, Sx, _ = np.linalg.svd(np.maximum(p, 0))
    vx = Ux[:, :16] * Sx[:16]

    def cosx(a, b):
        a, b = vx[idx[a]], vx[idx[b]]
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    nz = int((np.maximum(p, 0) == 0).sum())
    print('[C 窗口±%d] 非零元素 %d 个｜悟空-行者 %.3f｜悟空-师傅 %.3f' % (
        half, int((np.maximum(p, 0) > 0).sum()), cosx('悟空', '行者'), cosx('悟空', '师傅')))
