import numpy as np, io, sys, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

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


def run(half, dim=16):
    m = np.zeros((len(vocab), len(vocab)))
    for s in sents:
        for i, w in enumerate(s):
            for u in s[max(0, i - half):i + half + 1]:
                if u != w:
                    m[idx[w], idx[u]] += 1
    p = np.maximum(np.log((m + 1e-9) * m.sum() / (m.sum(1)[:, None] * m.sum(0)[None, :] + 1e-9)), 0)
    U, S, _ = np.linalg.svd(p)
    v = U[:, :dim] * S[:dim]
    v = v / np.linalg.norm(v, axis=1, keepdims=True)

    def c(a, b):
        return float(v[idx[a]] @ v[idx[b]])
    return m, c


print('总词位 =', sum(len(s) for s in sents), '| 词表', len(vocab))
for half in (1, 3):
    m, c = run(half)
    print('窗口±%d: co 非零格子 %d（%.1f%%）｜悟空-行者 %.3f｜悟空-师傅 %.3f｜悟空-桌子 %.3f'
          % (half, int((m > 0).sum()), 100 * (m > 0).mean(), c('悟空', '行者'), c('悟空', '师傅'), c('悟空', '桌子')))
for dim in (2, 4, 16):
    m, c = run(3, dim)
    print('dim=%-2d: 悟空-行者 %.3f｜悟空-金箍棒 %.3f｜悟空-桌子 %.3f' % (dim, c('悟空', '行者'), c('悟空', '金箍棒'), c('悟空', '桌子')))

md = open('md/4/4.2.md', encoding='utf-8').read()
blocks = re.findall(r'```python\n(.*?)```', md, re.S)
print('\n4.2 python 块行数:', [len(b.rstrip().split('\n')) for b in blocks])
print('4.2 节 python 块数:', len(blocks))
