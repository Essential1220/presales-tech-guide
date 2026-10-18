# 4.11 配比：权重给 0 的领域等于没学过
# 演示口径与系数均为教学用途，不是任何论文的拟合值。

print('\n③ 数据配比：权重给 0 的那个领域，模型等于没学过')
doms = ['通用网页', '书籍百科', '代码', '中文语料', '行业专业']


def dom_loss(D, floor, scale):
    return None if D <= 0 else floor + scale / (D ** 0.08)


for tag, mix in (('默认配比', [.40, .20, .20, .20, .00]),
                ('调整后配比', [.30, .15, .25, .20, .10])):
    D_total = 2e11
    cells = []
    for i, (d, m) in enumerate(zip(doms, mix)):
        D = D_total * m
        l = dom_loss(D, 1.6 + 0.1 * i, 6 + 1.5 * i)
        cells.append('%s %s' % (d, '未参与训练' if l is None else f'{D/1e9:.0f}B→{l:.2f}'))
    print(f"  {tag}（总 {D_total/1e9:.0f}B token）：" + '｜'.join(cells))
print('  → 把行业专业从 0 提到 0.10，加权总损失几乎不动，但那一格从“完全不会”变成“学到了”。')
print('    配比调优的真实形态不是刷高总分，是补上你业务要的那一格。')
