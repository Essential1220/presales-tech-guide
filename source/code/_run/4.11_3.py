# 4.11 配比：来源权重为 0 仅表示该来源未采样
# 演示口径与系数均为教学用途，不是任何论文的拟合值。

print('\n③ 数据配比：来源权重给 0 仅表示该来源未采样，不代表其他来源无同类知识')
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
        cells.append('%s %s' % (d, '该来源未采样' if l is None else f'{D/1e9:.0f}B→{l:.2f}'))
    print(f"  {tag}（总 {D_total/1e9:.0f}B token）：" + '｜'.join(cells))
print('  → 来源权重为 0 仅表示该来源未采样，不代表其他来源无同类知识；None 非模型能力预测。')
print('    本脚本不计算加权总损失或真实领域能力；业务能力变化需独立评测。')
