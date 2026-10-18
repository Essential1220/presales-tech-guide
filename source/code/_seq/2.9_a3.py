for th in (1.5, 0.9, 0.5):
    p = (score >= th).astype(int)
    acc, prec, rec, f1 = prf(y, p)
    print(f'阈值={th} 预测为正={int(p.sum())} 条',
          f'准确率={acc:.3f} 精确率={prec:.3f} 召回率={rec:.3f} F1={f1:.3f}')
