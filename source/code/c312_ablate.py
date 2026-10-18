# -*- coding: utf-8 -*-
"""3.12 附录消融实验：去掉位置编码 / 去掉因果掩码，看这 8 句玩具任务会怎样。"""
import io, os, re, sys, time, subprocess, tempfile
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

SRC = open('code/c312_mini_transformer.py', encoding='utf-8').read()
PE_LINE = 'rows.append(x[pos] + self.pe[pos])'
CAUSAL = '    if causal:'

variants = {
    '原版（有位置编码 + 有因果掩码）': SRC,
    '去掉位置编码（只加词嵌入）': SRC.replace(PE_LINE, 'rows.append(x[pos])', 1),
    '去掉因果掩码（解码器能看未来）': SRC.replace(CAUSAL, '    if False:', 1),
}

for name, code in variants.items():
    assert code != SRC or name.startswith('原版')
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(code)
        path = f.name
    t0 = time.time()
    r = subprocess.run([sys.executable, path], capture_output=True, text=True, encoding='utf-8')
    dt = time.time() - t0
    out = r.stdout or ''
    losses = [float(x) for x in re.findall(r'Epoch\s+\d+ \| loss=([\d.]+)', out)]
    pairs = re.findall(r"-> '([^']*)'\s+参考:'([^']*)'", out)
    good = sum(1 for a, b in pairs if a == b)
    print(f'{name}')
    print(f'   耗时 {dt:.1f}s｜退出码 {r.returncode}｜Epoch1 loss={losses[0]:.4f} → Epoch100 loss={losses[-1]:.4f}')
    print(f'   8 句译对 {good}/{len(pairs)}')
    if r.returncode:
        print('   STDERR:', r.stderr[-200:])
    os.unlink(path)
