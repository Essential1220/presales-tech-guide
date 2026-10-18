text = "白日依山尽"
pairs = [(text[:i], text[i]) for i in range(1, len(text))]
for q, a in pairs:
    print(f"看到「{q}」→ 该猜「{a}」")
print("一句 5 个字的话，白送", len(pairs), "道训练题")

# ResNet-50 共 25,557,032 个参数，最后的输出头是 2048→1000 类
backbone = 25_557_032 - (2048 * 1000 + 1000)
head_2cls = 2048 * 2 + 2
print(f"冻结骨干 {backbone:,} 个参数，只训练输出头 {head_2cls:,} 个")
print(f"要学的参数只占全部的 {head_2cls / (backbone + head_2cls):.4%}")
