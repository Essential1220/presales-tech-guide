def train_vram_gb(params_b, precision_bytes=2, optimizer="adam"):
    """训练显存估算（单位 GB，params_b = 参数量，单位 10 亿）"""
    weights = params_b * precision_bytes              # 权重本身
    grads   = params_b * precision_bytes              # 梯度
    # Adam 还要存 m、v 两个动量，各一份权重
    opt_state = params_b * precision_bytes * (2 if optimizer == "adam" else 0)
    # 前向激活值与 batch/序列长度相关，粗估为权重的 20%
    activations = weights * 0.2
    total = (weights + grads + opt_state + activations) * 1.2   # +20% 碎片余量
    return total

def infer_vram_gb(params_b, precision_bytes=2, seq_len=4096, batch=1):
    """推理显存：权重 + KV Cache（随上下文长度线性涨，见 4.4）"""
    weights = params_b * precision_bytes
    kv = params_b * 0.1 * precision_bytes * (seq_len / 4096) * batch
    return (weights + kv) * 1.2

for p in [7, 14, 72]:
    print(f"{p}B 模型 | 训练 {train_vram_gb(p):.0f}GB (需 {train_vram_gb(p)/80:.1f} 张 A100) "
          f"| 推理 {infer_vram_gb(p):.0f}GB")
# 上面这行按 FP16 权重+梯度+Adam 两个动量+两成激活再乘 1.2 碎片算，7B 得到 71GB（≈0.9 张 A100-80G）。
# 常见"7B 全量训练 112GB"是另一套口径：FP32 全 Adam（每参数 4 权重+4 梯度+8 动量=16 字节）。
# 两个数都对，差的是精度假设——报价前先说清用哪一套。见 7.2 的同一笔账。
# LoRA 省的不是那 0.0x% 的参数名头，而是"冻结部分不再存梯度和优化器状态"：14+14+28 这三项里后两项几乎全免
