# 图片 Token 折算（以主流 API 规则为例）
def image_tokens(width, height, detail="high"):
    if detail == "low":
        return 85                          # 低清：固定 85 Token
    # 高清：先缩到 512 的倍数网格，再按 512x512 一块 = 170 Token 计
    tiles = -(-width // 512) * -(-height // 512)      # 向上取整的块数
    return 170 * tiles + 85

def monthly_cost(images_per_day, width=1280, height=960, price_per_m=2.5):
    t = image_tokens(width, height)
    monthly_tokens = images_per_day * 30 * (t + 300)  # 图 + 平均提示词/回答
    return monthly_tokens / 1_000_000 * price_per_m

for n in [100, 1000, 10000]:
    print(f"每天 {n} 张图 → 单图约 {image_tokens(1280,960)} Token → "
          f"月成本 ≈ {monthly_cost(n):.1f} 美元")
# 低清模式成本只有高清的 1/10——质检看大面用低清，看细节才用高清
# 视频更狠：抽帧后按图片计费，1 分钟视频 ≈ 30~120 张图
