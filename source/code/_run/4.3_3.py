import torch

@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens=20, temperature=0.8, top_k=5):
    model.eval()
    ids = list(prompt_ids)                       # 已有的上下文
    for _ in range(max_new_tokens):
        # 每步把"目前全部文本"喂给模型，取最后一个位置的 logits
        logits = model(torch.tensor([ids]))[0, -1]

        # ── 采样策略：temperature 控随机性，top_k 截断长尾 ──
        logits = logits / temperature            # 温度高→更敢冒险
        vals, idxs = torch.topk(logits, top_k)   # 只在概率前 k 里选
        probs = torch.softmax(vals, dim=-1)
        next_id = idxs[torch.multinomial(probs, 1)].item()

        if next_id == EOS_ID:                    # 模型自己喊停
            break
        ids.append(next_id)                      # 拼到末尾，进入下一轮
    return ids

# 三个参数就是控制台上的三个旋钮：
# temperature=0 → 背书模式（几乎确定）；=1.2 → 天马行空（易胡说）
# top_k 越小输出越稳；max_new_tokens 直接换算成 API 账单上的钱
