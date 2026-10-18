import json

# ── SFT 数据：指令 + 期望回答，教模型"该怎么答" ──
sft_samples = [
    {"messages": [
        {"role": "system", "content": "你是公司制度问答助手"},
        {"role": "user", "content": "出差住宿标准是多少"},
        {"role": "assistant", "content": "一线城市每晚不超过 500 元，其他城市不超过 350 元。"},
    ]},
]

# ── DPO 数据：同一问题配两个回答，标注哪个更好 ──
dpo_samples = [
    {"prompt": "介绍下我们的产品",
     "chosen": "我们是面向金融行业的智能客服系统，支持 7x24 自动应答和工单集成。",
     "rejected": "我们的产品非常领先，赋能千行百业，打造行业新生态。"},   # 空话 = 负样本
]

with open("train_sft.jsonl", "w", encoding="utf-8") as f:
    for s in sft_samples:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")

with open("train_dpo.jsonl", "w", encoding="utf-8") as f:
    for s in dpo_samples:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")

print("SFT: 教标准答案 | DPO: 教审美和分寸 | RLHF: 人类打分训奖励模型（成本最高）")
print("工程默认顺序：先 SFT 学会格式，再 DPO 调偏好——90% 的项目到 DPO 就够了")
