import torch, math
torch.manual_seed(0)

# 1) 正弦位置编码
d, N = 16, 50
pe = torch.zeros(N, d)
pos = torch.arange(N).unsqueeze(1).float()
i = torch.arange(0, d, 2).float()
div = torch.exp(-math.log(10000.0) * i / d)
pe[:, 0::2] = torch.sin(pos * div)
pe[:, 1::2] = torch.cos(pos * div)
print('位置编码矩阵:', tuple(pe.shape))
cs = torch.nn.functional.cosine_similarity
print('pos3 与 pos4 相似度:', round(cs(pe[3], pe[4], dim=0).item(), 3),
      '| pos3 与 pos30:', round(cs(pe[3], pe[30], dim=0).item(), 3))

# 2) 因果掩码
N2 = 4
scores = torch.randn(N2, N2)
mask = torch.triu(torch.ones(N2, N2), diagonal=1).bool()
scores = scores.masked_fill(mask, float('-inf'))
A = scores.softmax(-1)
print('掩码后注意力权重(每行=一个词能看的范围):')
print(A.numpy().round(3))


import math
import random
import torch
from torch import nn

# 固定随机种子，便于重复运行
random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(1)

# 模型参数
D = 32           # 每个 Token 的向量维度；本例要求为正偶数
HEADS = 2        # 注意力头数；D 必须能被 HEADS 整除
D_FF = 64        # FFN 中间层的维度
NUM_LAYERS = 2   # Encoder 和 Decoder 各自堆叠的层数
MAX_LENGTH = 32  # 位置编码表支持的最大 Token 数

en_cn_pairs = [
    ("there is a cat under the table", "桌子 下面 有 一只 猫"),
    ("there is a dog on the chair", "椅子 上面 有 一只 狗"),
    ("there is a cat on the chair", "椅子 上面 有 一只 猫"),
    ("there is a dog under the table", "桌子 下面 有 一只 狗"),
    ("there is a small cat on the table", "桌子 上面 有 一只 小 猫"),
    ("there is a small dog under the chair", "椅子 下面 有 一只 小 狗"),
    ("there is a black cat under the chair", "椅子 下面 有 一只 黑色 猫"),
    ("there is a black dog on the table", "桌子 上面 有 一只 黑色 狗"),
]

# 1. 分别收集英文和中文 Token，去重、排序，建立词表。
source_words = sorted({word for english, chinese in en_cn_pairs for word in english.split()})
target_words = ["<BOS>", "<EOS>"] + sorted(
    {word for english, chinese in en_cn_pairs for word in chinese.split()}
)

# 列表用于“ID → Token”，字典用于“Token → ID”。
source_ids = {word: i for i, word in enumerate(source_words)}
target_ids = {word: i for i, word in enumerate(target_words)}
BOS = target_ids["<BOS>"]
EOS = target_ids["<EOS>"]

# 2. 将每对句子转换为一维整数张量，中文目标两端加入 BOS 和 EOS。
examples = []
for english, chinese in en_cn_pairs:
    source = [source_ids[word] for word in english.split()]
    target = [BOS] + [target_ids[word] for word in chinese.split()] + [EOS]
    examples.append((
        torch.tensor(source, dtype=torch.long),
        torch.tensor(target, dtype=torch.long),
    ))

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_length):
        super().__init__()
        pe = torch.zeros(max_length, d_model)
        for pos in range(max_length):
            for i in range(d_model // 2):
                angle = pos / (10000.0 ** (2 * i / d_model))
                pe[pos, 2 * i] = math.sin(angle)
                pe[pos, 2 * i + 1] = math.cos(angle)
        # 固定位置表，不参与梯度更新。
        self.register_buffer("pe", pe)

    def forward(self, x):
        rows = []
        for pos in range(len(x)):
            rows.append(x[pos] + self.pe[pos])  # 两个 [D] 向量逐元素相加。
        return torch.stack(rows)  # 把多行 [D] 叠成 [句长, D]。

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # 创建形状为 [vocab_size, D] 的词向量表，每个 Token ID 对应一行。
        self.embedding = nn.Embedding(vocab_size, D)
        self.position = PositionalEncoding(D, MAX_LENGTH)

    def forward(self, token_ids):
        # 输入为一维 Token ID 张量，形状为 [L]。
        # 按 ID 查出每个 Token 的词向量，得到 [L, D]，再按论文乘以 sqrt(D)。
        x = self.embedding(token_ids) * math.sqrt(D)
        return self.position(x)  # 加入位置编码，输出形状仍为 [L, D]。

def attention(q, k, v, causal=False):
    # [Lq, Dh] @ [Dh, Lk] -> [Lq, Lk]，每行是一个 Query 的分数。
    scores = q @ k.T / math.sqrt(q.shape[-1])

    if causal:
        # 右上三角为 True，表示未来位置（j > i）需要屏蔽。
        mask = torch.triu(torch.ones_like(scores, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))

    # 沿 Key 方向归一化；被屏蔽位置的权重为 0。
    weights = torch.softmax(scores, dim=-1)  # [Lq, Lk]
    return weights @ v  # [Lq, Lk] @ [Lk, Dh] -> [Lq, Dh]

class AttentionHead(nn.Module):
    def __init__(self):
        super().__init__()
        head_dim = D // HEADS  # 单个头的维度 Dh，本例为 32 / 2 = 16。
        # 分别学习 Q、K、V 的投影，将每个位置从 D 维映射到 Dh 维。
        self.q_proj = nn.Linear(D, head_dim)
        self.k_proj = nn.Linear(D, head_dim)
        self.v_proj = nn.Linear(D, head_dim)

    def forward(self, query, key, value, causal=False):
        q = self.q_proj(query)  # [Lq, D] -> [Lq, Dh]
        k = self.k_proj(key)    # [Lk, D] -> [Lk, Dh]
        v = self.v_proj(value)  # [Lk, D] -> [Lk, Dh]
        # 用 Q、K 计算权重，再汇总 V；本例仅 Decoder 自注意力启用因果掩码。
        return attention(q, k, v, causal)  # 输出 [Lq, Dh]。

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        # 每个头分别学习自己的 Q、K、V 投影，参数相互独立。
        self.heads = nn.ModuleList([AttentionHead() for _ in range(HEADS)])
        # 对拼接后的特征做输出投影，融合各个头的信息，维度保持 D。
        self.out_proj = nn.Linear(D, D)

    def forward(self, query, key, value, causal=False):
        outputs = []
        # 所有头读取相同输入，各自得到一个 [Lq, Dh] 的结果。
        for head in self.heads:
            outputs.append(head(query, key, value, causal))
        # 沿特征维拼接：HEADS 个 [Lq, Dh] -> [Lq, HEADS * Dh] = [Lq, D]。
        joined = torch.cat(outputs, dim=-1)
        return self.out_proj(joined)  # 输出仍为 [Lq, D]。

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(D, D_FF),  # 升维：[L, D] -> [L, D_FF]，本例 32 -> 64。
            nn.ReLU(),           # 引入非线性，形状保持 [L, D_FF]。
            nn.Linear(D_FF, D),  # 降维：[L, D_FF] -> [L, D]，本例 64 -> 32。
        )

    def forward(self, x):
        # 各位置使用相同的参数，句长 L 保持不变。
        return self.network(x)  # 输入和输出均为 [L, D]。

class EncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_mha = MultiHeadAttention()   # 多头自注意力：在英文位置之间交换信息。
        self.ffn = FeedForward()               # FFN：逐位置加工特征。
        self.norm1 = nn.LayerNorm(D)           # 自注意力残差相加后的归一化。
        self.norm2 = nn.LayerNorm(D)           # FFN 残差相加后的归一化。

    def forward(self, x):
        # 输入 x 已经过 Embedding 和位置编码，形状为 [S, D]。
        # 1–2. 多头自注意力 → Add & Norm。
        # Q、K、V 都来自 x；所有英文位置可以相互读取。
        x = self.norm1(x + self.self_mha(x, x, x))

        # 3–4. FFN → Add & Norm；残差使用进入 FFN 前的 x。
        x = self.norm2(x + self.ffn(x))
        return x  # [S, D]，作为下一层的输入。

class Encoder(nn.Module):
    def __init__(self, num_layers):
        super().__init__()
        # 各层结构相同，参数独立。
        self.layers = nn.ModuleList([EncoderLayer() for _ in range(num_layers)])

    def forward(self, x):
        # 英文输入表示 → 第 1 层 → 第 2 层 → … → 最后一层。
        for layer in self.layers:
            x = layer(x)  # 每层均执行：自注意力 → Add & Norm → FFN → Add & Norm。
        return x  # [S, D]，作为 Decoder 读取的 encoder_output。

class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = MultiHeadAttention()   # 因果自注意力：读取允许看到的中文前缀。
        self.cross_attn = MultiHeadAttention()  # 交叉注意力：根据中文表示读取英文 encoder_output。
        self.ffn = FeedForward()                # FFN：逐位置加工中文特征。
        self.norm1 = nn.LayerNorm(D)            # 自注意力残差相加后的归一化。
        self.norm2 = nn.LayerNorm(D)            # 交叉注意力残差相加后的归一化。
        self.norm3 = nn.LayerNorm(D)            # FFN 残差相加后的归一化。

    def forward(self, x, encoder_output):
        # x: [T, D]，中文前缀表示；encoder_output: [S, D]，英文编码结果。
        # 1–2. 因果多头自注意力 → Add & Norm；位置 i 只能读取 0 到 i。
        x = self.norm1(x + self.self_attn(x, x, x, causal=True))

        # 3–4. 多头交叉注意力 → Add & Norm。
        # Q 来自中文 x，K、V 来自英文 encoder_output；输出与 x 都是 [T, D]。
        x = self.norm2(x + self.cross_attn(x, encoder_output, encoder_output))

        # 5–6. FFN → Add & Norm；残差使用进入 FFN 前的 x。
        x = self.norm3(x + self.ffn(x))
        return x  # [T, D]，作为下一层的中文输入。

class Decoder(nn.Module):
    def __init__(self, num_layers):
        super().__init__()
        # 堆叠多个独立的 DecoderLayer，各层拥有自己的注意力、FFN 和归一化参数。
        self.layers = nn.ModuleList([DecoderLayer() for _ in range(num_layers)])

    def forward(self, x, encoder_output):
        # 中文输入表示 → 第 1 层 → 第 2 层 → … → 最后一层。
        for layer in self.layers:
            # 每层更新中文 x，并读取同一份英文 encoder_output；encoder_output 不在此处更新。
            x = layer(x, encoder_output)
        return x  # [T, D]，后续再投影到中文词表，计算各 Token 的分数。

class MiniTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        # 两种语言分别使用自己的词向量表。
        # TokenEmbedding 内部已完成：查词向量 → 乘以 sqrt(D) → 加位置编码。
        self.source_embedding = TokenEmbedding(len(source_words))
        self.target_embedding = TokenEmbedding(len(target_words))

        # Encoder 编码英文；Decoder 根据中文前缀读取英文编码结果。
        self.encoder = Encoder(NUM_LAYERS)
        self.decoder = Decoder(NUM_LAYERS)

        # 将每个中文位置的 D 维表示，映射为中文词表中各 Token 的分数。
        self.output_projection = nn.Linear(D, len(target_words))

    def encode(self, source):
        # source 是英文 Token ID，形状为 [S]。
        # TokenEmbedding 加入词向量与位置信息：[S] → [S, D]。
        # Encoder 输出仍为 [S, D]；推理时只需计算一次，供各生成步骤复用。
        return self.encoder(self.source_embedding(source))

    def decode(self, target, encoder_output):
        # target 是中文前缀的 Token ID：[T]；encoder_output 是英文表示：[S, D]。
        x = self.target_embedding(target)  # 查词向量、缩放并加位置编码：[T] → [T, D]。
        x = self.decoder(x, encoder_output)  # 因果自注意力与交叉注意力处理后，仍为 [T, D]。
        # 输出 logits：[T, 中文词表大小]，每行用于预测对应位置的下一个 Token。
        # 训练时直接交给 CrossEntropyLoss，无需在这里先做 Softmax。
        return self.output_projection(x)

    def forward(self, source, target):
        # 完整前向过程：先编码英文，再结合中文前缀计算词表分数。
        # 训练时 target 传入完整中文目标去掉末尾 EOS 后的序列。
        encoder_output = self.encode(source)
        return self.decode(target, encoder_output)

# 1. 创建模型实例，并固定初始化，方便重复运行时比较结果。
torch.manual_seed(42)
model = MiniTransformer()

# 2. 配置损失函数和优化器。
# CrossEntropyLoss 接收原始 logits，不需要提前做 Softmax。
criterion = nn.CrossEntropyLoss()
# model.parameters() 收集整个模型的可训练参数；Adam 用学习率 0.003 更新它们。
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
losses = []  # 记录每轮训练的平均句子损失，用于画图。

model.train()  # 切换到训练模式；真正的计算和参数更新在下面的循环中进行。
for epoch in range(100):  # 一轮（Epoch）会遍历全部 8 对句子，共训练 100 轮。
    random.shuffle(examples)  # 每轮打乱句对顺序，避免总按固定顺序学习。
    total_loss = 0.0
    for source, target in examples:  # 一次处理一对句子，并更新一次参数。
        # 3. 前向计算：英文作为 Encoder 输入，真实中文前缀作为 Decoder 输入。
        # target[:-1] 去掉末尾 EOS；输出 logits 的形状为 [T, 中文词表大小]。
        logits = model(source, target[:-1])
        # target[1:] 去掉开头 BOS，作为各位置要预测的下一个 Token，形状为 [T]。
        # 默认对当前句子中所有预测位置的损失取平均。
        loss = criterion(logits, target[1:])

        # 4. 更新参数：先清除上一次的梯度，再计算本次梯度，最后由 Adam 更新参数。
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()  # 只累计损失数值，不保留计算图。

    # 5. 对本轮 8 个句子的损失取平均，记录并定期打印训练进度。
    losses.append(total_loss / len(examples))
    if epoch == 0 or (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch + 1:3d} | loss={losses[-1]:.4f}")

@torch.no_grad()
def translate(english):
    model.eval()

    # 1. 将英文按空格分词，再查词表得到一维 Token ID 张量，形状为 [S]。
    source = torch.tensor([source_ids[word] for word in english.split()])
    # 英文只需编码一次，得到 [S, D] 的表示，后续每一步生成都复用它。
    encoder_output = model.encode(source)
    prefix = [BOS]  # 中文前缀从 BOS 开始，后续逐步追加模型自己生成的 Token。

    # 2. 逐个生成中文 Token，最多生成 16 步，同时保证输入不超出位置表容量。
    for step in range(min(16, MAX_LENGTH)):
        target = torch.tensor(prefix)  # 将当前完整前缀转为 ID 张量，形状为 [T]。
        # Decoder 读取中文前缀和英文表示，输出 [T, 中文词表大小] 的分数。
        logits = model.decode(target, encoder_output)
        # 只取最后一个位置的分数，用来预测前缀之后的下一个 Token。
        # 选择分数最高的 Token ID。
        next_id = logits[-1].argmax().item()
        if next_id == EOS:
            break  # 预测到结束标记就停止，不将 EOS 加入译文。
        prefix.append(next_id)  # 将预测结果追加到前缀，作为下一步的输入。

    # 3. 去掉开头的 BOS，将其余 ID 转回中文 Token，再拼成译文。
    return "".join(target_words[i] for i in prefix[1:])

# 1. 取第一对句子，参考译文只用于最后对照，不作为模型输入。
trace_english, trace_reference = en_cn_pairs[0]
trace_reference = trace_reference.replace(" ", "")
# 将英文转换为 Token ID 张量，形状为 [S]。
trace_source = torch.tensor([source_ids[word] for word in trace_english.split()])

# trace_prefix：送入 Decoder 的中文前缀，从 BOS 开始。
# trace_rows：每步的展示记录，保存步数、输入前缀、预测 Token 及其概率。
# trace_ids：每步预测出的 Token ID，包括模型可能生成的 EOS。
trace_prefix, trace_rows, trace_ids = [BOS], [], []
model.eval()  # 切换到评估模式。
with torch.no_grad():  # 只观察生成过程，无需记录梯度。
    # 2. 英文只编码一次，得到 [S, D] 的表示，供所有生成步骤复用。
    trace_encoder_output = model.encode(trace_source)
    for step in range(min(16, MAX_LENGTH)):  # 与 translate 使用相同的生成上限。
        # 当前前缀长度为 T，Decoder 输出形状为 [T, 中文词表大小]。
        logits = model.decode(torch.tensor(trace_prefix), trace_encoder_output)
        # 最后一个位置用于预测下一个 Token；Softmax 将词表分数转换为概率，供展示使用。
        probabilities = logits[-1].softmax(dim=-1)
        next_id = logits[-1].argmax().item()  # 贪心选择分数最高的 Token ID。

        # 3. 先记录本步输入的前缀，再追加预测结果，保证表格每行能对应本次计算。
        prefix_text = " ".join(target_words[i] for i in trace_prefix)
        trace_rows.append((step + 1, prefix_text, target_words[next_id], probabilities[next_id].item()))
        trace_ids.append(next_id)
        if next_id == EOS:
            break  # EOS 已记录在展示数据中，但不加入下一步前缀或最终译文。
        trace_prefix.append(next_id)  # 下一步以前缀加上本步预测结果作为输入。

# 4. 判断是否因生成 EOS 而结束；否则说明达到了生成长度上限。
trace_finished = trace_ids[-1] == EOS
# 去掉开头的 BOS，将中文 Token 拼成完整译文。
trace_text = "".join(target_words[i] for i in trace_prefix[1:])
assert trace_text == translate(trace_english)  # 展开的演示与正式翻译函数应一致。

# 让模型翻译全部 8 句训练语料，并展开第一步到末步的生成过程
for english, chinese in en_cn_pairs:
    print(f"{english!r:45} -> {translate(english)!r}   参考:{chinese.replace(' ', '')!r}")

print()
print("逐步生成过程（第一句）：")
for step, prefix_text, tok, prob in trace_rows:
    print(f"步{step} | 输入前缀:{prefix_text:<22} 预测:{tok:<6} 概率:{prob:.3f}")
print("译文:", trace_text, "| 与 translate() 一致:", trace_text == translate(trace_english))
