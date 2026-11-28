import sys

import torch
import torch.nn as nn

PAD, BOS, EOS = 0, 1, 2
SYMBOLS = 10
VOCAB = SYMBOLS + 3


def make_batch(batch, length, gen):
    src = torch.randint(3, VOCAB, (batch, length), generator=gen)
    tgt_in = torch.cat([torch.full((batch, 1), BOS), src.flip(1)], 1)
    tgt_out = torch.cat([src.flip(1), torch.full((batch, 1), EOS)], 1)
    return src, tgt_in, tgt_out


class Seq2Seq(nn.Module):
    def __init__(self, attention, emb=32, hidden=64):
        super().__init__()
        self.attention = attention
        self.src_emb = nn.Embedding(VOCAB, emb)
        self.tgt_emb = nn.Embedding(VOCAB, emb)
        self.encoder = nn.GRU(emb, hidden, batch_first=True)
        self.decoder = nn.GRU(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden * (2 if attention else 1), VOCAB)

    def encode(self, src):
        return self.encoder(self.src_emb(src))

    def step_logits(self, dec_out, enc_out):
        if not self.attention:
            return self.out(dec_out)
        scores = dec_out @ enc_out.transpose(1, 2)
        context = torch.softmax(scores, -1) @ enc_out
        return self.out(torch.cat([dec_out, context], -1))

    def forward(self, src, tgt_in):
        enc_out, h = self.encode(src)
        dec_out, _ = self.decoder(self.tgt_emb(tgt_in), h)
        return self.step_logits(dec_out, enc_out)

    @torch.no_grad()
    def generate(self, src, steps):
        enc_out, h = self.encode(src)
        token = torch.full((src.size(0), 1), BOS)
        result = []
        for _ in range(steps):
            dec_out, h = self.decoder(self.tgt_emb(token), h)
            token = self.step_logits(dec_out, enc_out).argmax(-1)
            result.append(token)
        return torch.cat(result, 1)


def train(attention, steps=1500, seed=0, lengths=(3, 12)):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Seq2Seq(attention)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        length = int(torch.randint(lengths[0], lengths[1] + 1, (1,), generator=gen))
        src, tgt_in, tgt_out = make_batch(64, length, gen)
        logits = model(src, tgt_in)
        loss = nn.functional.cross_entropy(logits.reshape(-1, VOCAB), tgt_out.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model


def exact_match(model, length, seed=99):
    gen = torch.Generator().manual_seed(seed)
    src, _, tgt_out = make_batch(500, length, gen)
    pred = model.generate(src, length + 1)
    return (pred == tgt_out).all(1).float().mean().item()


@torch.no_grad()
def teacher_forced_vs_free(model, length, seed=99):
    gen = torch.Generator().manual_seed(seed)
    src, tgt_in, tgt_out = make_batch(500, length, gen)
    forced = (model(src, tgt_in).argmax(-1) == tgt_out).float().mean().item()
    free = (model.generate(src, length + 1) == tgt_out).float().mean().item()
    return forced, free


def main():
    torch.set_num_threads(6)
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    for attention in (False, True):
        model = train(attention, steps)
        n = sum(p.numel() for p in model.parameters())
        accs = "  ".join(f"长{L}={exact_match(model, L):.2f}" for L in (4, 8, 12, 16))
        forced, free = teacher_forced_vs_free(model, 12)
        print(f"{'有注意力' if attention else '无注意力'} 参数 {n:6d}  整句全对 {accs}  "
              f"长12逐词：给真实前缀 {forced:.3f} / 用自己生成的前缀 {free:.3f}")


if __name__ == "__main__":
    main()
