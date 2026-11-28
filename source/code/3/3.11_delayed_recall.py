import sys

import torch
import torch.nn as nn

NUM_CODES = 8
NOISE, QUERY = NUM_CODES, NUM_CODES + 1
VOCAB = NUM_CODES + 2


def make_batch(batch, length, gen):
    y = torch.randint(0, NUM_CODES, (batch,), generator=gen)
    x = torch.full((batch, length), NOISE)
    x[:, 0] = y
    x[:, -1] = QUERY
    return x, y


class Recall(nn.Module):
    def __init__(self, kind, emb=16, hidden=32):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, emb)
        self.rnn = {"RNN": nn.RNN, "GRU": nn.GRU, "LSTM": nn.LSTM}[kind](emb, hidden, batch_first=True)
        self.head = nn.Linear(hidden, NUM_CODES)
        if kind == "LSTM":
            with torch.no_grad():
                h = hidden
                self.rnn.bias_ih_l0[h:2 * h].fill_(1.0)
                self.rnn.bias_hh_l0[h:2 * h].zero_()

    def forward(self, x, return_emb=False):
        e = self.emb(x)
        if return_emb:
            e.retain_grad()
        out, _ = self.rnn(e)
        logits = self.head(out[:, -1])
        return (logits, e) if return_emb else logits


def train(kind, steps=600, seed=0, lengths=(10, 40)):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Recall(kind)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        length = int(torch.randint(lengths[0], lengths[1] + 1, (1,), generator=gen))
        x, y = make_batch(64, length, gen)
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model


@torch.no_grad()
def accuracy(model, length, seed=123):
    gen = torch.Generator().manual_seed(seed)
    x, y = make_batch(512, length, gen)
    return (model(x).argmax(1) == y).float().mean().item()


def first_position_grad(model, length=40, seed=7):
    gen = torch.Generator().manual_seed(seed)
    x, y = make_batch(64, length, gen)
    logits, e = model(x, return_emb=True)
    nn.functional.cross_entropy(logits, y).backward()
    g = e.grad.norm(dim=-1).mean(0)
    return g[0].item(), g[-2].item()


def init_grad_ratio(kind, length=40, seed=0):
    torch.manual_seed(seed)
    g0, glast = first_position_grad(Recall(kind), length)
    return g0 / glast


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    for kind in ("RNN", "GRU", "LSTM"):
        ratio = init_grad_ratio(kind)
        model = train(kind, steps)
        n = sum(p.numel() for p in model.parameters())
        accs = " ".join(f"L{L}={accuracy(model, L):.2f}" for L in (10, 40, 80))
        print(f"{kind:4s} 参数 {n:5d}  训练前 首位/倒数第二位梯度 {ratio:.1e}  训练后 {accs}")


if __name__ == "__main__":
    main()
