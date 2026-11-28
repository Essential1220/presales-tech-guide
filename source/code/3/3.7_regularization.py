import torch


def inverted_dropout(values, mask, p):
    return [v * m / (1 - p) for v, m in zip(values, mask)]


def dropout_samples(seed=0, repeats=3):
    torch.manual_seed(seed)
    layer = torch.nn.Dropout(0.5).train()
    x = torch.tensor([2.0, 4.0, 6.0, 8.0])
    outputs = [layer(x).tolist() for _ in range(repeats)]
    return outputs, layer.eval()(x).tolist()


def dropout_mean(seed=1, n=1_000_000):
    torch.manual_seed(seed)
    return torch.nn.Dropout(0.5).train()(torch.ones(n)).mean().item()


def decay_without_data_gradient(opt_cls, weight_decay, steps=100, lr=0.01):
    w = torch.nn.Parameter(torch.tensor([1.0]))
    opt = opt_cls([w], lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        opt.zero_grad()
        (w * 0.0).sum().backward()
        opt.step()
    return w.item()


def main():
    print("manual mask", inverted_dropout([2, 4, 6, 8], [1, 0, 1, 0], 0.5))
    train_outputs, eval_output = dropout_samples()
    for row in train_outputs:
        print("train", row)
    print("eval", eval_output)
    print("mean of 1e6 ones", round(dropout_mean(), 4))
    for wd in (0.1, 0.01, 0.001):
        adam = decay_without_data_gradient(torch.optim.Adam, wd)
        adamw = decay_without_data_gradient(torch.optim.AdamW, wd)
        print(f"wd={wd}: Adam {adam:.4f}  AdamW {adamw:.4f}")


if __name__ == "__main__":
    main()
