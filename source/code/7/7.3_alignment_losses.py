"""Tiny deterministic examples for masked SFT, Bradley-Terry, PPO-KL and DPO."""
import math

import torch
from torch.nn import functional as F


IGNORE_INDEX = -100


def logits_for_targets(target_ids, target_probabilities, vocab_size=6):
    """Construct valid logits whose softmax matches the requested target probabilities."""
    if (type(vocab_size) is not int or vocab_size < 2
            or not 0 < len(target_ids) <= vocab_size
            or len(target_ids) != len(target_probabilities)
            or any(type(target) is not int or not 0 <= target < vocab_size for target in target_ids)):
        raise ValueError("invalid target count, vocabulary or target ids")
    if len(set(target_ids)) != len(target_ids):
        raise ValueError("target ids must be distinct in this teaching construction")
    rows = []
    for target, probability in zip(target_ids, target_probabilities):
        if not 0.0 < probability < 1.0:
            raise ValueError("probabilities must lie strictly between zero and one")
        other = math.log((1.0 - probability) / (vocab_size - 1))
        row = torch.full((vocab_size,), other, dtype=torch.float64)
        row[target] = math.log(probability)
        rows.append(row)
    return torch.stack(rows)


def causal_sft_loss(logits, labels, reduction="token"):
    """Position-aligned labels; shift exactly once here, not in a second model call."""
    if logits.ndim != 3 or labels.ndim != 2 or logits.shape[:2] != labels.shape:
        raise ValueError("expected logits [batch, sequence, vocab] and matching labels")
    if logits.shape[1] < 2 or reduction not in ("token", "sample"):
        raise ValueError("need at least two positions and a token/sample reduction")
    targets = labels[:, 1:]
    valid = targets.ne(IGNORE_INDEX)
    counts = valid.sum(dim=1)
    if torch.any(counts == 0):
        raise ValueError("each sequence must contain a supervised next-token target")
    losses = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]), targets.reshape(-1),
        ignore_index=IGNORE_INDEX, reduction="none",
    ).reshape_as(targets)
    if reduction == "token":
        return losses.sum() / counts.sum()
    return (losses.sum(dim=1) / counts).mean()


def reduction_example():
    # Two answer lengths, two and one; no tokenizer or language model involved.
    first = logits_for_targets([0, 1], [math.exp(-0.2), math.exp(-0.4)])
    second = logits_for_targets([2], [math.exp(-1.0)])
    logits = torch.zeros(2, 3, 6, dtype=torch.float64)
    logits[0, :2] = first
    logits[1, :1] = second
    labels = torch.tensor([[-100, 0, 1], [-100, 2, -100]])
    return {
        "token_mean": causal_sft_loss(logits, labels, "token").item(),
        "sample_mean": causal_sft_loss(logits, labels, "sample").item(),
    }


def kl_direction_example():
    """Exact enumeration, not a Monte Carlo estimate; current p vs fixed reference q."""
    p, q = (0.8, 0.2), (0.5, 0.5)
    log_ratio = [math.log(pi / qi) for pi, qi in zip(p, q)]
    return {
        "forward": sum(pi * lr for pi, lr in zip(p, log_ratio)),
        "reverse": -sum(qi * lr for qi, lr in zip(q, log_ratio)),
        "wrong_sampling": sum(qi * lr for qi, lr in zip(q, log_ratio)),
        "nonnegative_estimator": sum(
            pi * (math.exp(-lr) + lr - 1) for pi, lr in zip(p, log_ratio)
        ),
    }


def ppo_clip_term(ratio, advantage, epsilon=0.2):
    if (not all(math.isfinite(x) for x in (ratio, advantage, epsilon))
            or ratio < 0 or not 0 <= epsilon < 1):
        raise ValueError("invalid importance ratio, advantage or clipping range")
    clipped = min(max(ratio, 1 - epsilon), 1 + epsilon)
    return min(ratio * advantage, clipped * advantage)


def group_advantages(rewards, sample_std=False, epsilon=0.0):
    """A stated group-normalization convention, not a complete GRPO trainer."""
    values = torch.tensor(rewards, dtype=torch.float64)
    if (values.ndim != 1 or values.numel() < 2 or not torch.isfinite(values).all()
            or not math.isfinite(epsilon) or epsilon < 0):
        raise ValueError("need at least two finite rewards and nonnegative epsilon")
    centered = values - values.mean()
    std = values.std(correction=1 if sample_std else 0)
    if std.item() == 0:
        return torch.zeros_like(values)
    return centered / (std + epsilon)


def masked_sft_example():
    # Three next-token prediction positions: context continuation, answer token 1, answer token 2.
    labels = torch.tensor([IGNORE_INDEX, 1, 2], dtype=torch.long)
    logits = logits_for_targets([0, 1, 2], [0.2, 0.7, 0.6])
    losses = F.cross_entropy(logits, labels, ignore_index=IGNORE_INDEX, reduction="none")
    answer_loss = losses[1:].mean()
    full_loss = F.cross_entropy(logits, torch.tensor([0, 1, 2]), reduction="mean")
    if losses[0].item() != 0.0:
        raise AssertionError("masked position should contribute zero loss")
    torch.testing.assert_close(
        losses[1:], torch.tensor([-math.log(0.7), -math.log(0.6)], dtype=torch.float64),
        rtol=1e-12, atol=1e-12,
    )
    return {
        "labels": labels.tolist(),
        "position_losses": losses.tolist(),
        "answer_loss": answer_loss.item(),
        "unmasked_loss": full_loss.item(),
    }


def sigmoid(value):
    return torch.sigmoid(torch.tensor(value, dtype=torch.float64)).item()


def bradley_terry_example():
    chosen_reward, rejected_reward = 2.0, 0.5
    difference = chosen_reward - rejected_reward
    probability = sigmoid(difference)
    loss = F.softplus(torch.tensor(-difference, dtype=torch.float64)).item()
    return {
        "difference": difference,
        "preference_probability": probability,
        "loss": loss,
        "zero_difference_probability": sigmoid(0.0),
        "zero_difference_loss": math.log(2.0),
    }


def ppo_kl_example():
    reward, beta, log_ratio = 1.2, 0.1, 0.4
    penalty = beta * log_ratio
    return {
        "reward": reward,
        "beta": beta,
        "log_ratio": log_ratio,
        "kl_penalty": penalty,
        "shaped_reward": reward - penalty,
    }


def answer_sequence_log_probs(logits, labels):
    """Standard DPO sequence SUM after causal shift, excluding -100 prompt/pad labels."""
    if logits.ndim != 3 or labels.ndim != 2 or logits.shape[:2] != labels.shape:
        raise ValueError("expected logits [batch, sequence, vocab] and matching labels")
    targets = labels[:, 1:]
    valid = targets.ne(IGNORE_INDEX)
    if logits.shape[1] < 2 or torch.any(valid.sum(dim=1) == 0):
        raise ValueError("each sequence needs a supervised answer target")
    safe_targets = targets.masked_fill(~valid, 0)
    token_log_probs = logits[:, :-1].log_softmax(-1).gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    return token_log_probs.masked_fill(~valid, 0).sum(dim=1)


def dpo_loss(beta, chosen_log_ratio, rejected_log_ratio):
    if (not all(math.isfinite(value) for value in (beta, chosen_log_ratio, rejected_log_ratio))
            or beta <= 0):
        raise ValueError("beta must be positive and log ratios must be finite")
    chosen = torch.tensor(chosen_log_ratio, dtype=torch.float64)
    rejected = torch.tensor(rejected_log_ratio, dtype=torch.float64)
    margin = beta * (chosen - rejected)
    return {
        "margin": margin.item(),
        "chosen_probability": torch.sigmoid(margin).item(),
        "loss": F.softplus(-margin).item(),
        "chosen_implicit_reward": (beta * chosen).item(),
        "rejected_implicit_reward": (beta * rejected).item(),
    }


def dpo_example():
    beta = 0.5
    # Reference sequence log probabilities: chosen=-2.0, rejected=-1.8.
    initial = dpo_loss(beta, 0.0, 0.0)
    # Updated policy sequence log probabilities: chosen=-1.2, rejected=-2.2.
    updated = dpo_loss(beta, 0.8, -0.4)
    if not (updated["chosen_probability"] > initial["chosen_probability"]
            and updated["loss"] < initial["loss"]):
        raise AssertionError("the DPO example must improve the chosen preference")
    return {"beta": beta, "initial": initial, "updated": updated}


def main():
    sft = masked_sft_example()
    print("SFT toy labels:", sft["labels"], "(-100 means ignored)")
    print("position losses:", [round(value, 6) for value in sft["position_losses"]])
    print(f"answer-only loss={sft['answer_loss']:.6f}; unmasked loss={sft['unmasked_loss']:.6f}")
    bt = bradley_terry_example()
    print(f"Bradley-Terry: rewards 2.0 and 0.5; difference={bt['difference']:.1f}; "
          f"P(chosen)={bt['preference_probability']:.6f}; loss={bt['loss']:.6f}")
    print(f"zero reward difference: P(chosen)={bt['zero_difference_probability']:.6f}; "
          f"loss={bt['zero_difference_loss']:.6f}")
    ppo = ppo_kl_example()
    print(f"PPO-KL sample: reward={ppo['reward']:.1f}; beta={ppo['beta']:.1f}; "
          f"log ratio={ppo['log_ratio']:.1f}; penalty={ppo['kl_penalty']:.2f}; "
          f"shaped reward={ppo['shaped_reward']:.2f}")
    dpo = dpo_example()
    for name, row in (("initial", dpo["initial"]), ("updated", dpo["updated"])):
        print(f"DPO {name}: margin={row['margin']:.1f}; P(chosen)={row['chosen_probability']:.6f}; "
              f"loss={row['loss']:.6f}; implicit rewards="
              f"({row['chosen_implicit_reward']:.1f}, {row['rejected_implicit_reward']:.1f})")
    reduction = reduction_example()
    print(f"Causal-shift reduction: token={reduction['token_mean']:.6f}; "
          f"sample={reduction['sample_mean']:.6f}")
    direction = kl_direction_example()
    print("Exact two-point KL:", {name: round(value, 6) for name, value in direction.items()})
    print(f"PPO clipped terms: positive A={ppo_clip_term(1.3, 2):.2f}; "
          f"negative A={ppo_clip_term(1.3, -2):.2f}")
    print("Group [1,1,0,0] population-std advantages:", group_advantages([1, 1, 0, 0]).tolist())
    print("Group sample-std advantages:", group_advantages([1, 1, 0, 0], sample_std=True).tolist())
    print("Equal-reward group advantages:", group_advantages([1, 1, 1, 1]).tolist())
    print("All values are hand-constructed teaching examples, not measured model performance.")


if __name__ == "__main__":
    main()
