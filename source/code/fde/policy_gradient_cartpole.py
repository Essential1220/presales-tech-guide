#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""REINFORCE on a local CartPole dynamics model; CPU only, no Gymnasium needed."""
from __future__ import annotations

import argparse
import math
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class CartPoleEnv:
    """The standard CartPole equations, without rendering or external packages."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masscart + self.masspole
        self.length = 0.5
        self.polemass_length = self.masspole * self.length
        self.force_mag = 10.0
        self.tau = 0.02
        self.theta_threshold = math.radians(12)
        self.x_threshold = 2.4
        self.state = np.zeros(4, dtype=np.float64)

    def reset(self) -> np.ndarray:
        self.state = self.rng.uniform(-0.05, 0.05, size=4)
        return self.state.astype(np.float32)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, float]]:
        if action not in (0, 1):
            raise ValueError("action must be 0 or 1")
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag
        cos_theta, sin_theta = math.cos(theta), math.sin(theta)
        temp = (force + self.polemass_length * theta_dot**2 * sin_theta) / self.total_mass
        theta_acc = (self.gravity * sin_theta - cos_theta * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * cos_theta**2 / self.total_mass)
        )
        x_acc = temp - self.polemass_length * theta_acc * cos_theta / self.total_mass
        self.state = np.array(
            [
                x + self.tau * x_dot,
                x_dot + self.tau * x_acc,
                theta + self.tau * theta_dot,
                theta_dot + self.tau * theta_acc,
            ],
            dtype=np.float64,
        )
        x, _, theta, _ = self.state
        terminated = bool(
            not np.all(np.isfinite(self.state))
            or x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold
            or theta > self.theta_threshold
        )
        return self.state.astype(np.float32), 1.0, terminated, False, {}


class Policy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)


def discounted_returns(rewards: list[float], gamma: float) -> torch.Tensor:
    returns = [0.0] * len(rewards)
    running = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        running = rewards[index] + gamma * running
        returns[index] = running
    return torch.tensor(returns, dtype=torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=160)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if min(args.episodes, args.max_steps, args.threads) <= 0 or not 0 <= args.gamma < 1:
        parser.error("episodes/max-steps/threads must be positive and gamma must be in [0, 1)")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    env = CartPoleEnv(args.seed)
    policy = Policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    rewards_history: list[float] = []
    recent_losses: list[float] = []

    for episode in range(1, args.episodes + 1):
        state = env.reset()
        log_probabilities: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        rewards: list[float] = []
        for _ in range(args.max_steps):
            state_tensor = torch.from_numpy(state).unsqueeze(0)
            logits = policy(state_tensor)
            log_probabilities_all = F.log_softmax(logits, dim=-1)
            probabilities = log_probabilities_all.exp()
            distribution = torch.distributions.Categorical(probs=probabilities)
            action = distribution.sample()
            log_probabilities.append(distribution.log_prob(action))
            entropies.append(-(probabilities * log_probabilities_all).sum())
            state, reward, terminated, truncated, _ = env.step(int(action.item()))
            rewards.append(reward)
            if terminated or truncated:
                break

        returns = discounted_returns(rewards, args.gamma)
        # This sampled episode baseline and scaling can introduce estimator bias.
        advantages = returns - returns.mean()
        advantages = advantages / (advantages.std(unbiased=False) + 1e-8)
        log_probs = torch.stack(log_probabilities).squeeze(-1)
        assert log_probs.shape == advantages.shape
        entropy = torch.stack(entropies)
        # Sum over time matches the trajectory objective; gradient clipping bounds updates.
        loss = -(log_probs * advantages).sum() - 0.01 * entropy.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
        optimizer.step()
        recent_losses.append(loss.item())
        rewards_history.append(sum(rewards))
        if episode == 1 or episode % 20 == 0 or episode == args.episodes:
            window = rewards_history[-20:]
            print(
                f"episode={episode} reward={rewards_history[-1]:.0f} "
                f"mean_reward_20={sum(window) / len(window):.1f} loss={loss.item():.4f}"
            )

    if not math.isfinite(recent_losses[-1]):
        raise RuntimeError("non-finite policy loss")
    window = rewards_history[-20:]
    print(f"seed={args.seed} final_loss={sum(recent_losses[-20:]) / len(recent_losses[-20:]):.4f}")
    print(f"mean_reward_20={sum(window) / len(window):.1f} best_reward={max(rewards_history):.0f}")


if __name__ == "__main__":
    main()
