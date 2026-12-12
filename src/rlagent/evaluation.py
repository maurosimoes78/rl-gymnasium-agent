"""Deterministic, seeded policy evaluation."""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass

import gymnasium as gym
from stable_baselines3.common.base_class import BaseAlgorithm


@dataclass(frozen=True)
class EvaluationResult:
    episodes: int
    mean_reward: float
    std_reward: float
    min_reward: float
    max_reward: float
    mean_length: float
    rewards: tuple[float, ...]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["rewards"] = list(self.rewards)
        return data


def run_episode(
    model: BaseAlgorithm, env: gym.Env, seed: int, deterministic: bool = True
) -> tuple[float, int]:
    """Play one episode from ``reset(seed=seed)``; returns (return, length)."""
    obs, _ = env.reset(seed=seed)
    total, length, done = 0.0, 0, False
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        length += 1
        done = terminated or truncated
    return total, length


def evaluate(
    model: BaseAlgorithm,
    env: gym.Env,
    episodes: int,
    seed: int,
    deterministic: bool = True,
) -> EvaluationResult:
    """Episode ``i`` starts from ``reset(seed=seed + i)``, so results are reproducible."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    returns, lengths = [], []
    for i in range(episodes):
        total, length = run_episode(model, env, seed + i, deterministic)
        returns.append(total)
        lengths.append(length)
    return EvaluationResult(
        episodes=episodes,
        mean_reward=statistics.fmean(returns),
        std_reward=statistics.pstdev(returns),
        min_reward=min(returns),
        max_reward=max(returns),
        mean_length=statistics.fmean(lengths),
        rewards=tuple(returns),
    )
