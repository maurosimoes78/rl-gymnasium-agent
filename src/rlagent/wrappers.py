"""Gymnasium wrappers and the registry that builds them from config entries."""

from __future__ import annotations

from collections.abc import Callable

import gymnasium as gym
import numpy as np

from .config import WrapperSpec


class RewardScale(gym.RewardWrapper):
    """Multiplies every reward by a constant factor."""

    def __init__(self, env: gym.Env, scale: float = 1.0) -> None:
        super().__init__(env)
        if scale <= 0:
            raise ValueError("scale must be positive")
        self.scale = float(scale)

    def reward(self, reward: float) -> float:
        return float(reward) * self.scale


class RewardClip(gym.RewardWrapper):
    """Clips every reward into ``[low, high]``."""

    def __init__(self, env: gym.Env, low: float = -1.0, high: float = 1.0) -> None:
        super().__init__(env)
        if low >= high:
            raise ValueError("low must be smaller than high")
        self.low, self.high = float(low), float(high)

    def reward(self, reward: float) -> float:
        return float(np.clip(reward, self.low, self.high))


WrapperBuilder = Callable[..., gym.Env]


class WrapperRegistry:
    """Factory: maps the names used in YAML to wrapper constructors."""

    def __init__(self) -> None:
        self._builders: dict[str, WrapperBuilder] = {}

    def register(self, name: str, builder: WrapperBuilder) -> None:
        self._builders[name] = builder

    def names(self) -> list[str]:
        return sorted(self._builders)

    def apply(self, env: gym.Env, spec: WrapperSpec) -> gym.Env:
        try:
            builder = self._builders[spec.name]
        except KeyError as exc:
            raise ValueError(
                f"unknown wrapper '{spec.name}', expected one of {self.names()}"
            ) from exc
        return builder(env, **spec.kwargs)


def default_wrapper_registry() -> WrapperRegistry:
    registry = WrapperRegistry()
    registry.register("reward_scale", RewardScale)
    registry.register("reward_clip", RewardClip)
    registry.register("time_limit", gym.wrappers.TimeLimit)
    return registry
