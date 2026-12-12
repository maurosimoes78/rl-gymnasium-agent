"""Learning algorithms behind one small interface.

Strategy: each ``AlgorithmStrategy`` knows how to build and load one Stable-Baselines3
algorithm; the pipelines only depend on the interface.
Factory: ``AlgorithmRegistry`` turns the ``algo`` name from the YAML into a strategy.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import VecEnv

_ACTIVATIONS = {"tanh": torch.nn.Tanh, "relu": torch.nn.ReLU}


def _resolve_policy_kwargs(hyperparams: dict[str, Any]) -> dict[str, Any]:
    """YAML cannot hold a class, so ``activation_fn`` is given by name."""
    params = dict(hyperparams)
    policy_kwargs = dict(params.pop("policy_kwargs", None) or {})
    activation = policy_kwargs.get("activation_fn")
    if isinstance(activation, str):
        try:
            policy_kwargs["activation_fn"] = _ACTIVATIONS[activation.lower()]
        except KeyError as exc:
            raise ValueError(f"unknown activation_fn '{activation}'") from exc
    if policy_kwargs:
        params["policy_kwargs"] = policy_kwargs
    return params


class AlgorithmStrategy(ABC):
    """Strategy interface: build a fresh model or load a trained one."""

    name: str
    policy: str = "MlpPolicy"

    @property
    @abstractmethod
    def algorithm_class(self) -> type[BaseAlgorithm]: ...

    def build(self, env: VecEnv, hyperparams: dict[str, Any], seed: int) -> BaseAlgorithm:
        params = _resolve_policy_kwargs(hyperparams)
        params.setdefault("device", "cpu")
        return self.algorithm_class(self.policy, env, seed=seed, verbose=0, **params)

    def load(self, path: str | Path) -> BaseAlgorithm:
        return self.algorithm_class.load(str(path), device="cpu")


class PPOStrategy(AlgorithmStrategy):
    name = "ppo"

    @property
    def algorithm_class(self) -> type[BaseAlgorithm]:
        return PPO


class DQNStrategy(AlgorithmStrategy):
    name = "dqn"

    @property
    def algorithm_class(self) -> type[BaseAlgorithm]:
        return DQN


class AlgorithmRegistry:
    """Factory: resolves an algorithm name to its strategy."""

    def __init__(self, strategies: list[AlgorithmStrategy]) -> None:
        self._strategies = {strategy.name: strategy for strategy in strategies}

    def names(self) -> list[str]:
        return sorted(self._strategies)

    def get(self, name: str) -> AlgorithmStrategy:
        try:
            return self._strategies[name.lower()]
        except KeyError as exc:
            raise ValueError(f"unknown algorithm '{name}', expected one of {self.names()}") from exc


def default_algorithm_registry() -> AlgorithmRegistry:
    return AlgorithmRegistry([PPOStrategy(), DQNStrategy()])
