"""Environment creation for training, evaluation and recording."""

from __future__ import annotations

import gymnasium as gym
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecEnv

from .config import EnvConfig
from .wrappers import WrapperRegistry, default_wrapper_registry


class EnvFactory:
    """Factory: builds single or vectorised environments from an ``EnvConfig``."""

    def __init__(self, config: EnvConfig, registry: WrapperRegistry | None = None) -> None:
        self.config = config
        self.registry = registry or default_wrapper_registry()

    def wrap(self, env: gym.Env) -> gym.Env:
        for spec in self.config.wrappers:
            env = self.registry.apply(env, spec)
        return env

    def make(self, render_mode: str | None = None) -> gym.Env:
        """A single wrapped environment; seeding is left to ``reset(seed=...)``."""
        return self.wrap(gym.make(self.config.id, render_mode=render_mode))

    def make_vec(self, seed: int) -> VecEnv:
        """``n_envs`` Monitor-wrapped copies, copy ``i`` seeded with ``seed + i``."""
        return make_vec_env(
            self.config.id,
            n_envs=self.config.n_envs,
            seed=seed,
            wrapper_class=self.wrap,
        )
