"""Render one episode of a trained agent to an animated GIF."""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
from PIL import Image
from stable_baselines3.common.base_class import BaseAlgorithm

from .environments import EnvFactory
from .evaluation import run_episode


class FrameCollector:
    """Step hook for ``run_episode`` that keeps every ``frame_skip``-th rendered frame."""

    def __init__(self, frame_skip: int = 1, scale: float = 1.0) -> None:
        if frame_skip <= 0:
            raise ValueError("frame_skip must be positive")
        if not 0 < scale <= 1:
            raise ValueError("scale must be in (0, 1]")
        self.frame_skip = frame_skip
        self.scale = scale
        self.frames: list[np.ndarray] = []

    def __call__(self, env: gym.Env, step: int) -> None:
        if step % self.frame_skip == 0:
            self.frames.append(self._resize(env.render()))

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        if self.scale == 1:
            return frame
        height, width = frame.shape[:2]
        size = (max(int(width * self.scale), 1), max(int(height * self.scale), 1))
        return np.asarray(Image.fromarray(frame).resize(size, Image.BILINEAR))


def record_gif(
    model: BaseAlgorithm,
    env_factory: EnvFactory,
    output: str | Path,
    seed: int,
    fps: int = 30,
    frame_skip: int = 1,
    scale: float = 0.5,
) -> tuple[Path, float, int]:
    """Plays one deterministic episode; returns (gif path, episode return, length)."""
    collector = FrameCollector(frame_skip, scale)
    env = env_factory.make(render_mode="rgb_array")
    try:
        total, length = run_episode(model, env, seed, deterministic=True, on_step=collector)
    finally:
        env.close()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output, collector.frames, duration=1000 / fps, loop=0)
    return output, total, length
