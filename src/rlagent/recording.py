"""Render one episode of a trained agent to an animated GIF."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from stable_baselines3.common.base_class import BaseAlgorithm

from .environments import EnvFactory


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
    env = env_factory.make(render_mode="rgb_array")
    frames: list[np.ndarray] = []
    try:
        obs, _ = env.reset(seed=seed)
        total, length, done = 0.0, 0, False
        while not done:
            if length % frame_skip == 0:
                frames.append(_downscale(env.render(), scale))
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            length += 1
            done = terminated or truncated
        frames.append(_downscale(env.render(), scale))
    finally:
        env.close()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output, frames, duration=1000 / fps, loop=0)
    return output, total, length


def _downscale(frame: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 1.0:
        return frame
    step = max(int(round(1 / scale)), 1)
    return frame[::step, ::step]
