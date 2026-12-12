from __future__ import annotations

from pathlib import Path

import pytest

from rlagent.config import ExperimentConfig, parse_config

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


@pytest.fixture
def tiny_config(tmp_path: Path):
    """Factory of small CartPole experiments that write into ``tmp_path``."""

    def build(algo: str = "ppo", **extra) -> ExperimentConfig:
        hyperparams = (
            {"n_steps": 64, "batch_size": 64, "n_epochs": 1}
            if algo == "ppo"
            else {"learning_starts": 50, "buffer_size": 1000, "train_freq": 4}
        )
        data = {
            "name": f"tiny_{algo}",
            "algo": algo,
            "env": {"id": "CartPole-v1", "n_envs": 2 if algo == "ppo" else 1},
            "total_timesteps": 256,
            "seed": 3,
            "hyperparams": hyperparams,
            "eval": {"episodes": 2},
            "output_dir": str(tmp_path / "runs"),
        }
        data.update(extra)
        return parse_config(data)

    return build
