from __future__ import annotations

import pytest

from rlagent.algorithms import default_algorithm_registry
from rlagent.config import ConfigError, WrapperSpec, load_config, parse_config

from .conftest import CONFIG_DIR

MINIMAL = {"name": "x", "algo": "PPO", "env": "CartPole-v1", "total_timesteps": 10}


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")), ids=lambda p: p.stem)
def test_shipped_configs_are_valid(path):
    config = load_config(path)
    assert config.name == path.stem
    assert config.algo in default_algorithm_registry().names()
    assert config.total_timesteps > 0


def test_minimal_config_gets_defaults():
    config = parse_config(MINIMAL)
    assert config.algo == "ppo"
    assert config.env.id == "CartPole-v1"
    assert config.env.n_envs == 1
    assert config.seed == 0
    assert config.eval.episodes == 10 and config.eval.deterministic
    assert config.run_dir.as_posix() == "runs/x/seed_0"


@pytest.mark.parametrize("missing", ["name", "algo", "env", "total_timesteps"])
def test_missing_required_field_is_reported(missing):
    data = {k: v for k, v in MINIMAL.items() if k != missing}
    with pytest.raises(ConfigError, match=missing):
        parse_config(data)


@pytest.mark.parametrize(
    "field, value",
    [("total_timesteps", 0), ("total_timesteps", "many"), ("seed", -1), ("seed", True)],
)
def test_invalid_values_are_rejected(field, value):
    with pytest.raises(ConfigError, match=field):
        parse_config({**MINIMAL, field: value})


def test_wrappers_accept_names_and_mappings():
    config = parse_config(
        {
            **MINIMAL,
            "env": {
                "id": "CartPole-v1",
                "wrappers": ["reward_clip", {"name": "reward_scale", "kwargs": {"scale": 0.5}}],
            },
        }
    )
    assert config.env.wrappers == (
        WrapperSpec("reward_clip"),
        WrapperSpec("reward_scale", {"scale": 0.5}),
    )


def test_overrides_replace_file_values_and_ignore_none(tmp_path):
    path = tmp_path / "exp.yaml"
    path.write_text("name: a\nalgo: dqn\nenv: CartPole-v1\ntotal_timesteps: 100\nseed: 1\n")
    config = load_config(path, {"total_timesteps": 7, "seed": None})
    assert config.total_timesteps == 7
    assert config.seed == 1


def test_unknown_algorithm_is_rejected_by_registry():
    with pytest.raises(ValueError, match="unknown algorithm"):
        default_algorithm_registry().get("a2c")


@pytest.mark.parametrize("key", ["seed", "env", "policy", "verbose"])
def test_reserved_hyperparams_are_rejected(key):
    with pytest.raises(ConfigError, match=key):
        parse_config({**MINIMAL, "hyperparams": {key: 1}})


def test_each_seed_gets_its_own_run_dir():
    assert parse_config({**MINIMAL, "seed": 1}).run_dir != parse_config(MINIMAL).run_dir
