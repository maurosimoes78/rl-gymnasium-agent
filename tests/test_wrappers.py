from __future__ import annotations

from contextlib import closing

import gymnasium as gym
import numpy as np
import pytest

from rlagent.config import EnvConfig, WrapperSpec
from rlagent.environments import EnvFactory
from rlagent.wrappers import RewardClip, RewardScale, default_wrapper_registry


def _first_reward(env: gym.Env) -> float:
    with closing(env):
        env.reset(seed=0)
        _, reward, *_ = env.step(env.action_space.sample())
        return float(reward)


def test_reward_scale_multiplies_reward():
    assert _first_reward(RewardScale(gym.make("CartPole-v1"), scale=0.25)) == pytest.approx(0.25)


def test_reward_clip_bounds_reward():
    env = RewardClip(gym.make("CartPole-v1"), low=-0.5, high=0.5)
    assert _first_reward(env) == pytest.approx(0.5)


@pytest.mark.parametrize(
    "wrapper, kwargs", [(RewardScale, {"scale": 0}), (RewardClip, {"low": 1, "high": 1})]
)
def test_wrappers_reject_invalid_arguments(wrapper, kwargs):
    with closing(gym.make("CartPole-v1")) as env, pytest.raises(ValueError):
        wrapper(env, **kwargs)


def test_registry_rejects_unknown_wrapper():
    with closing(gym.make("CartPole-v1")) as env, pytest.raises(ValueError, match="unknown"):
        default_wrapper_registry().apply(env, WrapperSpec("nope"))


def test_factory_applies_wrappers_in_order():
    config = EnvConfig(
        id="CartPole-v1",
        wrappers=(
            WrapperSpec("reward_scale", {"scale": 4.0}),
            WrapperSpec("reward_clip", {"low": -2.0, "high": 2.0}),
            WrapperSpec("time_limit", {"max_episode_steps": 5}),
        ),
    )
    env = EnvFactory(config).make()
    assert isinstance(env, gym.wrappers.TimeLimit)
    assert _first_reward(env) == pytest.approx(2.0)  # 1 * 4, then clipped to 2


def test_training_statistics_see_the_wrapped_episodes():
    """Monitor must sit outside the wrappers: short episodes and scaled rewards."""
    config = EnvConfig(
        id="CartPole-v1",
        n_envs=2,
        wrappers=(
            WrapperSpec("reward_scale", {"scale": 0.5}),
            WrapperSpec("time_limit", {"max_episode_steps": 5}),
        ),
    )
    episodes = []
    with closing(EnvFactory(config).make_vec(seed=0)) as vec:
        assert vec.num_envs == 2
        vec.reset()
        for _ in range(20):
            _, _, _, infos = vec.step(np.zeros(2, dtype=int))
            episodes += [info["episode"] for info in infos if "episode" in info]
    assert episodes, "Monitor reported no finished episode"
    for episode in episodes:
        assert episode["l"] <= 5
        assert episode["r"] == pytest.approx(0.5 * episode["l"])
