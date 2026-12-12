from __future__ import annotations

import gymnasium as gym
import pytest

from rlagent.config import EnvConfig, WrapperSpec
from rlagent.environments import EnvFactory
from rlagent.wrappers import RewardClip, RewardScale, default_wrapper_registry


def _first_reward(env: gym.Env) -> float:
    env.reset(seed=0)
    _, reward, *_ = env.step(env.action_space.sample())
    return float(reward)


def test_reward_scale_multiplies_reward():
    env = RewardScale(gym.make("CartPole-v1"), scale=0.25)
    assert _first_reward(env) == pytest.approx(0.25)


def test_reward_clip_bounds_reward():
    env = RewardClip(gym.make("CartPole-v1"), low=-0.5, high=0.5)
    assert _first_reward(env) == pytest.approx(0.5)


@pytest.mark.parametrize(
    "wrapper, kwargs", [(RewardScale, {"scale": 0}), (RewardClip, {"low": 1, "high": 1})]
)
def test_wrappers_reject_invalid_arguments(wrapper, kwargs):
    with pytest.raises(ValueError):
        wrapper(gym.make("CartPole-v1"), **kwargs)


def test_registry_rejects_unknown_wrapper():
    with pytest.raises(ValueError, match="unknown wrapper"):
        default_wrapper_registry().apply(gym.make("CartPole-v1"), WrapperSpec("nope"))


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


def test_vectorised_env_has_requested_copies():
    vec = EnvFactory(EnvConfig(id="CartPole-v1", n_envs=3)).make_vec(seed=0)
    try:
        assert vec.num_envs == 3
    finally:
        vec.close()
