"""Smoke tests: a few hundred steps through the real pipelines and the CLI."""

from __future__ import annotations

import csv
import json
from contextlib import closing

import gymnasium as gym
import numpy as np
import pytest
import yaml

from rlagent.algorithms import default_algorithm_registry
from rlagent.callbacks import default_observers
from rlagent.cli import main
from rlagent.environments import EnvFactory
from rlagent.evaluation import evaluate
from rlagent.pipeline import EVAL_FILE, METRICS_FILE, MODEL_FILE, EvaluatePipeline, TrainPipeline
from rlagent.recording import FrameCollector

CLI_CONFIG = (
    "name: cli\nalgo: ppo\nenv: {id: CartPole-v1, n_envs: 2}\ntotal_timesteps: 128\n"
    "hyperparams: {n_steps: 64, batch_size: 64, n_epochs: 1}\neval: {episodes: 1}\n"
)


def _train(config):
    pipeline = TrainPipeline(
        config,
        default_algorithm_registry().get(config.algo),
        EnvFactory(config.env),
        default_observers(config.run_dir / METRICS_FILE, console=False),
    )
    return pipeline.run()


def _curve_without_wall_time(run_dir):
    rows = csv.DictReader((run_dir / METRICS_FILE).read_text(encoding="utf-8").splitlines())
    return [(r["timestep"], r["episode"], r["reward"], r["length"]) for r in rows]


@pytest.mark.parametrize("algo", ["ppo", "dqn"])
def test_train_pipeline_writes_model_metrics_and_evaluation(tiny_config, algo):
    config = tiny_config(algo)
    summary = _train(config)

    for name in (MODEL_FILE, METRICS_FILE, EVAL_FILE):
        assert (config.run_dir / name).exists(), name
    assert summary["algo"] == algo
    assert summary["evaluation"]["episodes"] == 2
    assert json.loads((config.run_dir / EVAL_FILE).read_text()) == summary
    # A near-random CartPole policy ends many episodes within 256 steps.
    assert len(_curve_without_wall_time(config.run_dir)) > 1


def test_evaluation_is_deterministic_for_a_seed(tiny_config):
    config = tiny_config("ppo")
    _train(config)
    model = default_algorithm_registry().get("ppo").load(config.run_dir / MODEL_FILE)
    factory = EnvFactory(config.env)

    with closing(factory.make()) as env:
        first = evaluate(model, env, 3, seed=42)
        second = evaluate(model, env, 3, seed=42)
        stochastic_a = evaluate(model, env, 3, seed=5, deterministic=False)
        stochastic_b = evaluate(model, env, 3, seed=5, deterministic=False)
    assert first == second
    assert len(first.rewards) == 3
    assert stochastic_a == stochastic_b


def test_same_seed_trains_identical_models(tiny_config, tmp_path):
    a = tiny_config("ppo", output_dir=str(tmp_path / "a"))
    b = tiny_config("ppo", output_dir=str(tmp_path / "b"))
    _train(a)
    _train(b)

    assert _curve_without_wall_time(a.run_dir) == _curve_without_wall_time(b.run_dir)
    strategy = default_algorithm_registry().get("ppo")
    params_a = strategy.load(a.run_dir / MODEL_FILE).policy.state_dict()
    params_b = strategy.load(b.run_dir / MODEL_FILE).policy.state_dict()
    for key, value in params_a.items():
        np.testing.assert_array_equal(value.numpy(), params_b[key].numpy())


def test_evaluate_pipeline_requires_a_trained_model(tiny_config):
    config = tiny_config("ppo")
    pipeline = EvaluatePipeline(
        config, default_algorithm_registry().get("ppo"), EnvFactory(config.env)
    )
    with pytest.raises(FileNotFoundError, match="rlagent train"):
        pipeline.run()


def test_cli_train_evaluate_record_and_plot(tmp_path, capsys):
    config = tmp_path / "exp.yaml"
    config.write_text(CLI_CONFIG)
    out = str(tmp_path / "runs")
    assert main(["train", str(config), "--output-dir", out, "--quiet"]) == 0
    assert main(["evaluate", str(config), "--output-dir", out, "--episodes", "2"]) == 0
    assert '"episodes": 2' in capsys.readouterr().out

    gif = tmp_path / "episode.gif"
    record = ["record", str(config), "--output-dir", out, "--out", str(gif), "--frame-skip", "4"]
    assert main(record) == 0
    assert gif.stat().st_size > 0

    png = tmp_path / "curve.png"
    assert main(["plot", str(tmp_path / "runs" / "cli" / "seed_0"), "--out", str(png)]) == 0
    assert png.stat().st_size > 0


def test_cli_overrides_reach_the_run(tmp_path):
    config = tmp_path / "exp.yaml"
    config.write_text(CLI_CONFIG)
    out = tmp_path / "runs"
    args = ["train", str(config), "--output-dir", str(out), "--quiet"]
    assert main([*args, "--timesteps", "64", "--seed", "4", "--episodes", "3"]) == 0

    run_dir = out / "cli" / "seed_4"
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    summary = json.loads((run_dir / EVAL_FILE).read_text())
    assert saved["total_timesteps"] == 64 and saved["seed"] == 4
    assert summary["evaluation"]["episodes"] == 3


@pytest.mark.parametrize("extra", [["--episodes", "0"], ["--timesteps", "-5"], ["--seed", "-1"]])
def test_cli_rejects_invalid_numbers(tmp_path, extra):
    config = tmp_path / "exp.yaml"
    config.write_text(CLI_CONFIG)
    with pytest.raises(SystemExit):
        main(["train", str(config), "--output-dir", str(tmp_path), *extra])
    assert not (tmp_path / "cli").exists()


def test_frame_collector_skips_and_resizes():
    collector = FrameCollector(frame_skip=2, scale=0.5)
    with closing(gym.make("CartPole-v1", render_mode="rgb_array")) as env:
        env.reset(seed=0)
        for step in range(4):
            collector(env, step)
    assert len(collector.frames) == 2
    assert collector.frames[0].shape == (200, 300, 3)  # CartPole renders 400x600
    with pytest.raises(ValueError):
        FrameCollector(scale=0)
