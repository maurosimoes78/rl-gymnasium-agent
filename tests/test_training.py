"""Smoke tests: a few hundred steps through the real pipelines and the CLI."""

from __future__ import annotations

import json

import pytest

from rlagent.algorithms import default_algorithm_registry
from rlagent.cli import main
from rlagent.environments import EnvFactory
from rlagent.evaluation import evaluate
from rlagent.pipeline import EVAL_FILE, METRICS_FILE, MODEL_FILE, EvaluatePipeline, TrainPipeline


def _train(config):
    pipeline = TrainPipeline(
        config,
        default_algorithm_registry().get(config.algo),
        EnvFactory(config.env),
        verbose=False,
    )
    return pipeline.run()


@pytest.mark.parametrize("algo", ["ppo", "dqn"])
def test_train_pipeline_writes_model_metrics_and_evaluation(tiny_config, algo):
    config = tiny_config(algo)
    summary = _train(config)

    for name in (MODEL_FILE, METRICS_FILE, EVAL_FILE):
        assert (config.run_dir / name).exists(), name
    assert summary["algo"] == algo
    assert summary["evaluation"]["episodes"] == 2
    assert json.loads((config.run_dir / EVAL_FILE).read_text()) == summary
    # CartPole ends every episode well before 256 steps with a random policy.
    assert len((config.run_dir / METRICS_FILE).read_text().splitlines()) > 1


def test_evaluation_is_deterministic_for_a_seed(tiny_config):
    config = tiny_config("ppo")
    _train(config)
    strategy = default_algorithm_registry().get("ppo")
    factory = EnvFactory(config.env)

    first = evaluate(strategy.load(config.run_dir / MODEL_FILE), factory.make(), 3, seed=42)
    second = evaluate(strategy.load(config.run_dir / MODEL_FILE), factory.make(), 3, seed=42)
    assert first == second
    assert len(first.rewards) == 3
    other_seed = evaluate(strategy.load(config.run_dir / MODEL_FILE), factory.make(), 3, seed=7)
    assert other_seed.episodes == 3


def test_same_seed_trains_identical_models(tiny_config, tmp_path):
    a = _train(tiny_config("ppo", output_dir=str(tmp_path / "a")))
    b = _train(tiny_config("ppo", output_dir=str(tmp_path / "b")))
    assert a["evaluation"] == b["evaluation"]


def test_evaluate_pipeline_requires_a_trained_model(tiny_config):
    config = tiny_config("ppo")
    pipeline = EvaluatePipeline(
        config, default_algorithm_registry().get("ppo"), EnvFactory(config.env)
    )
    with pytest.raises(FileNotFoundError, match="rlagent train"):
        pipeline.run()


def test_cli_train_evaluate_record_and_plot(tmp_path, capsys):
    config = tmp_path / "exp.yaml"
    config.write_text(
        "name: cli\nalgo: ppo\nenv: {id: CartPole-v1, n_envs: 2}\ntotal_timesteps: 128\n"
        "hyperparams: {n_steps: 64, batch_size: 64, n_epochs: 1}\neval: {episodes: 1}\n"
    )
    out = str(tmp_path / "runs")
    assert main(["train", str(config), "--output-dir", out, "--quiet"]) == 0
    assert main(["evaluate", str(config), "--output-dir", out, "--episodes", "2"]) == 0
    printed = capsys.readouterr().out
    assert '"episodes": 2' in printed

    gif = tmp_path / "episode.gif"
    assert (
        main(["record", str(config), "--output-dir", out, "--out", str(gif), "--frame-skip", "4"])
        == 0
    )
    assert gif.stat().st_size > 0

    png = tmp_path / "curve.png"
    assert main(["plot", str(tmp_path / "runs" / "cli"), "--out", str(png)]) == 0
    assert png.stat().st_size > 0
