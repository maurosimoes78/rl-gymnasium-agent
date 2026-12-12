"""Experiment pipelines.

Template Method: ``ExperimentPipeline.run`` fixes the order of the steps
(obtain a model, evaluate it, report); subclasses only decide how the model is
obtained (trained from scratch or loaded from disk) and what the report holds.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import asdict
from pathlib import Path

import yaml
from stable_baselines3.common.base_class import BaseAlgorithm

from .algorithms import AlgorithmStrategy
from .callbacks import (
    ConsoleProgress,
    CsvMetricsWriter,
    EpisodeMetricsCallback,
    MetricsObserver,
    RollingMean,
)
from .config import ExperimentConfig
from .environments import EnvFactory
from .evaluation import EvaluationResult, evaluate

MODEL_FILE = "model.zip"
METRICS_FILE = "metrics.csv"
EVAL_FILE = "eval.json"
CONFIG_FILE = "config.yaml"


class ExperimentPipeline(ABC):
    """Template Method base class."""

    def __init__(
        self, config: ExperimentConfig, strategy: AlgorithmStrategy, env_factory: EnvFactory
    ) -> None:
        self.config = config
        self.strategy = strategy
        self.env_factory = env_factory
        self.run_dir: Path = config.run_dir

    def run(self) -> dict:
        model = self.obtain_model()
        result = self.evaluate(model)
        return self.report(result)

    @abstractmethod
    def obtain_model(self) -> BaseAlgorithm: ...

    def evaluate(self, model: BaseAlgorithm) -> EvaluationResult:
        env = self.env_factory.make()
        try:
            # Evaluation seeds are offset from the training seed so that the agent is
            # scored on episodes it did not start during training.
            return evaluate(
                model,
                env,
                episodes=self.config.eval.episodes,
                seed=self.config.seed + 10_000,
                deterministic=self.config.eval.deterministic,
            )
        finally:
            env.close()

    @abstractmethod
    def report(self, result: EvaluationResult) -> dict: ...


class TrainPipeline(ExperimentPipeline):
    """Trains a fresh model, saves it with its metrics, then evaluates it."""

    def __init__(
        self,
        config: ExperimentConfig,
        strategy: AlgorithmStrategy,
        env_factory: EnvFactory,
        extra_observers: list[MetricsObserver] | None = None,
        verbose: bool = True,
    ) -> None:
        super().__init__(config, strategy, env_factory)
        self._extra_observers = list(extra_observers or [])
        self._verbose = verbose
        self.train_seconds = 0.0

    def _observers(self) -> list[MetricsObserver]:
        rolling = RollingMean(window=100)
        observers: list[MetricsObserver] = [CsvMetricsWriter(self.run_dir / METRICS_FILE), rolling]
        if self._verbose:
            observers.append(ConsoleProgress(rolling))
        return observers + self._extra_observers

    def obtain_model(self) -> BaseAlgorithm:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with open(self.run_dir / CONFIG_FILE, "w", encoding="utf-8") as handle:
            yaml.safe_dump(_config_to_dict(self.config), handle, sort_keys=False)

        env = self.env_factory.make_vec(seed=self.config.seed)
        try:
            model = self.strategy.build(env, self.config.hyperparams, seed=self.config.seed)
            started = time.perf_counter()
            model.learn(
                total_timesteps=self.config.total_timesteps,
                callback=EpisodeMetricsCallback(self._observers()),
            )
            self.train_seconds = time.perf_counter() - started
            model.save(self.run_dir / MODEL_FILE)
        finally:
            env.close()
        return model

    def report(self, result: EvaluationResult) -> dict:
        summary = {
            "name": self.config.name,
            "algo": self.config.algo,
            "env": self.config.env.id,
            "total_timesteps": self.config.total_timesteps,
            "seed": self.config.seed,
            "train_seconds": round(self.train_seconds, 1),
            "evaluation": result.to_dict(),
        }
        with open(self.run_dir / EVAL_FILE, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        return summary


class EvaluatePipeline(ExperimentPipeline):
    """Loads a saved model and evaluates it; nothing is written to disk."""

    def obtain_model(self) -> BaseAlgorithm:
        path = self.run_dir / MODEL_FILE
        if not path.exists():
            raise FileNotFoundError(f"no trained model at {path}; run 'rlagent train' first")
        return self.strategy.load(path)

    def report(self, result: EvaluationResult) -> dict:
        return {
            "name": self.config.name,
            "env": self.config.env.id,
            "evaluation": result.to_dict(),
        }


def _config_to_dict(config: ExperimentConfig) -> dict:
    data = asdict(config)
    data["env"]["wrappers"] = [asdict(w) for w in config.env.wrappers]
    return data
