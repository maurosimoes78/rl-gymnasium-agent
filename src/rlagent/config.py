"""Experiment configuration: a typed, validated view of a YAML file."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Set by the pipeline itself; letting the YAML pass them again would clash.
RESERVED_HYPERPARAMS = frozenset({"env", "policy", "seed", "verbose"})


class ConfigError(ValueError):
    """Raised when an experiment file is missing fields or holds invalid values."""


@dataclass(frozen=True)
class WrapperSpec:
    """One environment wrapper, resolved by name through the wrapper registry."""

    name: str
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EnvConfig:
    id: str
    n_envs: int = 1
    wrappers: tuple[WrapperSpec, ...] = ()


@dataclass(frozen=True)
class EvalConfig:
    episodes: int = 10
    deterministic: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    algo: str
    env: EnvConfig
    total_timesteps: int
    seed: int = 0
    hyperparams: dict[str, Any] = field(default_factory=dict)
    eval: EvalConfig = field(default_factory=EvalConfig)
    output_dir: str = "runs"

    @property
    def run_dir(self) -> Path:
        """One directory per experiment and seed, so seeds never overwrite each other."""
        return Path(self.output_dir) / self.name / f"seed_{self.seed}"


def _require(mapping: dict[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"missing required field '{where}{key}'")
    return mapping[key]


def _positive_int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"'{where}' must be a positive integer, got {value!r}")
    return value


def _parse_wrappers(raw: Any) -> tuple[WrapperSpec, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ConfigError("'env.wrappers' must be a list")
    specs = []
    for item in raw:
        if isinstance(item, str):
            specs.append(WrapperSpec(name=item))
        elif isinstance(item, dict) and "name" in item:
            specs.append(WrapperSpec(name=item["name"], kwargs=dict(item.get("kwargs") or {})))
        else:
            raise ConfigError(f"invalid wrapper entry: {item!r}")
    return tuple(specs)


def parse_config(data: dict[str, Any]) -> ExperimentConfig:
    """Build an ExperimentConfig from an already-loaded mapping."""
    if not isinstance(data, dict):
        raise ConfigError("experiment file must contain a mapping at the top level")

    env_raw = _require(data, "env", "")
    if isinstance(env_raw, str):
        env_raw = {"id": env_raw}
    env = EnvConfig(
        id=_require(env_raw, "id", "env."),
        n_envs=_positive_int(env_raw.get("n_envs", 1), "env.n_envs"),
        wrappers=_parse_wrappers(env_raw.get("wrappers")),
    )

    eval_raw = data.get("eval") or {}
    evaluation = EvalConfig(
        episodes=_positive_int(eval_raw.get("episodes", 10), "eval.episodes"),
        deterministic=bool(eval_raw.get("deterministic", True)),
    )

    hyperparams = data.get("hyperparams") or {}
    if not isinstance(hyperparams, dict):
        raise ConfigError("'hyperparams' must be a mapping")
    reserved = RESERVED_HYPERPARAMS.intersection(hyperparams)
    if reserved:
        raise ConfigError(f"'hyperparams' cannot set {sorted(reserved)}; use the top-level fields")

    seed = data.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ConfigError(f"'seed' must be a non-negative integer, got {seed!r}")

    return ExperimentConfig(
        name=str(_require(data, "name", "")),
        algo=str(_require(data, "algo", "")).lower(),
        env=env,
        total_timesteps=_positive_int(_require(data, "total_timesteps", ""), "total_timesteps"),
        seed=seed,
        hyperparams=dict(hyperparams),
        eval=evaluation,
        output_dir=str(data.get("output_dir", "runs")),
    )


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    """Read a YAML experiment file; non-None top-level ``overrides`` replace file values."""
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if overrides:
        data = {**data, **{k: v for k, v in overrides.items() if v is not None}}
    return parse_config(data)
