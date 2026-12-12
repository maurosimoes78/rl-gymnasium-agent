"""Command line interface and composition root.

This is the only module that wires concrete classes together: the algorithm
registry (Factory of Strategies), the environment factory, the metric observers
and the pipelines (Template Method). Everything else receives its collaborators.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import torch

from .algorithms import AlgorithmRegistry, default_algorithm_registry
from .callbacks import default_observers
from .config import ExperimentConfig, load_config
from .environments import EnvFactory
from .pipeline import CONFIG_FILE, METRICS_FILE, MODEL_FILE, EvaluatePipeline, TrainPipeline
from .plotting import plot_curves, read_curve
from .recording import record_gif


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text}")
    return value


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be a non-negative integer, got {text}")
    return value


def _unit_fraction(text: str) -> float:
    value = float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def _load(args: argparse.Namespace) -> ExperimentConfig:
    overrides = {
        "total_timesteps": getattr(args, "timesteps", None),
        "seed": getattr(args, "seed", None),
        "output_dir": getattr(args, "output_dir", None),
    }
    config = load_config(args.config, overrides)
    episodes = getattr(args, "episodes", None)
    if episodes is not None:
        config = dataclasses.replace(
            config, eval=dataclasses.replace(config.eval, episodes=episodes)
        )
    return config


def _print_json(data: dict) -> None:
    print(json.dumps(data, indent=2))


def cmd_train(args: argparse.Namespace, registry: AlgorithmRegistry) -> int:
    config = _load(args)
    observers = default_observers(config.run_dir / METRICS_FILE, console=not args.quiet)
    pipeline = TrainPipeline(config, registry.get(config.algo), EnvFactory(config.env), observers)
    _print_json(pipeline.run())
    return 0


def cmd_evaluate(args: argparse.Namespace, registry: AlgorithmRegistry) -> int:
    config = _load(args)
    pipeline = EvaluatePipeline(config, registry.get(config.algo), EnvFactory(config.env))
    _print_json(pipeline.run())
    return 0


def cmd_record(args: argparse.Namespace, registry: AlgorithmRegistry) -> int:
    config = _load(args)
    model = registry.get(config.algo).load(config.run_dir / MODEL_FILE)
    path, total, length = record_gif(
        model,
        EnvFactory(config.env),
        args.out,
        seed=args.episode_seed,
        fps=args.fps,
        frame_skip=args.frame_skip,
        scale=args.scale,
    )
    print(f"wrote {path} (return {total:.1f}, {length} steps)")
    return 0


def cmd_plot(args: argparse.Namespace, _: AlgorithmRegistry) -> int:
    if args.labels and len(args.labels) != len(args.runs):
        raise SystemExit("--labels needs one label per run")
    curves = []
    for i, run in enumerate(args.runs):
        run_dir = Path(run)
        label = args.labels[i] if args.labels else load_config(run_dir / CONFIG_FILE).algo.upper()
        curves.append(read_curve(run_dir / METRICS_FILE, label))
    path = plot_curves(curves, args.out, args.title, window=args.window, target=args.target)
    print(f"wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rlagent", description=__doc__.splitlines()[0])
    parser.add_argument(
        "--threads",
        type=_positive_int,
        default=1,
        help="torch CPU threads (default 1: fastest for these small MLPs)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def with_config(name: str, help_text: str) -> argparse.ArgumentParser:
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("config", help="experiment YAML file")
        cmd.add_argument("--output-dir", help="override output_dir from the file")
        cmd.add_argument("--seed", type=_non_negative_int, help="override seed")
        return cmd

    train = with_config("train", "train an agent and evaluate it")
    train.add_argument("--timesteps", type=_positive_int, help="override total_timesteps")
    train.add_argument("--episodes", type=_positive_int, help="override eval.episodes")
    train.add_argument("--quiet", action="store_true", help="no progress lines")
    train.set_defaults(handler=cmd_train)

    evaluate = with_config("evaluate", "evaluate a trained agent")
    evaluate.add_argument("--episodes", type=_positive_int, help="override eval.episodes")
    evaluate.set_defaults(handler=cmd_evaluate)

    record = with_config("record", "render one episode of a trained agent to a GIF")
    record.add_argument("--out", required=True, help="output .gif path")
    record.add_argument("--episode-seed", type=_non_negative_int, default=0)
    record.add_argument("--fps", type=_positive_int, default=30)
    record.add_argument("--frame-skip", type=_positive_int, default=1, help="keep 1 frame of N")
    record.add_argument("--scale", type=_unit_fraction, default=0.5, help="frame size factor")
    record.set_defaults(handler=cmd_record)

    plot = sub.add_parser("plot", help="plot learning curves of one or more runs")
    plot.add_argument("runs", nargs="+", help="run directories holding metrics.csv")
    plot.add_argument("--out", required=True, help="output image path")
    plot.add_argument("--labels", nargs="+", help="legend labels (default: algorithm names)")
    plot.add_argument("--title", default="Learning curve")
    plot.add_argument("--window", type=_positive_int, default=50)
    plot.add_argument("--target", type=float, help="draw the 'solved' threshold")
    plot.set_defaults(handler=cmd_plot)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch.set_num_threads(args.threads)
    return args.handler(args, default_algorithm_registry())


if __name__ == "__main__":
    sys.exit(main())
