"""Learning-curve plots built from the per-episode CSV files."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


@dataclass(frozen=True)
class Curve:
    label: str
    timesteps: np.ndarray
    rewards: np.ndarray


def read_curve(path: str | Path, label: str) -> Curve:
    steps, rewards = [], []
    with open(path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            steps.append(int(row["timestep"]))
            rewards.append(float(row["reward"]))
    return Curve(label, np.asarray(steps), np.asarray(rewards))


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Mean of the last ``window`` values at each index (shorter at the start)."""
    if window <= 0:
        raise ValueError("window must be positive")
    cumsum = np.cumsum(np.insert(values.astype(float), 0, 0.0))
    idx = np.arange(1, len(values) + 1)
    start = np.maximum(idx - window, 0)
    return (cumsum[idx] - cumsum[start]) / (idx - start)


def plot_curves(
    curves: Sequence[Curve],
    output: str | Path,
    title: str,
    window: int = 50,
    target: float | None = None,
) -> Path:
    """Rolling mean episode reward against environment steps, one line per curve."""
    colors = ["#2a6fdb", "#e0822b", "#3a9a5b", "#b8455f"]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    for i, curve in enumerate(curves):
        color = colors[i % len(colors)]
        ax.plot(curve.timesteps, curve.rewards, color=color, alpha=0.15, linewidth=0.6)
        ax.plot(
            curve.timesteps,
            rolling_mean(curve.rewards, window),
            color=color,
            linewidth=2,
            label=f"{curve.label} (mean of last {window} episodes)",
        )
    if target is not None:
        ax.axhline(
            target, color="#555555", linestyle="--", linewidth=1, label=f"solved ({target:g})"
        )
    ax.set_title(title)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("episode reward")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)
    return output
