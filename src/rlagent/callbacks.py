"""Training metrics as an Observer pipeline.

``EpisodeMetricsCallback`` is the subject: it is the only class that knows the
Stable-Baselines3 callback API. On every finished episode it publishes an
``EpisodeRecord`` to its observers, which decide what to do with it (write a CSV,
print progress, keep a rolling mean). Adding a sink never touches the trainer.
"""

from __future__ import annotations

import csv
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from stable_baselines3.common.callbacks import BaseCallback


@dataclass(frozen=True)
class EpisodeRecord:
    timestep: int
    episode: int
    reward: float
    length: int
    wall_time: float


class MetricsObserver(Protocol):
    """Observer interface."""

    def on_episode(self, record: EpisodeRecord) -> None: ...

    def close(self) -> None: ...


class EpisodeMetricsCallback(BaseCallback):
    """Subject: turns Monitor ``episode`` infos into ``EpisodeRecord`` events."""

    def __init__(self, observers: list[MetricsObserver] | None = None) -> None:
        super().__init__(verbose=0)
        self._observers: list[MetricsObserver] = list(observers or [])
        self._episodes = 0
        self._start = 0.0

    def attach(self, observer: MetricsObserver) -> None:
        self._observers.append(observer)

    def _on_training_start(self) -> None:
        self._start = time.perf_counter()

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            episode = info.get("episode")
            if episode is None:
                continue
            self._episodes += 1
            record = EpisodeRecord(
                timestep=self.num_timesteps,
                episode=self._episodes,
                reward=float(episode["r"]),
                length=int(episode["l"]),
                wall_time=time.perf_counter() - self._start,
            )
            for observer in self._observers:
                observer.on_episode(record)
        return True

    def _on_training_end(self) -> None:
        for observer in self._observers:
            observer.close()


class CsvMetricsWriter:
    """Observer: appends one CSV row per episode (the reward curve on disk)."""

    FIELDS = ("timestep", "episode", "reward", "length", "wall_time")

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(self.path, "w", newline="", encoding="utf-8")  # noqa: SIM115
        self._writer = csv.writer(self._handle)
        self._writer.writerow(self.FIELDS)

    def on_episode(self, record: EpisodeRecord) -> None:
        self._writer.writerow(
            [
                record.timestep,
                record.episode,
                f"{record.reward:.4f}",
                record.length,
                f"{record.wall_time:.3f}",
            ]
        )

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()


class RollingMean:
    """Observer: keeps the mean reward of the last ``window`` episodes."""

    def __init__(self, window: int = 100) -> None:
        self.window = window
        self._rewards: deque[float] = deque(maxlen=window)

    @property
    def value(self) -> float | None:
        return sum(self._rewards) / len(self._rewards) if self._rewards else None

    def on_episode(self, record: EpisodeRecord) -> None:
        self._rewards.append(record.reward)

    def close(self) -> None:
        pass


class ConsoleProgress:
    """Observer: prints a progress line every ``every`` episodes.

    It owns its ``RollingMean``, so it does not depend on the order in which the
    subject notifies its observers.
    """

    def __init__(self, every: int = 50, window: int = 100) -> None:
        self._rolling = RollingMean(window)
        self._every = every

    def on_episode(self, record: EpisodeRecord) -> None:
        self._rolling.on_episode(record)
        if record.episode % self._every == 0:
            print(
                f"step {record.timestep:>9,d} | episode {record.episode:>6,d} | "
                f"mean reward (last {self._rolling.window}) {self._rolling.value:8.2f} | "
                f"{record.wall_time:7.1f}s",
                flush=True,
            )

    def close(self) -> None:
        pass


def default_observers(metrics_path: str | Path, console: bool = True) -> list[MetricsObserver]:
    """The observers a training run uses: the CSV curve, plus console progress."""
    observers: list[MetricsObserver] = [CsvMetricsWriter(metrics_path)]
    if console:
        observers.append(ConsoleProgress())
    return observers
