from __future__ import annotations

import csv

import numpy as np
import pytest

from rlagent.callbacks import CsvMetricsWriter, EpisodeMetricsCallback, EpisodeRecord, RollingMean
from rlagent.plotting import plot_curves, read_curve, rolling_mean


class Recorder:
    def __init__(self):
        self.records: list[EpisodeRecord] = []
        self.closed = False

    def on_episode(self, record):
        self.records.append(record)

    def close(self):
        self.closed = True


def _fire(callback: EpisodeMetricsCallback, timestep: int, infos: list[dict]) -> None:
    callback.num_timesteps = timestep
    callback.locals = {"infos": infos}
    callback._on_step()


def test_subject_notifies_every_observer_only_on_finished_episodes():
    first, second = Recorder(), Recorder()
    callback = EpisodeMetricsCallback([first])
    callback.attach(second)
    callback._on_training_start()
    _fire(callback, 10, [{}, {"episode": {"r": 12.0, "l": 12}}])
    _fire(callback, 20, [{"episode": {"r": 3.5, "l": 4}}, {"episode": {"r": 8.0, "l": 8}}])
    callback._on_training_end()

    for observer in (first, second):
        assert [r.reward for r in observer.records] == [12.0, 3.5, 8.0]
        assert [r.episode for r in observer.records] == [1, 2, 3]
        assert [r.timestep for r in observer.records] == [10, 20, 20]
        assert observer.closed


def test_rolling_mean_observer_uses_window():
    rolling = RollingMean(window=2)
    assert rolling.value is None
    for reward in (1.0, 3.0, 5.0):
        rolling.on_episode(EpisodeRecord(0, 0, reward, 1, 0.0))
    assert rolling.value == pytest.approx(4.0)


def test_csv_writer_and_plot_roundtrip(tmp_path):
    path = tmp_path / "metrics.csv"
    writer = CsvMetricsWriter(path)
    for i in range(5):
        writer.on_episode(EpisodeRecord(10 * (i + 1), i + 1, float(i), i + 1, 0.1 * i))
    writer.close()

    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(rows) == 5 and rows[-1]["timestep"] == "50"

    curve = read_curve(path, "PPO")
    np.testing.assert_array_equal(curve.rewards, [0, 1, 2, 3, 4])
    image = plot_curves([curve], tmp_path / "curve.png", "t", window=2, target=3)
    assert image.stat().st_size > 0


def test_rolling_mean_function():
    np.testing.assert_allclose(rolling_mean(np.array([2.0, 4.0, 6.0]), 2), [2.0, 3.0, 5.0])
    with pytest.raises(ValueError):
        rolling_mean(np.array([1.0]), 0)
