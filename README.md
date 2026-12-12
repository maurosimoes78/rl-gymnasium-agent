# rl-gymnasium-agent

[![CI](https://github.com/maurosimoes78/rl-gymnasium-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/maurosimoes78/rl-gymnasium-agent/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

PPO and DQN agents for classic-control and Box2D tasks, built on
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) and
[Gymnasium](https://gymnasium.farama.org/). Every experiment is a YAML file; one CLI trains,
evaluates, plots and records it. Everything runs on a CPU.

<p align="center">
  <img src="assets/lunarlander_ppo.gif" alt="Trained PPO agent landing in LunarLander-v3" width="300">
  &nbsp;&nbsp;
  <img src="assets/cartpole_ppo.gif" alt="Trained PPO agent balancing CartPole-v1" width="300">
</p>

<p align="center"><em>Trained PPO agents, deterministic policy. Left: LunarLander-v3
(episode return 264.5). Right: CartPole-v1 (500/500 steps).</em></p>

## Results

All numbers below come from the runs in this repository's configs, seed 0, measured with
`rlagent train`. *Evaluation* is 20 episodes with the deterministic (greedy) policy, started
from reset seeds 10000-10019, kept apart from the training seeds. *Train time* is wall-clock on a desktop CPU with
one torch thread per run.

| Environment    | Algorithm | Env steps | Evaluation return (mean ± std) | Min / max     | Train time |
|----------------|-----------|----------:|-------------------------------:|---------------|-----------:|
| CartPole-v1    | PPO       |   100 000 |                    500.0 ± 0.0 | 500.0 / 500.0 |       42 s |
| CartPole-v1    | DQN       |   100 000 |                    500.0 ± 0.0 | 500.0 / 500.0 |      159 s |
| LunarLander-v3 | PPO       |   500 000 |                   222.8 ± 21.0 | 189.4 / 266.1 |      437 s |
| LunarLander-v3 | DQN       |   500 000 |                   253.0 ± 82.9 |  54.3 / 323.3 |    1 771 s |

CartPole-v1 is considered solved at an average return of 475, LunarLander-v3 at 200.

### Learning curves

Each thin line is the return of one training episode; the thick line is its rolling mean.

![CartPole-v1: PPO vs DQN](assets/cartpole_ppo_vs_dqn.png)

![LunarLander-v3: PPO vs DQN](assets/lunarlander_ppo_vs_dqn.png)

### Reading the curves

- **Training curves sit below the evaluation numbers, on purpose.** During training PPO
  samples from its stochastic policy (with an entropy bonus on LunarLander) and DQN acts
  epsilon-greedily (4% random actions on CartPole, 10% on LunarLander), so the curves measure
  exploration as well as skill. The CartPole DQN curve ends around 154 while its greedy policy
  balances the pole for the full 500 steps in all 20 evaluation episodes.
- **PPO reached the CartPole target at 67 k steps** (50-episode rolling mean of the
  training returns ≥ 475) and stayed there.
- **On LunarLander the two agents land differently.** Both clear 200 in 17 of the 20
  evaluation episodes. DQN has the higher mean (253 vs 223) and the best landings (up to 323),
  but also the worst episode (54); PPO is more consistent (std 21 vs 83, worst 189).
- **PPO is the cheaper one here.** With 16 parallel environments and no replay buffer it
  trained LunarLander in about a quarter of DQN's wall-clock time, since this DQN setting does
  one gradient step per environment step.
- **One seed only.** These are single runs; RL results vary between seeds, so the table shows
  what this code produced, not a claim about which algorithm is better in general.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

rlagent train configs/cartpole_ppo.yaml               # ~1 minute on a CPU
rlagent evaluate configs/cartpole_ppo.yaml --episodes 50
rlagent record configs/cartpole_ppo.yaml --out cartpole.gif
rlagent plot runs/cartpole_ppo/seed_0 runs/cartpole_dqn/seed_0 --target 475 --out curve.png
```

`gymnasium[box2d]` ships prebuilt Box2D wheels for Linux and Windows on Python 3.10-3.12,
so LunarLander needs no compiler. `scripts/reproduce.sh` retrains the four experiments and
regenerates every figure and GIF in `assets/`.

### Command line

| Command    | What it does |
|------------|--------------|
| `train`    | trains, saves `model.zip`, the per-episode `metrics.csv`, the resolved `config.yaml` and `eval.json` |
| `evaluate` | reloads `model.zip` and prints the evaluation as JSON |
| `record`   | renders one deterministic episode to an animated GIF |
| `plot`     | draws rolling-mean learning curves of one or more runs |

`--timesteps`, `--seed`, `--episodes` and `--output-dir` override the YAML.
`--threads` (default 1) sets the torch CPU threads: for these small MLPs one thread is the
fastest setting, and several runs in parallel scale better than one run with many threads.
Each run is written to `runs/<name>/seed_<n>/`, so different seeds never overwrite each other.
Models and logs stay out of git.

### Experiment file

```yaml
name: lunarlander_ppo
algo: ppo                 # ppo | dqn
env:
  id: LunarLander-v3
  n_envs: 16
  wrappers:               # optional, applied in order
    - name: reward_clip
      kwargs: {low: -10, high: 10}
total_timesteps: 500000
seed: 0
hyperparams:              # passed to the Stable-Baselines3 constructor
  n_steps: 1024
  batch_size: 64
  gamma: 0.999
eval:
  episodes: 20
  deterministic: true
```

The shipped hyperparameters follow the tuned values of
[rl-baselines3-zoo](https://github.com/DLR-RM/rl-baselines3-zoo). The available wrappers are
`reward_scale`, `reward_clip` and `time_limit`; they sit under the `Monitor` that records the
training curve, so curves and evaluation always use the same rewards and episode boundaries.

## Design

```
cli.py ─────────── composition root: the only place that picks concrete classes
 ├─ config.py       YAML → frozen, validated dataclasses
 ├─ algorithms.py   AlgorithmStrategy (PPO, DQN) + AlgorithmRegistry
 ├─ environments.py EnvFactory: single / vectorised envs with registered wrappers
 ├─ wrappers.py     reward wrappers + WrapperRegistry
 ├─ callbacks.py    EpisodeMetricsCallback (subject) → CSV / console observers
 ├─ pipeline.py     ExperimentPipeline.run(): obtain model → evaluate → report
 ├─ evaluation.py   seeded, deterministic evaluation
 ├─ plotting.py     rolling-mean learning curves
 └─ recording.py    GIF rendering through an evaluation step hook
```

| Pattern | Where | Why |
|---------|-------|-----|
| **Strategy** | `AlgorithmStrategy`, `PPOStrategy`, `DQNStrategy` | pipelines build and load models without knowing which algorithm they hold |
| **Factory** | `AlgorithmRegistry`, `EnvFactory`, `WrapperRegistry` | YAML names become objects in one place; a new algorithm or wrapper is one registration |
| **Observer** | `EpisodeMetricsCallback` → `CsvMetricsWriter`, `ConsoleProgress` | the trainer publishes finished episodes; sinks are added without touching it |
| **Template Method** | `ExperimentPipeline.run` with `TrainPipeline` / `EvaluatePipeline` | the step order is fixed once; subclasses only decide how the model is obtained and reported |

Dependencies point inwards: the pipelines receive their strategy, environment factory and
observers, and only `cli.py` wires them, which is also what lets the tests run the real
pipelines on 256-step budgets.

## Tests

```bash
pytest --cov=rlagent
```

45 tests, 97% line coverage, about 11 seconds on a CPU. They cover config parsing and
validation, the wrappers and their order, that training statistics see wrapped episodes, the
observer notifications, CSV and plot output, deterministic evaluation for a given seed
(stochastic too, since the global RNGs are seeded), bit-identical training for the same seed
(same curve and same policy weights), CLI overrides and argument validation, and smoke runs
of every command. CI runs ruff and the suite on Ubuntu (Python 3.10-3.12) and Windows
(Python 3.11).

## License

[MIT](LICENSE) © Mauro Simoes
