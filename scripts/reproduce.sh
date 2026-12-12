#!/usr/bin/env bash
# Trains the four experiments in parallel, then regenerates the figures and GIFs
# in assets/. Usage: scripts/reproduce.sh [runs-dir]
set -euo pipefail

RUNS="${1:-runs}"
SEED=0
export OMP_NUM_THREADS=1
mkdir -p "$RUNS"

pids=()
for exp in cartpole_ppo cartpole_dqn lunarlander_ppo lunarlander_dqn; do
  rlagent train "configs/${exp}.yaml" --output-dir "$RUNS" --seed "$SEED" \
    > "$RUNS/${exp}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid" || { echo "a training run failed, see $RUNS/*.log" >&2; exit 1; }
done

run() { echo "$RUNS/$1/seed_$SEED"; }

rlagent plot "$(run cartpole_ppo)" "$(run cartpole_dqn)" --target 475 --window 50 \
  --title "CartPole-v1: PPO vs DQN" --out assets/cartpole_ppo_vs_dqn.png
rlagent plot "$(run lunarlander_ppo)" "$(run lunarlander_dqn)" --target 200 --window 100 \
  --title "LunarLander-v3: PPO vs DQN" --out assets/lunarlander_ppo_vs_dqn.png

rlagent record configs/cartpole_ppo.yaml --output-dir "$RUNS" \
  --out assets/cartpole_ppo.gif --frame-skip 2 --fps 25
rlagent record configs/lunarlander_ppo.yaml --output-dir "$RUNS" \
  --out assets/lunarlander_ppo.gif --frame-skip 2 --fps 25
