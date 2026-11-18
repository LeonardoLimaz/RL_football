#!/usr/bin/env bash
# Run control and curriculum arms for several seeds, PARALLEL runs at a time.
#   SEEDS="97 113 167" STEPS=524288 PARALLEL=2 WORKERS=4 DEVICE=cpu bash scripts/run_e10_seeds.sh
# Re-running resumes unfinished runs and skips completed ones.
set -euo pipefail
SEEDS=${SEEDS:-"97 113 167"}
STEPS=${STEPS:-262144}
WORKERS=${WORKERS:-4}
DEVICE=${DEVICE:-cpu}
PARALLEL=${PARALLEL:-2}
COMPOSE=${COMPOSE:-"docker compose"}
OUT=${OUT:-runs/e10}
run() {
  local arm=$1 seed=$2
  $COMPOSE run --rm -T gfootball python -m scripts.train_db5_curriculum \
    --run "$OUT/${arm}_seed${seed}" --arm "$arm" --seed "$seed" --steps "$STEPS" \
    --workers "$WORKERS" --device "$DEVICE" > "logs/e10_${arm}_seed${seed}.log" 2>&1
}
mkdir -p logs "$OUT"
jobs_list=()
for seed in $SEEDS; do jobs_list+=("control $seed" "curriculum $seed"); done
active=0
for job in "${jobs_list[@]}"; do
  run $job &
  active=$((active + 1))
  if [ "$active" -ge "$PARALLEL" ]; then wait -n; active=$((active - 1)); fi
done
wait
