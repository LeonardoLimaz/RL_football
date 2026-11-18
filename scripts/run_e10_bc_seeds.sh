#!/usr/bin/env bash
# Passo 2: BC com 5 seeds (demonstrações novas em cada uma), avaliado contra o builtin e agregado contra o E8.
# Local apenas: nunca faz push nem mexe no GitHub.
set -u
COMPOSE=${COMPOSE:-"docker compose"}
OUT=results/e10/bc_seeds
mkdir -p logs $OUT
ARGS="--candidate scripted=scripted --candidate e8_argmax=ckpt:runs/e10/control_seed97/milestones/checkpoint_gs0.pt:argmax --candidate e8_sample=ckpt:runs/e10/control_seed97/milestones/checkpoint_gs0.pt:sample"
for seed in 211 307 401 503; do
  $COMPOSE run --rm -T gfootball python -m scripts.imitate_e10 --out runs/e10/bc_seed${seed} --seed $seed \
    --demo-offset $((seed * 1000000)) --episodes 200 --full-games 16 --epochs 30 --workers 5 > logs/e10_bc_seed${seed}.log 2>&1
  echo "BC $seed done"
done
for seed in 97 211 307 401 503; do
  for mode in argmax sample; do
    ARGS="$ARGS --candidate bc_s${seed}_${mode}=ckpt:runs/e10/bc_seed${seed}/checkpoint_gs0.pt:$mode"
  done
done
$COMPOSE run --rm -T gfootball python -m scripts.eval_e10_agents --out $OUT/eval --workers 5 --exercise-episodes 20 --full-games 24 $ARGS > logs/e10_bc_seeds_eval.log 2>&1
echo EVAL_DONE
$COMPOSE run --rm -T gfootball python -m scripts.aggregate_bc $OUT > logs/e10_bc_seeds_aggregate.log 2>&1
echo BC_SEEDS_DONE
