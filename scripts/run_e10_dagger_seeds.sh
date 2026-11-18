#!/usr/bin/env bash
# DAgger com as seeds restantes (a 97 já existe), avaliado como o BC e agregado contra BC e E8.
# Local apenas: nunca faz push nem mexe no GitHub. Só imprime DAGGER_SEEDS_OK se tudo terminar com sucesso.
set -u
COMPOSE=${COMPOSE:-"docker compose"}
OUT=results/e10/bc_seeds
mkdir -p logs
ok=1
for seed in 211 307 401 503; do
  if [ -f runs/e10/dagger_seed${seed}/dagger_summary.json ]; then echo "DAgger $seed ja existe"; continue; fi
  $COMPOSE run --rm -T gfootball python -m scripts.dagger_e10 --out runs/e10/dagger_seed${seed} --seed $seed \
    --demo-offset $((seed * 1000000)) > logs/e10_dagger_seed${seed}.log 2>&1
  if [ $? -eq 0 ] && [ -f runs/e10/dagger_seed${seed}/dagger_summary.json ]; then echo "DAgger $seed OK"; else echo "DAgger $seed FALHOU"; ok=0; fi
done
[ $ok -eq 1 ] || { echo DAGGER_SEEDS_FAILED; exit 1; }
ARGS="--candidate scripted=scripted --candidate e8_argmax=ckpt:runs/e10/control_seed97/milestones/checkpoint_gs0.pt:argmax --candidate e8_sample=ckpt:runs/e10/control_seed97/milestones/checkpoint_gs0.pt:sample"
for s in 97 211 307 401 503; do for m in argmax sample; do
  ARGS="$ARGS --candidate bc_s${s}_${m}=ckpt:runs/e10/bc_seed${s}/checkpoint_gs0.pt:$m --candidate dagger_s${s}_${m}=ckpt:runs/e10/dagger_seed${s}/iter4/checkpoint_gs0.pt:$m"
done; done
$COMPOSE run --rm -T gfootball python -m scripts.eval_e10_agents --out $OUT/eval --workers 5 --exercise-episodes 20 --full-games 24 $ARGS > logs/e10_dagger_seeds_eval.log 2>&1 \
  || { echo EVAL_FAILED; exit 1; }
$COMPOSE run --rm -T gfootball python -m scripts.aggregate_dagger $OUT > logs/e10_dagger_seeds_aggregate.log 2>&1 \
  || { echo AGGREGATE_FAILED; exit 1; }
echo DAGGER_SEEDS_OK
