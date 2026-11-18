#!/usr/bin/env bash
# Piloto do PPO conservador a partir do DAgger (seed 401), 1 seed de treino (113), duas variantes em paralelo.
#   A: aquecimento do crítico (40 atualizações), lr do ator 5e-5, entropia 0,001
#   B: A + âncora de KL (coef 10) ao ator imitado
# Referência: o próprio DAgger seed 401 (sem PPO). Local apenas: nunca faz push nem mexe no GitHub.
set -u
COMPOSE=${COMPOSE:-"docker compose"}
INIT=runs/e10/dagger_seed401/iter4/checkpoint_gs0.pt
STEPS=393216
OUT=results/e10/pilot
mkdir -p logs $OUT
git rev-parse HEAD > $OUT/code_commit.txt; git status --short >> $OUT/code_commit.txt
common="--arm control --seed 113 --steps $STEPS --workers 4 --device cpu --eval-every 196608 --eval-seeds 2 --final-eval-seeds 4 --init bc --init-checkpoint $INIT --lr 0.0005 --actor-lr 0.00005 --entropy-coef 0.001 --freeze-actor-updates 40"
$COMPOSE run --rm -T gfootball python -m scripts.train_db5_curriculum --run runs/e10/pilot_A_seed113 $common > logs/e10_pilot_A.log 2>&1 &
pa=$!
$COMPOSE run --rm -T gfootball python -m scripts.train_db5_curriculum --run runs/e10/pilot_B_seed113 $common --kl-coef 10 > logs/e10_pilot_B.log 2>&1 &
pb=$!
wait $pa; ca=$?; wait $pb; cb=$?
echo "treino A=$ca B=$cb"
{ [ $ca -eq 0 ] && [ $cb -eq 0 ]; } || { echo PILOT_TRAIN_FAILED; exit 1; }
ARGS="--candidate dagger401_argmax=ckpt:$INIT:argmax --candidate dagger401_sample=ckpt:$INIT:sample"
for v in A B; do
  m=runs/e10/pilot_${v}_seed113/milestones
  ARGS="$ARGS --candidate pilot${v}_mid_argmax=ckpt:$m/checkpoint_gs196608.pt:argmax"
  ARGS="$ARGS --candidate pilot${v}_final_argmax=ckpt:$m/checkpoint_gs${STEPS}.pt:argmax --candidate pilot${v}_final_sample=ckpt:$m/checkpoint_gs${STEPS}.pt:sample"
done
$COMPOSE run --rm -T gfootball python -m scripts.eval_e10_agents --out $OUT/eval --workers 5 --exercise-episodes 20 --full-games 12 --opponent builtin --opponent arena/template $ARGS > logs/e10_pilot_eval.log 2>&1 \
  || { echo PILOT_EVAL_FAILED; exit 1; }
echo PILOT_OK
