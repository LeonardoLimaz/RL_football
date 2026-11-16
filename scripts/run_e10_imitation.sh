#!/usr/bin/env bash
# Rodada com imitação (seed 113): avalia o agente clonado, treina controle e currículo a partir dele e avalia tudo.
# Local apenas: nunca faz push nem mexe no GitHub.
set -u
COMPOSE=${COMPOSE:-"docker compose"}
BC=runs/e10/bc_seed97/checkpoint_gs0.pt
OUT=results/e10/imitation/eval
STEPS=524288
EVAL_COMMON="--out $OUT --workers 5 --exercise-episodes 30 --full-games 8"
BASE="--candidate scripted=scripted --candidate e8_argmax=ckpt:runs/e10/control_seed97/milestones/checkpoint_gs0.pt:argmax"
BCC="--candidate bc_argmax=ckpt:$BC:argmax --candidate bc_sample=ckpt:$BC:sample"
mkdir -p logs results/e10/imitation
$COMPOSE run --rm -T gfootball python -m scripts.eval_e10_agents $EVAL_COMMON $BASE $BCC > logs/e10_imit_eval_bc.log 2>&1
echo BC_EVAL_DONE
for arm in control curriculum; do
  extra=""; [ $arm = curriculum ] && extra="--thresholds v2"
  $COMPOSE run --rm -T gfootball python -m scripts.train_db5_curriculum --run runs/e10/imit_${arm}_seed113 --arm $arm --seed 113 \
    --steps $STEPS --workers 4 --device cpu --eval-every 262144 --eval-seeds 2 --final-eval-seeds 4 \
    --init bc --init-checkpoint $BC $extra > logs/e10_imit_${arm}_seed113.log 2>&1 &
done
wait
echo TRAIN_DONE
TR=""
for arm in control curriculum; do for mode in argmax sample; do
  TR="$TR --candidate imit_${arm}_${mode}=ckpt:runs/e10/imit_${arm}_seed113/milestones/checkpoint_gs${STEPS}.pt:$mode"
done; done
$COMPOSE run --rm -T gfootball python -m scripts.eval_e10_agents $EVAL_COMMON $BASE $BCC $TR > logs/e10_imit_eval_final.log 2>&1
echo IMITATION_DONE
