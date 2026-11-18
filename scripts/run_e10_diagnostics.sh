#!/usr/bin/env bash
# Diagnóstico do aprendizado no exercício e10_finish (seed 97, 262.144 passos), 2 treinos por vez.
# Cada variante muda UM fator em relação ao padrão do E8 (exceto d5, que combina d1 e d2).
set -u
COMPOSE=${COMPOSE:-"docker compose"}
run() {  # nome, argumentos extras
  local name=$1; shift
  $COMPOSE run --rm -T gfootball python -m scripts.train_db5_curriculum --run "runs/e10/diag_${name}_seed97" \
    --arm finish_only --seed 97 --steps 262144 --workers 4 --device cpu --eval-every 262144 --eval-seeds 1 \
    --final-eval-seeds 1 "$@" > "logs/e10_diag_${name}.log" 2>&1
}
mkdir -p logs
run d1_lr2e-3 --lr 0.002 &
run d2_eps1e-8 --adam-eps 1e-8 &
wait
run d3_ent1e-3 --entropy-coef 0.001 &
run d4_scratch --init scratch &
wait
run d5_lr2e-3_eps1e-8 --lr 0.002 --adam-eps 1e-8
echo DIAG_DONE
