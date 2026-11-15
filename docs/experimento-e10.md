# E10 — currículo ofensivo (Frente A) contra treino direto

Protocolo fixado **antes** de qualquer treino comparativo. Hipótese (issue #2):
aumentar gradualmente a dificuldade, preservando exposição ao jogo completo,
supera a aprendizagem ofensiva limitada do E8. Motivação: D7 achou 421
oportunidades de chute sem nenhum comando de chute; RIGHT em 95,9% das decisões.

## Desenho

Duas continuações pareadas do **mesmo checkpoint E8**
(`runs/e8_db5_seed83/milestones/checkpoint_gs5242880.pt`, pesos, Adam e PopArt),
como no E9. Controlados nos dois braços: algoritmo (IPPO compartilhado), rede,
observação `basic_5`, hiperparâmetros, recompensa `5 × scoring`, população
congelada de adversários do E9 (builtin 0,5; E6 0,25; 4 snapshots do E8),
orçamento de passos, seeds de treino e avaliação. **Não há bônus por comando
nem por posição**; só o gol conta. Entropia constante 0,01.

| | Controle (`--arm control`) | Currículo (`--arm curriculum`) |
|---|---|---|
| Episódios | só 5v5 | exercícios de fase + 5v5 |
| Passos em 5v5 | 100% | **50% dos passos do motor** (mistura determinística) |
| Adversário nos exercícios | — | builtin |

O único tratamento é a distribuição de situações iniciais. Exercícios curtos
reiniciam mais vezes: relate passos do motor e episódios, não só um deles.

## Cenários (interface 5v5: 4 jogadores controlados + goleiro)

Mesma forma de time do `5_vs_5`, então encoder, máscaras e política não mudam.
Arquivos: `scripts/event_scenarios/e10_*.py` (layout em `e10_layout.py`).

| Fase | Cenário | Situação | Duração |
|---|---|---|---:|
| 0 | `e10_finish` | bola a ~0,70 do gol; só o goleiro defende (defensores parados atrás) | 300 |
| 1 | `e10_approach` | bola a ~0,35; quatro defensores ativos à frente | 400 |
| 2 | `e10_pass` | bola a ~0,15; dois marcadores sobre o portador | 500 |

Episódios terminam em gol, bola fora ou troca de posse. Posições da bola
variam por seed do motor. Fase 2 é a "passe sob pressão" do plano; **não há
critério de passe**: o sucesso do exercício é marcar.

## Regras de fase (fixas, `core/curriculum.py`)

- **Avançar:** após ≥ 40 episódios de exercício na fase, taxa de gol nos
  últimos 40 ≥ **0,60**. A última fase não avança.
- **Recuar (uma fase):**
  - `exercise_too_hard`: taxa de gol nos últimos 40 ≤ **0,20**; ou
  - `retention_drop`: saldo de gols médio nos últimos **8** jogos completos
    caiu mais de **1,0 gol** abaixo do baseline (primeiros 8 jogos completos
    do run).
- Após qualquer transição as janelas reiniciam. Cada transição vai para
  `transitions.jsonl` com passo, fases, motivo e números. O estado do
  controlador é salvo no checkpoint (teste de retomada).
- Os limiares são escolhas de orçamento, não valores ótimos demonstrados.

## Detecção de eventos e métricas

Nenhum evento premia. Para análise usa-se o contador da arena (`evaluate_match`)
e, no diagnóstico, o rastreador validado `core/football_events_v2.py`. Pedido
de passe/chute **não** é passe/chute útil: relate pedidos com posse,
oportunidades, posse avançada, e só então gols.

## Avaliação comum e decisão

- Avaliação final do `train_db5.gate`: 20 seeds × 2 lados por adversário,
  bancos independentes do de seleção; adversários builtin, random, E6, E2.
- Métrica primária: **score** (vitória 1, empate 0,5) contra **builtin**.
  Secundárias: saldo de gols, pedidos de passe/chute com posse, posse avançada.
- Agregação entre seeds: `python -m scripts.aggregate_seeds` (IQM + IC 95% por
  bootstrap sobre seeds; diferença pareada). Ver `docs/protocolo-estatistico.md`.
- **Recomendar** o currículo se: diferença pareada (currículo − controle) do
  score contra builtin ≥ **+0,05** (mesma margem da Frente C), limite inferior
  do IC95% > 0, e sem queda > 0,05 contra o E6. Caso contrário **descartar ou
  declarar inconclusivo**, conforme o IC. Resultado negativo conclui a frente.
- Com menos de 5 seeds por braço o resultado é **exploratório** e o agregador
  imprime o aviso; o relatório deve dizê-lo.

## Execução e custo

```bash
# um par (controle + currículo), seed 97
docker compose run --rm gfootball python -m scripts.train_db5_curriculum \
  --run runs/e10/control_seed97 --arm control --seed 97 --steps 262144 --device cpu
docker compose run --rm gfootball python -m scripts.train_db5_curriculum \
  --run runs/e10/curriculum_seed97 --arm curriculum --seed 97 --steps 262144 --device cpu
# várias seeds em lote
SEEDS="97 113 167 211 307" STEPS=524288 bash scripts/run_e10_seeds.sh
```

Pausa: `touch RUN/STOP`; retomada: repita o comando após remover o `STOP`.
Medido em CPU (Apple M5, 4 workers): ~370–400 passos/s no 5v5 completo.
Cada braço tem o mesmo orçamento de passos do motor; avaliação e verificador
têm custo adicional e não alimentam o PPO. Editar os arquivos hasheados
(treinador, runtime, cenários, `core/curriculum.py`) invalida a retomada de
runs já iniciados.

## Limitações declaradas

- Continuação de **um** checkpoint E8; não generaliza para treino do zero.
- Orçamento curto frente aos 5,2 M passos do E8; efeitos pequenos podem não
  aparecer. Seeds de treino limitadas pelo hardware.
- O E8 corre para a direita em 95,9% das decisões: se o exercício for resolvido
  correndo, a transferência pode não ocorrer (foi o que se viu no E3/D2).
