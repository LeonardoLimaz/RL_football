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

## Regras de fase v1 (usadas no piloto; fixas em `core/curriculum.py`)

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

## Revisão dos limiares após o piloto (v2, registrada em 16/11/2026)

**Status: proposta registrada; o código ainda tem os valores v1.** A seed 97
passa a ser declarada **piloto de calibração**: os limiares v2 foram escolhidos
olhando seus dados e **não podem ser avaliados com ela**. As seeds de
confirmação serão outras (banco a definir, sem a 97) e os valores v2 devem
estar congelados em `CurriculumConfig` e neste arquivo antes da primeira.

**Por que revisar.** Em três treinos reais (controle, currículo v1, currículo
v2 com a mistura corrigida) o currículo ficou na fase 0 e **nenhuma transição
ocorreu**: o registro de motivos só foi exercitado em testes unitários. Dados
que motivam a mudança (40 episódios por exercício, sementes disjuntas do
treino, `results/e10/eval_baselines`):

| Agente | `finish` | `approach` | `pass` |
|---|---:|---:|---:|
| Script (corre e chuta) | 21/40 = 0,53 | 10/40 = 0,25 | 10/40 = 0,25 |
| E8, amostrando | 9/40 = 0,23 | 0/40 | 0/40 |
| E8, argmax | 0/40 | 0/40 | 0/40 |

1. **Avanço:** o limiar 0,60 fica acima até do agente com script em `finish`
   (0,53), então não é alcançável com a política atual nem com uma razoável.
2. **Recuo por dificuldade:** com taxa ≤ 0,20 em 40 episódios, o E8 (0/40 em
   `approach`) recuaria assim que entrasse na fase 1.
3. **Recuo por retenção:** o desvio-padrão do saldo por partida completa é
   **1,33 gol** (170 partidas dos 3 treinos). Com janela de 8, a diferença
   entre duas médias tem desvio de 0,67; o limiar de 1,0 gol equivale a ~1,5
   desvios e dispara por ruído. Com janela de 16, o desvio cai para 0,47 (1,0
   gol ≈ 2,1 desvios).

**Valores propostos (v2):**

| Regra | v1 | v2 proposta | Base |
|---|---|---|---|
| Avançar `finish` → `approach` | taxa ≥ 0,60 | taxa ≥ **0,40** | entre E8 amostrando (0,23) e o script (0,53) |
| Avançar `approach` → `pass` | taxa ≥ 0,60 | taxa ≥ **0,20** | abaixo do script (0,25), acima do E8 (0,00) |
| Recuo por dificuldade | taxa ≤ 0,20 em 40 | **0 gols em 80 episódios** da fase | evita recuar um E8 que parte de ~0 |
| Janela de retenção | 8 partidas | **16 partidas** | reduz o ruído (ver acima) |
| Queda de retenção | > 1,0 gol | > 1,0 gol (≈ 2,1 desvios com 16) | idem |
| Episódios mínimos / janela de exercício | 40 / 40 | 40 / 40 | sem mudança |

**Condições e riscos.**
- Janela de retenção de 16 exige ~32 partidas completas (baseline mais
  verificação), cerca de 190 mil passos com 50% em 5v5: use orçamento de pelo
  menos **524.288 passos** nas seeds de confirmação.
- Mesmo com v2, com 12 partidas por janela de exercício e 40 episódios a taxa
  tem intervalo largo (Wilson 95% em 0,40 com n = 40: ~0,26 a 0,56): as
  transições seguirão ruidosas. Isso é limitação, não correção.
- Os limiares continuam escolhas de orçamento, não valores ótimos.
- Não houve demonstrações nem imitação, e o rastreador de eventos V2 não foi
  aplicado (validado para 1 jogador; adaptá-lo a 4 seria não validado).

## Rodada de confirmação (fixada em 16/11/2026, antes dos resultados dos diagnósticos)

Objetivo: tirar o resultado do regime de uma seed. A seed 97 é piloto de
calibração e **não entra** nesta rodada.

**1. Diagnóstico do aprendizado (só `finish`, seed 97, 262.144 passos).** Cinco
treinos de `finish_only` mudando um fator do padrão E8: `d1` lr 0,002; `d2`
adam eps 1e-8; `d3` entropia 0,001; `d4` rede do zero; `d5` lr 0,002 e eps 1e-8.
(Um defeito corrigido antes: `optimizer.load_state_dict` restaurava o lr e o eps
do E8 por cima dos valores pedidos; os dois primeiros diagnósticos iniciais,
idênticos ao baseline, foram descartados e refeitos.)

**2. Regra de escolha do ajuste (fixa).** Métrica: taxa de gol de treino no
último quarto dos episódios. Linha de base do E8: 0,211. Se a melhor variante
tiver taxa ≥ **0,35**, o ajuste dela (lr, eps, entropia, inicialização) passa a
valer para os dois braços da confirmação; caso contrário valem os parâmetros do
E8. Nenhuma variante é escolhida por outro critério.

**3. Confirmação.** Controle e currículo com limiares **v2**, mesmas seeds, mesmo
ponto de partida e mesma população, em seeds **113, 167, 211, 307, 401**
(o piloto automático para de iniciar novas seeds depois de 3,8 h) com 524.288
passos por braço.

**4. Avaliação e decisão (fixas).** Checkpoint final de cada treino, argmax,
24 jogos contra o builtin (pareados por seed e lado) e 40 episódios por
exercício. Métrica primária: score contra o builtin. Diferença pareada
(currículo − controle) por seed, IQM e IC 95% por bootstrap sobre seeds
(`scripts/aggregate_seeds.py`). **Recomendar** só se a diferença for ≥ +0,05, o
limite inferior do IC for > 0 e houver ≥ 5 seeds; com menos de 5 seeds o
resultado é **exploratório**, qualquer que seja o valor. Secundárias: score
amostrando, taxa de gol por exercício, posse avançada, oportunidades e comandos
de chute. Ao fim, relatar também o resultado negativo.

## Pré-requisito da issue #1

As issues #2 a #4 citam `issues/1` como pré-requisito dos treinos comparativos,
mas ela não existe no repositório. **Suposição registrada:** é a base já
publicada (E0–E9, release `snapshot-2026-10-31`, avaliação reproduzível). O
documento de design da Frente B a descreve como "protocolo e orçamento
comuns", que ainda não foi fixado pela equipe. A confirmar com a equipe.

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
