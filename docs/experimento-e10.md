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

**Status: implementado** (`CurriculumConfig.v2()`, `--thresholds v2`) e usado na rodada de confirmação. A seed 97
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
- Quando esta revisão foi escrita, não havia demonstrações nem imitação; elas entraram
  depois como variante explícita (ver "Imitação" em Resultados). O rastreador de eventos
  validado é de 1 jogador; a extensão a 4 está descrita em "Detecção de eventos e métricas".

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
resultado é **exploratório**, qualquer que seja o valor. (O mínimo de 5 seeds vem do
protocolo de monitoramento, `docs/protocolo-estatistico.md`, e foi adotado aqui como
referência; a issue #2 **não** o exige: ela pede registrar seeds, incerteza e custos.) Secundárias: score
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
e o rastreador de eventos do D4/D5. Pedido de passe/chute **não** é passe/chute útil:
relate pedidos com posse, oportunidades, posse avançada, e só então gols.

**Vários jogadores controlados.** O rastreador V1 (`core/football_events.py`, congelado para
reproduzir E6/D4/D5) registra só o pedido de `before['active']`: com 4 jogadores controlados,
os pedidos dos outros três seriam ignorados. A subclasse `FootballEventTrackerTeam`
(`core/football_events_team.py`) registra também os pedidos dos demais antes de chamar o V1;
a lógica de contato, que usa a bola compartilhada, não muda. O V1 ficou **intacto**; o V2
(`core/football_events_v2.py`) **não** foi estendido nem usado. Testes: `tests/test_football_events_team.py`
(os 8 testes antigos do V1 e os do V2 continuam passando).

`scripts/measure_events_e10.py` aplica o detector a jogos 5v5 completos contra o builtin, com
definições fixadas antes de medir: **contato** = `kick_candidate`; **resultado** = `pass_completed`
e `goal_credit_candidate`; **passe com vantagem** = passe completo em que a bola avançou ≥ 0,10 em x
entre o chute e a recepção; **aproximação** = entradas com a posse na zona avançada (x ≥ 0,64 e
|y| ≤ 0,27) e passos com posse nela. Os eventos são candidatos heurísticos, como no D4.
**Validação:** de 600 gols marcados pelos agentes imitados e pelo roteirizado, 542 (90%) foram
creditados a um chute rastreado; contatos ambíguos ficaram em 0 a 0,17 por jogo. Isso sustenta o
detector para **chutes** com 4 jogadores. Para **passes**, só o agente v2 os gera (ver abaixo) e a
checagem foi de consistência (comandos, contatos e recepções coerentes), **não** a conferência caso a
caso com intervenção que o D4 fez. Repetir 6 jogos com a subclasse reproduziu exatamente os eventos
da primeira medição.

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
- Com menos de 5 seeds por braço o agregador imprime o aviso "exploratório". Esse mínimo
  é do protocolo de monitoramento, não da issue #2; o relatório deve dizer quantas seeds
  foram usadas e a incerteza, que é o que a issue pede.

## Resultados (atualizado em 17/11/2026)

Todos os números vêm de arquivos em `results/e10/` e `runs/e10/` (ignorados pelo git). Placar = vitória 1,
empate 0,5. Intervalos pareados: bootstrap sobre seeds de treino (agregador) ou sobre jogos (piloto).

### 1. Piloto, seed 97 (limiares v1, 262.144 passos por braço)
Nenhuma política treinada melhorou o E8 nem emitiu comandos de chute ou passe. O currículo ficou na
fase 0: a melhor taxa de `finish` em 40 episódios foi 0,40 (mistura original) e 0,375 (mistura corrigida),
contra 0,60 do limiar; o agente de regras faz 0,53. No braço `finish_only`, o sucesso ficou em ~0,21 do início
ao fim (0,217; 0,199; 0,207 por terços) e a entropia em ~2,4 (2,41 → 2,43). Na época, medi que os pesos do ator
mudaram 1,7% e os do crítico 21% (medição não repetida).

Score contra o builtin, 24 jogos por checkpoint (`results/e10/eval_baselines`):

| Checkpoint (262.144 passos) | argmax | amostrado |
|---|---:|---:|
| E8 (ponto de partida) | 0,375 | 0,062 |
| Controle | 0,125 | 0,229 |
| Currículo, mistura original | 0,188 | 0,208 |
| Currículo, mistura corrigida | 0,417 | 0,208 |
| `finish_only` | 0,333 | 0,104 |

Taxa de gol por exercício (argmax): todos 0,00 a 0,03 em `finish`, `approach` e `pass`. Runs: `control_seed97`,
`curriculum_seed97`, `curriculum_fixed_seed97`, `finish_only_seed97`. Uma seed e 24 jogos: diferenças de ±0,1 são ruído.

### 2. Diagnósticos do aprendizado (`finish_only`, seed 97, 262.144 passos)
Taxa de gol no último quarto: `d1` lr 0,002 → 0,212; `d2` eps 1e-8 → 0,197; `d3` entropia 0,001 → 0,204;
`d4` do zero → 0,269; `d5` lr + eps → 0,166 (linha de base 0,211). Nenhuma passou de 0,35, então a regra
fixada valeu os parâmetros do E8 (`results/e10/overnight/setup_decision.json`).

### 3. Confirmação (limiares v2, 524.288 passos por braço, a partir do E8)
Três das cinco seeds planejadas (113, 167, 211); a 307 não iniciou por causa do limite de 3,8 h. Seeds
registradas conforme a issue. Score contra o builtin, **16 jogos por seed** (8 seeds de jogo × 2 lados).
**Desvio do protocolo:** a regra fixada acima previa 24 jogos e 40 episódios por exercício; a avaliação da noite
rodou com 16 jogos (`--full-games 8`) e 30 episódios por exercício, então cada placar tem ruído maior (±0,12).
A conclusão não muda, mas o desvio fica registrado.

| Modo | Controle | Currículo | Diferença pareada (IC 95%) |
|---|---:|---:|---|
| argmax | 0,354 | 0,344 | −0,005 [−0,031, +0,000] |
| amostrado | 0,125 | 0,062 | −0,062 [−0,188, +0,062] |

Transições (`transitions.jsonl`): seed 113 avançou para `approach` após 805 episódios de `finish` e recuou
por `exercise_no_goals` depois de 115; seed 167 avançou três vezes e recuou três; seed 211 não saiu de `finish`.
Episódios de exercício por fase: `approach` 117, 359 e 0; **`pass` nenhum**. Ou seja, a partir do E8 o currículo
treinou quase só finalização. Runs: `night_{control,curriculum}_seed{113,167,211}`.
**Não cumpre a regra de decisão** (diferença ≥ +0,05 com IC acima de 0).

### 4. Imitação (variante explícita, issue #2)
**Origem e licença:** o professor é um agente de regras escrito pelo grupo (`Scripted` em
`scripts/eval_e10_agents.py`: com a bola, chuta se x ≥ 0,70, senão corre ao gol; sem a bola, vai à bola). Não há
demonstração humana, dado externo nem licença a registrar. **Não usa recompensa** e não há bônus por comando.
**Custo e exemplos:** BC (`scripts/imitate_e10.py`), por seed: 200 episódios × 4 exercícios + 16 jogos completos =
326.488 pares estado-ação (302.040 treino, 24.448 validação; 1.860 descartados por ação indisponível; chute = 1,96%
das ações), ~4 min de CPU; acerto de validação 0,967. DAgger (`scripts/dagger_e10.py`): 4 iterações (β 0,5; 0,3; 0,1;
0), conjunto final de 2.464 episódios, ~25 a 30 min de CPU por seed. Nenhum passo de RL nem de simulação de treino.

Score contra o builtin (48 jogos por agente; 5 seeds de imitação com demonstrações novas em cada uma):

| Agente | argmax | amostrado |
|---|---:|---:|
| E8 | 0,344 | 0,073 |
| Agente de regras (professor) | 0,615 | n/a |
| BC (média; faixa) | 0,606 (0,500–0,698) | 0,581 (0,521–0,646) |
| DAgger (média; faixa) | 0,656 (0,552–0,781) | 0,625 (0,531–0,677) |

- **BC − E8** (pareado): argmax **+0,268** [+0,175, +0,342]; amostrado **+0,506** [+0,464, +0,557].
  O IC do E8 é degenerado (um só checkpoint): vale para este E8.
- **DAgger − BC:** argmax +0,025 [−0,092, +0,228]; amostrado +0,059 [−0,034, +0,098] → **inconclusivo**.
- Contra `random`: BC e DAgger 1,000; E8 0,833. Contra o oponente reservado (`arena/template`, 24 jogos, só
  relato, nada foi escolhido por ele): E8 0,000; agente de regras 0,125; BC 0,188 (0,021–0,271); DAgger 0,200 (0,125–0,229).
- **PPO a partir do BC** (limiares originais do PPO, seed de treino 113, 524.288 passos): piorou o jogo completo. Controle 0,062
  (argmax) e 0,188 (amostrado); currículo 0,062 e 0,250 (16 jogos). A posse avançada caiu de ~1.300 para 20 no controle; o
  chute em si foi mantido (20 de 20 oportunidades). O currículo passou por `approach` (772 episódios) e `pass` (2.967) e
  terminou com 10% e 7% nesses exercícios (30 episódios), contra ~27% do agente de regras.

### 5. Diagnóstico do crítico (`scripts/diagnose_critic.py`, 8 jogos, 96 mil estados)
O crítico da imitação (treinado só com retornos de exercício) teve variância explicada **−0,32** em jogos completos
(desvio previsto 2,38 contra 3,60 do retorno real); o crítico do E8 teve −0,05. Com o aquecimento do crítico (ator
parado nas primeiras atualizações), a variância explicada chegou a 0,5–0,8 no treino. É um indício, não prova, de que
o crítico novo atrapalhou o PPO anterior.

### 6. PPO conservador (piloto, DAgger seed 401, seed de treino 113, 393.216 passos, 24 jogos por oponente)
A = aquecimento do crítico (40 atualizações) + lr do ator 5e-5 + entropia 0,001; B = A + âncora de KL (coef. 10).
Referência: o próprio DAgger seed 401, argmax (0,583 contra o builtin; 0,229 contra o `arena/template`).

| Candidato | vs builtin | diferença pareada [IC 95%] | vs `arena/template` | diferença pareada [IC 95%] |
|---|---:|---|---:|---|
| A final, argmax | 0,625 | +0,042 [−0,208, +0,292] | 0,062 | −0,167 [−0,354, +0,021] |
| B final, argmax | 0,583 | +0,000 [−0,188, +0,208] | 0,167 | −0,062 [−0,250, +0,125] |
| A final, amostrado | 0,604 | +0,083 [−0,167, +0,333] | 0,229 | −0,042 [−0,271, +0,188] |
| B final, amostrado | 0,708 | +0,188 [−0,021, +0,396] | 0,167 | −0,104 [−0,333, +0,125] |

**Neutro:** o PPO conservador **preserva** o agente imitado (o PPO anterior o destruía), mas não o melhora; nenhuma
diferença é distinguível de zero. Seed única. Código do piloto: commit em `results/e10/pilot/code_commit.txt`.

### 7. Aproximação, finalização e passe, medidos com o detector (24 jogos por agente contra o builtin)

| Por jogo | E8 | Regras v1 | BC (média das 5) | DAgger (média das 5) |
|---|---:|---:|---:|---:|
| Gols | 0,88 | 1,75 | 1,96 | 1,96 |
| Gols creditados a chute rastreado | 0,00 | 1,67 | 1,78 | 1,76 |
| Contatos de chute | 0,0 | 3,9 | 4,5 | 4,0 |
| Comandos de chute | 0 | 38,8 | 36,2 | 33,8 |
| **Passes completos** | **0** | **0** | **0** | **0** |
| Entradas na zona avançada com a bola | 5,3 | 8,6 | 8,6 | 7,7 |
| Passos com a bola na zona avançada | 118 | 77 | 81 | 68 |

A finalização foi aprendida (o E8 marca 0,88 gols por jogo sem nenhum chute rastreado). **O passe não foi aprendido por
nenhum agente** (o professor nunca passa). Os agentes imitados entram mais vezes na zona avançada, mas ficam menos tempo nela.

### 8. Agente de regras v2 (`scripts/scripted_e10.py`): passe sob pressão, desvio e apoio
Por jogo (24 jogos): v2 faz 7,8 comandos de passe, 1,7 contatos, **1,0 passe completo, dos quais 0,83 avançam ≥ 0,10**
(v1: nenhum). Mas **não é um professor melhor**: gols 1,62 (v1: 1,75), gols sofridos 1,33 (1,58), chutes creditados 1,42 (1,67);
exercícios (30 episódios): `finish` 0,47 (0,47), `approach` 0,17 (0,27), `pass` 0,13 (0,27); score 0,500 (0,458) contra o builtin
(dentro do ruído). Pela regra fixada antes ("só imitar o v2 se for melhor"), **a imitação com o v2 não foi refeita**. As regras
não foram ajustadas olhando esses resultados (seriam os mesmos bancos de avaliação).

### 9. Vídeos de comportamento (`scripts/make_e10_videos.py`, saída em `videos/e10/`, ignorada pelo git)
Quinze clipes de exercício (E8, agente de regras e DAgger nas mesmas cinco situações, com a faixa "CHUTE") e seis de jogo completo
(1.000 passos, uma seed). O E8 não chuta em nenhuma situação; o DAgger marca em quatro das cinco e falha de forma
documentada na quinta (`finish`, seed 9100002). Resumo por clipe em `videos/e10/index.json`. As seeds são do banco de avaliação.

### 10. Exportação e curvas (checklist de entregas da issue #2)

- **Exportação compatível com `arena.check`:** `scripts/export_e10.py` reaproveita `export_policy`/`validate_export` do DB5.
  BC e DAgger (seed 97) exportados como `submissions/e10_bc_seed97` e `submissions/e10_dagger_seed97` (política = argmax do ator,
  `controlled_players=4`, 3,1 MB). Os dois passaram no **`arena.check` completo: PASS**, com 2400/2400 ações do probe reproduzidas
  e partidas completas contra random e builtin. As pastas ficam fora do git (`submissions/` é ignorada); regenerar com o comando abaixo.
- **Curvas:** `scripts/plot_e10.py` desenha, só com dados gravados, `docs/figuras/e10/curvas_curriculo.png` (vitórias em jogo completo
  durante o treino, controle × currículo, seeds 113/167/211: ambos ficam abaixo de 0,3 e sem separação clara) e
  `docs/figuras/e10/curvas_imitacao.png` (acerto e recall do chute na validação, BC por época e DAgger por iteração).
- **Testes que falharam** estão nas seções 1 a 3 e 6 (currículo sem ganho, PPO neutro) e em "Limitações declaradas".

## Conclusão (issue #2)

- **Currículo ofensivo com PPO a partir do E8: descartar.** Diferença pareada −0,005 (argmax) e −0,062 (amostrado) contra o
  treino direto, 3 seeds, sem melhora em aproximação nem em passe (quase não foram treinadas).
- **Imitação como variante: recomendar para a finalização.** Ganho de +0,27 (argmax) e +0,51 (amostrado) contra o E8 no
  score contra o builtin, com custo pequeno e sem recompensa extra. O DAgger não se distingue do BC.
- **Aproximação e passe: não resolvidos** por currículo, por PPO conservador nem por um professor com regras de passe.
- **Limite:** contra o oponente reservado o agente imitado faz ~0,2; ele supera o builtin, mas **não** é um agente competitivo
  sozinho. O valor da frente é o diagnóstico (por que o PPO não chuta) e uma inicialização útil para B e C
  (`docs/integracao-frentes.md`).

## Execução e custo

```bash
# um par (controle + currículo), seed 97
docker compose run --rm gfootball python -m scripts.train_db5_curriculum \
  --run runs/e10/control_seed97 --arm control --seed 97 --steps 262144 --device cpu
docker compose run --rm gfootball python -m scripts.train_db5_curriculum \
  --run runs/e10/curriculum_seed97 --arm curriculum --seed 97 --steps 262144 --device cpu
# várias seeds em lote
SEEDS="97 113 167 211 307" STEPS=524288 bash scripts/run_e10_seeds.sh
# imitação, DAgger, medições (ver os scripts run_e10_*.sh)
python -m scripts.imitate_e10 --out runs/e10/bc_seed97 --seed 97 --episodes 200 --full-games 16
python -m scripts.dagger_e10 --out runs/e10/dagger_seed97 --seed 97
# exportação como submissão e arena.check completo
python -m scripts.export_e10 --checkpoint runs/e10/bc_seed97/checkpoint_gs0.pt --out submissions/e10_bc_seed97 --full-matches
# figuras de curvas (dados gravados, sem simulação)
python -m scripts.plot_e10 --out results/e10/figures
python -m scripts.measure_events_e10 --out results/e10/events --games 12 --candidate e8=ckpt:...:argmax
python -m scripts.make_e10_videos --out videos/e10 --only exercises --candidate dagger=ckpt:...:argmax --exercise-seed e10_easy:9100001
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
- Imitação e piloto conservador: uma seed de treino por configuração do PPO; avaliações com 24 a 48 jogos (±0,1 por placar).
- O oponente reservado (`arena/template`) é o teste da Frente C: foi medido só para relato, e nenhuma escolha usou esse número.
- O detector de eventos com 4 jogadores foi checado por consistência e pela fração de gols creditados (90%), não por
  intervenção caso a caso; para passes só há dados do agente v2.
- Treino longo, GPU/Spark e o MAPPO dentro da liga da Frente C não foram testados.
- Nem a issue #1 ("protocolo e orçamento comuns") existe no repositório; a avaliação comum não foi fixada pela equipe.
