# E7/D6 — currículo não ensinou aproximação e produziu recuo no 5×5

Diagnóstico concluído em 30/10/2026. O E7 terminou normalmente, com checkpoints,
720 episódios de exercícios, 280 partidas da arena e 12 partidas adicionais
com observações brutas. Ambos os agentes passaram no verificador de submissão.
O resultado é negativo: **não promover o candidato do currículo**. Os pesos,
submissões e recompensas não foram alterados durante este diagnóstico.

## O que aconteceu nas partidas

| Agente / adversário | V | E | D | Gols pró–contra |
|---|---:|---:|---:|---:|
| Controle / random | 22 | 18 | 0 | 26–1 |
| Currículo / random | 1 | 2 | 37 | 4–610 |
| Controle / builtin | 0 | 4 | 36 | 0–56 |
| Currículo / builtin | 0 | 1 | 39 | 0–710 |
| Currículo / controle | 0 | 16 | 24 | 0–337 |
| Controle / E6 | 1 | 39 | 0 | 1–0 |
| Currículo / E6 | 0 | 1 | 39 | 0–636 |

São 40 partidas por linha. Contra builtin, o currículo escolheu ação 1
(esquerda relativa ao próprio time) em **116.928/120.040 passos, 97,41%**.
Não pediu nenhum chute nem passe nessas 40 partidas; também não pediu em nenhum
dos outros três grupos da arena. A regressão ocorreu nos dois lados: sofreu
372 gols à esquerda e 338 à direita contra builtin. Não é apenas um erro de
interpretação da posição do time no campo.

Nas seis partidas adicionais do currículo contra builtin (seeds 901000–901002,
ambos os lados), marcou zero e sofreu 118 gols; controle, zero e 11. O currículo
teve posse do jogador controlado em 15.710 passos e escolheu esquerda em 15.599
deles (99,29%). O deslocamento acumulado da bola com posse contínua do mesmo
jogador foi 124,342 unidades normalizadas para trás e 0,052 para frente.
Essas distâncias somam movimentos repetidos; não são metros nem avanço líquido.

Em 112 dos 118 gols sofridos, a posse imediatamente anterior estava com nosso
time; em 111 estava com o próprio jogador controlado, e em 107 desses ele emitia
esquerda. Isso é evidência de condução perigosa em direção ao próprio gol,
não uma contagem oficial de gols contra para todos esses casos.

O replay `curriculum_left_901000` mostra um caso explícito: o jogador conduz
desde o meio-campo até o próprio gol; o placar muda no passo 114 e o próprio jogo
exibe a mensagem de gol contra. A folha de quadros foi inspecionada, junto das
outras três (controle/currículo, ambos os lados, primeiros 160 passos).

[Vídeo do gol contra](../results/d6_e7_failure/replays/curriculum_left_901000.mp4)

## O objetivo do currículo não foi aprendido

Taxas na avaliação **argmax**, 20 episódios por cenário/modelo, mesmas seeds:

| Cenário | E6 inicial | Controle E7 | Currículo E7 |
|---|---:|---:|---:|
| Gol vazio próximo, antigo | 20/20 | 20/20 | 20/20 |
| Dois atacantes/gol vazio, antigo | 16/20 | 16/20 | 14/20 |
| Passe e chute com goleiro, antigo | 1/20 | 0/20 | 0/20 |
| Novo próximo | 4/20 | 4/20 | 4/20 |
| Novo intermediário | 0/20 | 0/20 | 0/20 |
| Novo distante | 0/20 | 0/20 | 0/20 |

Amostragem também deu 0/20 nos dois exercícios novos mais distantes para o
currículo. No novo próximo, deu 7/20, frente a 4/20 no E6/controle; isso não
compensa a ausência de aprendizado nas distâncias pretendidas nem a regressão
no 5×5. O avanço máximo médio com posse no distante foi 0,0135 no currículo,
contra 0,0206 no E6/controle. Não houve ganho de aproximação nessa avaliação.

Durante o treino, no exercício novo de cada fase:

| Fase | Episódios | Gols | Taxa | Passos no exercício novo |
|---|---:|---:|---:|---:|
| Próximo | 2.127 | 547 | 25,72% | 97.080 |
| Intermediário | 1.432 | 9 | 0,63% | 99.072 |
| Distante | 1.451 | 9 | 0,62% | 107.067 |

Nas fases 2 e 3, a maior parte do bônus ainda vinha dos exercícios antigos:
47,6 de 49,2 e 45,6 de 46,6, respectivamente. O currículo avançou por orçamento
fixo mesmo sem domínio da etapa anterior. A retenção de 25% dos episódios
antigos preservou o gol fácil, mas não preservou o comportamento no 5×5.
Nenhum dos braços treinou em partidas completas neste experimento.

## Verificação da política, exportação e contexto

Construímos um banco equilibrado de 64 observações: uma a cada dez passos nos
primeiros 160 passos de quatro partidas (seed 901000, ambos os agentes/lados).
Cada modelo recebe exatamente os mesmos vetores enhanced139 regenerados por
replay. Os quatro trechos têm diferença máxima zero em bola, velocidades,
posições, placar, controle, posse e modo de jogo. Não são 64 partidas independentes.

| Modelo | Escolhe esquerda por argmax | Probabilidade média de esquerda |
|---|---:|---:|
| E6 original | 0/64 | 2,52% |
| Controle E7 | 0/64 | 2,68% |
| Currículo E7 final | 43/64 (67,19%) | 14,67% |

Os modelos exportados reproduziram **64/64 ações** de cada um dos três
checkpoints nesse banco, além dos 600/600 probes dos verificadores anteriores.
A falha está presente na política; esses testes não indicam corrupção na
exportação. Nos 60 estados ainda em 0–0, o currículo já escolhe esquerda em
40/60, portanto o recuo não depende de já estar perdendo no placar.

A probabilidade média de esquerda é 14,67%, não 97%. A frequência de 97,41%
é a ação escolhida durante partidas com argmax: uma preferência relativa pode
ser repetida continuamente e conduzir a política a estados em que continua
escolhendo a mesma ação. Isso sugere investigar argmax versus amostragem para
este checkpoint; **não prova que amostrar resolveria o futebol do agente**.

Experimentos sintéticos de sensibilidade, sem rodar partidas: limitar a entrada
do relógio ao intervalo de um exercício de 400 passos aumentou a escolha de
esquerda de 43/64 para 48/64. Zerar a entrada de saldo manteve 43/64. Alterar
ambas deu 48/64. Portanto, essas duas alterações simples não corrigem a preferência
no banco. Não equivalem a uma ablação de treino nem tornam as observações
sintéticas estados válidos do simulador.

O primeiro checkpoint de produção ainda retido, passo 337.994, já escolhia
esquerda em 34/64 estados (53,13%). Os cinco checkpoints preservados pertencem
à última fase; a rotação apagou os anteriores. **Não podemos determinar a fase
exata em que começou a regressão**, nem selecionar retroativamente um checkpoint
da primeira fase. Em experimentos futuros, preservar separadamente os marcos
de fase, além da rotação normal.

![Diagnóstico](../results/d6_e7_failure/diagnosis.png)

## Interpretação e próximo teste

Observado: pouco sucesso nos exercícios difíceis, nenhum ganho de aproximação
na avaliação, preservação da finalização fácil e uma nova preferência por recuar
nas observações de 5×5. O padrão é compatível com transferência ruim entre
exercícios e partida completa, agravada pela repetição determinística da ação
mais provável. O estudo não separa causalmente arquitetura, observação, entropia,
distribuição de cenários ou estado Adam como origens dessa preferência.

O desenho usado foi insuficiente: mudar a distância por tempo decorrido não
garantiu aprendizagem, e conservar exercícios antigos não garantiu futebol 5×5.
O experimento mudou distância, variação lateral e presença do goleiro nos novos
cenários como um conjunto; não atribuir todo o efeito isoladamente à distância.

Não prolongar/promover este candidato. Preservar E6 e controle E7 como referências
(controle também não marcou contra builtin). Antes de outro treino longo:

1. Comparar argmax e amostragem com os mesmos pesos do E7 em uma avaliação curta
   e pareada, registrando recuo com posse, gols contra observados e placares.
   Isso testa a participação da seleção de ações na falha, sem retreinar.
2. Para novo currículo, usar passos menores de dificuldade e critérios de
   desenvolvimento que exijam melhora observada antes de avançar. Rejeitar a
   progressão se o cenário intermediário permanecer quase sem gols.
3. Testar exposição a 5×5 durante o treino em ablação própria, com avaliações
   curtas por fase e checkpoints permanentes nos marcos. Não combinar todas
   essas mudanças numa única comparação sem controle.

Nenhum novo treino nem mudança de submissão foi iniciado por este diagnóstico.

## Limitações e reprodução

Uma seed de treino. As partidas brutas cobrem três seeds e os replays/probe,
apenas uma. Houve divergência ao tentar regenerar toda uma partida renderizada:
`control_right_901000`, passo 432, posição de adversário com erro 0,00110328.
O motivo não foi determinado. A falha original foi preservada em
`long_replay_failure.json`; o banco foi restringido, de forma explícita, aos
trechos iniciais exatamente reproduzidos. Não alegar alinhamento integral dos
replays longos. As estatísticas de partidas completas vêm dos arquivos originais
salvos, com hashes conferidos, não da continuação divergente.

Executar `python scripts/diagnose_e7_failure.py` na imagem GRF para análise,
replays e probe; `python scripts/plot_e7_failure.py` gera o gráfico. Artefatos em
`results/d6_e7_failure/`: `saved_analysis.json`, `common_observations.npz`,
`bank.json`, `policy_probe.json`, vídeos e folhas de quadros. Os resultados
completos do E7 permanecem em `results/e7_approach_seed73/`.
