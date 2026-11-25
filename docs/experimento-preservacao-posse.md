# Preservação do ataque no ajuste defensivo

No [piloto da troca de funções](experimento-troca-defensiva.md), a troca reduziu entradas adversárias com chute contra dois estilos. Contra o template, os gols marcados caíram de 58 para 38 no mesmo conjunto de 24 partidas. O agente treinado com a regra antiga foi escolhido como professor para situações em que a equipe tem a bola.

## Intervenção

Repetimos o treino da troca de funções desde o mesmo MAPPO inicial, com as mesmas 2.910 decisões defensivas, as mesmas observações adicionais a cada 12 passos e a mesma ordem de amostragem. A alteração é acrescentar, na função de perda, um termo de divergência KL com peso 4 que aproxima a distribuição de ações do aluno da distribuição do professor ofensivo. O termo é calculado apenas para jogadores de um time com posse confirmada e inclui os companheiros do portador. O ajuste anterior já preservava o MAPPO inicial em observações gerais. Esse objetivo e as metas defensivas permanecem presentes. O peso 4 é uma escolha de piloto, avaliada sem busca em sementes de teste.

O ator é ajustado em CUDA por 16 épocas com checkpoints locais. A decisão do agente exportado continua sendo a ação mais provável de uma única rede. A coleta de validação usa partidas separadas do treino. Nas 1.644 observações individuais com posse, a concordância com o professor passou de 1.410 para 1.489. Nas 671 observações defensivas em que os rótulos antigo e novo divergiam, a concordância com a troca caiu de 604 para 563. O verificador oficial aprovou a exportação.

## Avaliação

Comparar o novo aluno, a troca defensiva anterior e o professor da regra antiga. Cada um disputa ida e volta nas mesmas 12 sementes inéditas (17.200.000 a 17.200.011) contra o template e o agente de regras v2. Uma entrada com chute é uma sequência adversária com posse em x ≤ −0,50 seguida por contato de chute detectado. O placar é informado pelo motor. O critério é elevar os gols marcados em relação à troca anterior, sem elevar entradas com chute nem gols sofridos, por adversário. A verificação do indicador codificado de posse usa a observação bruta do motor durante as partidas.

## Reprodução

Após concluir o piloto de troca defensiva, executar da raiz do projeto:

```bash
python -m scripts.train_role_switch --preserve-possession
python -m scripts.evaluate_possession_study
python -m scripts.analyze_role_switch --possession
```

O diretório é `runs/possession-study/seed167`. O ajuste retoma pelo checkpoint da última época em `new`. A avaliação retoma por jogo gravado em `matches`. O agregado é `comparison.json`.

## Resultado em 144 partidas

| Adversário | Agente | Chutes próprios | Gols pró | Entradas adversárias com chute | Gols contra | V–E–D |
|---|---|---:|---:|---:|---:|---:|
| Template | Regra antiga | 121 | 69 | 153 | 106 | 5–3–16 |
| Template | Troca defensiva | 103 | 37 | 136 | 85 | 2–4–18 |
| Template | Troca com preservação de posse | 126 | 52 | 147 | 94 | 4–5–15 |
| Regras v2 | Regra antiga | 49 | 21 | 249 | 27 | 8–6–10 |
| Regras v2 | Troca defensiva | 71 | 24 | 200 | 32 | 8–5–11 |
| Regras v2 | Troca com preservação de posse | 66 | 25 | 232 | 52 | 4–5–15 |

A intervenção recuperou 15 dos 32 gols que separavam a troca defensiva do professor ofensivo contra o template neste banco de partidas. O time sofreu 9 gols a mais que a troca anterior. Contra o v2, ganhou um gol marcado ao custo de 20 gols sofridos. A variante falhou no critério de preservar a defesa contra ambos. As diferenças de gols marcados por jogo contra a troca foram +0,63 (intervalo bootstrap pareado de 95% de −0,13 a +1,33) contra o template e +0,04 (−0,71 a +0,79) contra o v2. Os intervalos refletem variação entre sementes de partida, para uma única semente de treino.

Os [placares por jogo](../reports/preservacao-posse-seed167/games.csv), [intervalos pareados](../reports/preservacao-posse-seed167/paired.csv) e [gráfico de comparação](../reports/preservacao-posse-seed167/paired.png) acompanham o experimento. A variante segue como registro experimental.
