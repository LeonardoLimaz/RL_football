# Antecipar o apoio durante uma disputa por bola solta

O [diagnóstico do apoio diagonal](diagnostico-linhas-apoio-diagonal.md) mostrou que, contra o template, 509 de 552 posses com apoio já tinham pressão no primeiro passo elegível. Testamos iniciar a corrida de um companheiro durante a disputa pela bola. Os dois desfechos principais são a presença de alguém à frente no instante da recuperação e os gols sofridos por partida.

## Comparação

Três variantes da política congelada de ataque (semente de treino 167, época 16) controlam quatro jogadores de linha em 5×5. A política original usa apenas a rede. O controle com apoio após a recuperação usa a regra do estudo anterior. A variante antecipada usa essa mesma regra após a recuperação e acrescenta um comando de movimento durante a disputa. O goleiro continua a cargo do simulador.

Para antecipar a corrida, a bola deve estar solta em jogo corrido antes de x = 0,70, a última posse confirmada deve ser adversária e ambos os times precisam ter um jogador a até 0,15 da bola. O jogador controlado mais próximo continua disputando a bola com a ação escolhida pela rede. A regra pode mover um único outro jogador para a diagonal à frente desse provável recuperador, respeitando a lateral e a estimativa de impedimento. Durante a posse adversária confirmada não há intervenção. Quando o nosso time ganha a bola, as duas variantes de apoio passam a usar a mesma regra com o portador real. A ação do portador é conferida contra a rede a cada passo.

**Recuperação** é o primeiro controle confirmado de um jogador nosso após a última posse confirmada do adversário, em jogo corrido e antes de x = 0,70. Inclui roubadas diretas e bolas soltas que não atenderam ao gatilho de antecipação. Medimos a posição **antes** de executar a ação daquele passo. Um companheiro de linha ativo precisa estar pelo menos 0,05 à frente do portador em x. Também registramos a linha livre com o filtro estrito do estudo anterior e a posição do corredor designado nas recuperações em que a disputa permitiu escolher um. Nos controles, essa designação é calculada apenas para medição durante a bola solta.

**Gols sofridos** vêm do placar final e abrangem todos os gols adversários, inclusive lances sem disputa elegível. A comparação principal é antecipado menos após a recuperação. Para gols sofridos, uma diferença positiva representa piora defensiva. A comparação inclui 12 novas sementes de jogo (17.800.000 a 17.800.011), os dois lados, os adversários template e regras v2 e as três variantes. São 24 jogos por combinação. Os intervalos de 95% usam 20.000 reamostragens das sementes, mantendo ambos os lados e todas as variantes pareados. As taxas de posicionamento ponderam igualmente cada recuperação e as médias de gols ponderam igualmente cada jogo.

## Resultados

Foram verificadas 144 partidas completas e 1.919 recuperações elegíveis. Cada linha representa 24 jogos. O score conta um ponto por vitória e meio por empate.

| Adversário | Apoio | Recuperações com companheiro à frente | Gols marcados | Gols sofridos | Sofridos por jogo | V–E–D | Score |
|---|---|---:|---:|---:|---:|---:|---:|
| Template | Política original | 101/455 (22,2%) | 56 | 100 | 4,17 | 1–7–16 | 18,75% |
| Template | Após recuperar | 160/470 (34,0%) | 43 | 92 | 3,83 | 2–2–20 | 12,50% |
| Template | Antecipado | 185/397 (46,6%) | 43 | 104 | 4,33 | 2–2–20 | 12,50% |
| Regras v2 | Política original | 38/200 (19,0%) | 24 | 33 | 1,38 | 6–7–11 | 39,58% |
| Regras v2 | Após recuperar | 67/206 (32,5%) | 27 | 35 | 1,46 | 7–5–12 | 39,58% |
| Regras v2 | Antecipado | 89/191 (46,6%) | 14 | 25 | 1,04 | 7–7–10 | 43,75% |

A antecipação aumentou a taxa de companheiro à frente em 12,56 pontos percentuais contra o template (IC 95% de +5,99 a +19,92) e 14,07 contra o v2 (IC de +5,51 a +21,90). Houve menos recuperações elegíveis com a regra antecipada, mas a contagem absoluta de recuperações com companheiro à frente também subiu nos dois confrontos. Nas disputas que permitiram designar um corredor e acabaram em recuperação elegível, o próprio corredor estava à frente em 84 de 123 casos contra o template e 53 de 81 contra o v2. No controle após recuperar, o companheiro correspondente estava à frente em 49 de 125 e 28 de 76.

O efeito nos gols sofridos por partida foi de +0,50 contra o template (IC de −0,54 a +1,50) e −0,42 contra o v2 (IC de −1,17 a +0,29). Nos dois adversários somados, a antecipação sofreu 129 gols em 48 jogos frente a 127 em 48 do controle após recuperar. A soma esconde os sentidos opostos nos dois estilos. Esses placares não permitem atribuir um gol específico à saída do corredor.

No instante da recuperação, só 2 de 397 recuperações com antecipação contra o template e 3 de 191 contra o v2 tinham linha de passe livre pelo filtro estrito. O portador pediu zero passes em todas as variantes. Contra o template, antecipar preservou os 43 gols marcados. Contra o v2, reduziu os gols marcados de 27 para 14. O ganho de posicionamento justifica manter a hipótese em estudo. O desempenho em partida e a incerteza defensiva justificam manter o candidato de torneio vigente. [Gráfico dos efeitos pareados](../reports/apoio-antecipado/efeito.png) · [Resumo numérico](../reports/apoio-antecipado/summary.json)

## Reprodução

Depois de reproduzir o [estudo de jogadores controlados](experimento-jogadores-controlados.md), execute o comando na raiz do projeto, no ambiente de Google Research Football.

```bash
python -m scripts.study_early_support --workers 8
```

O comando salva cada partida em `runs/early-support` e recupera as concluídas ao ser repetido com o mesmo protocolo. O relatório inclui os dados por partida e por recuperação. [Protocolo](../reports/apoio-antecipado/protocol.json) · [Partidas](../reports/apoio-antecipado/games.csv) · [Recuperações](../reports/apoio-antecipado/recoveries.csv)
