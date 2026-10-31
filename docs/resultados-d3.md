# D3 — seleção de ações do E4

Concluído em 29/10/2026. Protocolo: `experimento-e5.md`. Pesos E4 congelados,
SHA256 `e0677799ac006ac83a0e0352a9551bc48ac78d8f4ea810413710e8358d04aa4b`.
Ambas as exportações passaram no verificador e reproduziram 600/600 ações de
seus probes. A amostragem usa temperatura 1 e gerador de ações explícito.

160 partidas completas: dez seeds de ambiente, dois lados, random/builtin;
argmax uma vez e amostragem três vezes por combinação. Uma seed de treino.

| Adversário | Seleção | Jogos | V/E/D | Gols pró–contra | Saldo/jogo | Chutes com posse | Passes com posse |
|---|---|---:|---|---|---:|---:|---:|
| random | argmax | 20 | 7/13/0 | 13–0 | +0,65 | 0 | 0 |
| random | amostragem | 60 | 31/29/0 | 48–0 | +0,80 | 18 | 55 |
| builtin | argmax | 20 | 1/5/14 | 13–46 | −1,65 | 0 | 0 |
| builtin | amostragem | 60 | 0/10/50 | 12–120 | −1,80 | 16 | 35 |

Diferença de saldo amostragem−argmax: +0,15 contra random, IC95% exploratório
[−0,117; +0,417]; −0,15 contra builtin, IC95% [−0,767; +0,517]. Bootstrap pareado
em blocos de seed; as repetições de amostragem não são réplicas de treino.
Não há melhora geral demonstrada. Contagens são pedidos de ação, não passes
completos ou finalizações efetivas, e possuem denominadores diferentes.

Nos estados com posse visitados contra builtin, a probabilidade média de chute
foi 0,00993% no argmax e 0,01102% na amostragem. Para os três passes somados:
0,05670% e 0,06140%. Mesmo na região de finalização definida previamente,
chute teve média de 0,01202% e 0,01428%, respectivamente. O diagnóstico sugere
que simplesmente trocar argmax por amostragem não resolve a baixa preferência
aprendida por essas ações. Não identifica sozinho a causa dessa preferência.
As médias vêm de trajetórias distintas; frames correlacionados não são réplicas.

Dados e gráficos: `results/d3_e4_selection/analysis/`; cada partida em
`results/d3_e4_selection/matches.jsonl`. A instrumentação de probabilidades
acrescenta custo e não constitui benchmark de inferência.

![Resultados](../results/d3_e4_selection/analysis/comparison.png)

![Incerteza](../results/d3_e4_selection/analysis/paired_effects.png)
