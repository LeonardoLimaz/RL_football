# Estado publicado em 31/10/2026

Este é um snapshot de pesquisa, não o agente final da disciplina. O treino E9
terminou em 31/10 às 13:32 (Brasília), com os dois braços e avaliações concluídos.
Código, parâmetros e limitações estão nos protocolos; dados brutos e checkpoints
estão na release. Os resumos abaixo também estão versionados em `reports/snapshot`.

## E8: mudança estrutural

Run `e8_db5_seed83`, 5.242.880 transições reais e quatro jogadores controlados.
Avaliação final: 40 jogos por adversário, alternando lados.

| Adversário | V | E | D | Gols pró–contra |
|---|---:|---:|---:|---:|
| builtin | 4 | 15 | 21 | 30–58 |
| random | 23 | 17 | 0 | 36–0 |
| submissions/e6_credit_seed1_credit | 4 | 36 | 0 | 4–0 |
| submissions/e2_seed1_final | 7 | 24 | 9 | 21–23 |

Fonte: [E8 final](../reports/snapshot/runs/e8_db5_seed83/evaluations/final_gs5242880/summary.json).
O protocolo e os diagnósticos mostram concentração em correr para a direita;
placar positivo não demonstra aprendizado de passes ou finalizações.

## D7 e E9

D7 encontrou 421 estados com chute permitido nas trajetórias argmax, mas nenhum
comando de chute. Amostragem produziu passes, porém não alcançou a região de
finalização nessa amostra. Quatro intervenções confirmaram influência dos passes
selecionados sobre a bola; não provaram construção de ataque útil.

E9 comparou controle com um pacote de potencial ofensivo e redução da entropia,
partindo dos mesmos pesos/Adam/PopArt do E8. Cada braço treinou mais 2.097.152
passos com população congelada. **Os dois `best.json` apontam para `gs0`.**
A seleção por vitórias e saldo contra builtin, em quatro jogos por checkpoint,
não encontrou substituto melhor. Essa seleção pequena é uma limitação.

O quadro seguinte avalia o **modelo selecionado**, que é o E8 inicial nos dois
braços. Não representa o desempenho dos checkpoints finais treinados nem uma
comparação causal dos efeitos de shaping e entropia. As sementes E9 diferem da
avaliação E8 acima; não interprete a diferença entre tabelas como regressão.

| Adversário | V | E | D | Gols pró–contra |
|---|---:|---:|---:|---:|
| builtin | 2 | 22 | 16 | 30–54 |
| random | 23 | 17 | 0 | 41–2 |
| runs/e8_db5_seed83/snapshots/gs5242880 | 2 | 36 | 2 | 10–10 |
| submissions/e2_seed1_final | 4 | 30 | 6 | 12–12 |
| submissions/e6_credit_seed1_credit | 4 | 35 | 1 | 5–2 |

Fontes: [controle](../reports/snapshot/runs/experiments/e9_db5_seed97/control/evaluations/final_gs2097152/summary.json),
[ataque](../reports/snapshot/runs/experiments/e9_db5_seed97/attack/evaluations/final_gs2097152/summary.json).
Contra builtin, ambos registraram zero comandos de passe/chute com posse, apesar
de 4.701 oportunidades de chute. Isso continua sendo uma limitação central.

O confronto entre selecionados teve 3 vitórias para cada lado, 34 empates e
17–17 em gols ([40 partidas](../reports/snapshot/runs/experiments/e9_db5_seed97/head_to_head/summary.json)).
Como os dois selecionados são cópias iniciais, isso não prova equivalência dos
treinos finais nem melhora causada pelo E9. Ambos passaram no verificador oficial.

## Limitações e continuidade

Uma seed por treino e seleção pequena não sustentam uma conclusão geral sobre
o método. E9 mudou dois componentes juntos; não isola a contribuição de cada um.
O próximo diagnóstico deve avaliar diretamente os checkpoints finais e a curva
de decisões sob posse, antes de ampliar orçamento ou alegar melhoria. Os dados
por jogo e checkpoints de todos os marcos foram preservados para essa análise.

As duas falhas operacionais de E9 e suas recuperações auditadas estão em
[resultados-d7-e9.md](resultados-d7-e9.md). A retomada preserva os estados de
aprendizado salvos, mas reinicia simuladores. Recompensas não substituem a
avaliação de torneio. O relatório final em PDF e os slides seguem pendentes.
