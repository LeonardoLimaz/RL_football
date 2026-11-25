# Frente C — o que a liga de adversários ensinou

O objetivo da frente C era descobrir se mudar os adversários durante o treino melhoraria o futebol 5×5. Entregamos uma liga reproduzível a partir do clone, duas políticas históricas congeladas, um avaliador pareado e um agente verificado. A recomendação para integrar com as outras frentes foi **usar a liga fixa C0**. O agente individual mais bem classificado na validação veio de C2. São decisões diferentes, uma sobre o método médio e outra sobre uma política específica. [Resultados e figuras](../reports/frente-c-20261110/README.md)

## Como isolamos o efeito da liga

1. Partimos da base `03bfc8f` e treinamos B0 do zero contra a IA do jogo, com seed 83, em dois blocos de 262.144 transições. Congelamos o ator de cada bloco. Cada continuação começou pelo mesmo B0 final, com quatro jogadores de linha controlados e o goleiro automático. [Configuração](../configs/frente_c.json) · [Registro do B0](../reports/frente-c-20261110/bootstrap.json)
2. O piloto comparou C0 e C1 com a seed 71 e 32.768 transições por braço. A série principal usou as seeds pareadas 97, 113 e 167. Cada um dos nove braços recebeu quatro blocos de 65.536 transições. O primeiro bloco, idêntico entre condições, foi calculado uma vez por seed. [Plano executado](../reports/frente-c-20261110/plan.json)
3. Em **C0**, sorteamos por episódio builtin (50%), B0 intermediário (25%) ou B0 final (25%). Em **C1**, metade da distribuição permaneceu fixa e metade passou a favorecer adversários contra os quais o agente pontuava menos. Em **C2**, até dois snapshots recentes do próprio agente dividiram uma reserva de 20% quando elegíveis. Registramos as probabilidades e a identidade da política de cada adversário. [Histórico dos sorteios](../reports/frente-c-20261110/populations.json) · [Políticas da liga](../reports/frente-c-20261110/league.json)
4. Separamos adaptação, validação e teste. Para cada adversário, foram duas seeds por rodada de adaptação, quatro de validação e doze de teste, com ida e volta. A seleção usou o score médio de validação dos três adversários, depois saldo e depois o marco mais cedo. Comparamos o selecionado e o último checkpoint. O teste incluiu random e o adversário reservado de regras da arena. A matriz contém **2.472 partidas distintas**. Dos 120 jogos também executados pelo processo principal, todos coincidiram em agenda, placar e contadores. [Matriz por run](../reports/frente-c-20261110/matrix.csv) · [Jogos individuais](../reports/frente-c-20261110/games.jsonl.gz)

## Resultado das intervenções

Score é a fração de pontos com 1 por vitória e 0,5 por empate. Para adotar uma mudança, exigíamos ganho médio de pelo menos 5 pontos percentuais, limite inferior do intervalo positivo e queda média de no máximo 5 pontos contra builtin e B0 final. Os intervalos abaixo reamostram as três seeds de treino pareadas.

| Mudança | Seed 97 | Seed 113 | Seed 167 | Média | IC descritivo de 95% |
|---|---:|---:|---:|---:|---:|
| Amostragem adaptativa (C1 − C0) | 0,0 pp | +1,4 pp | −0,7 pp | +0,2 pp | −0,7 a +1,4 pp |
| Snapshots próprios (C2 − C1) | +11,8 pp | −5,6 pp | +1,4 pp | +2,5 pp | −5,6 a +11,8 pp |

O ganho dos snapshots variou de sinal entre as seeds. Nenhuma intervenção atingiu o critério. Isso sustentou a escolha da liga fixa para o treino integrado. Todas as continuações partiram do mesmo B0. A série mede o efeito desse orçamento e dessa inicialização. [Agregados](../reports/frente-c-20261110/summary.json) · [Curvas de amostragem](../reports/frente-c-20261110/sampling.png)

## O que o agente da frente conseguiu jogar

A validação escolheu **C2, seed 97, passo 131.072**. No teste reservado foram 24 jogos por adversário. Gols estão na perspectiva do agente da frente.

| Adversário | V–E–D | Gols pró–contra | Score |
|---|---:|---:|---:|
| Builtin | 0–20–4 | 0–4 | 41,7% |
| B0 intermediário | 9–15–0 | 9–0 | 68,8% |
| B0 final | 12–12–0 | 12–0 | 75,0% |
| Random | 2–22–0 | 2–0 | 54,2% |
| Template | 0–0–24 | 0–228 | 0,0% |

O agente venceu 21 dos 48 jogos contra os dois B0. Contra o template, registrou zero decisões com posse em zona avançada em 20.774 decisões com posse. Em todo esse painel, o contador registrou zero comandos de passe com posse. Contra builtin houve 2.677 comandos de chute com posse e nenhum gol. Esse contador mede a escolha da ação pelo agente. O placar vem do motor. [Seleção](../reports/frente-c-20261110/selected.json) · [Resultados por adversário](../reports/frente-c-20261110/README.md)

## Como conferir e reutilizar

O clone contém o [agente da frente](../reports/frente-c-20261110/agent/), os [checkpoints completos](../reports/frente-c-20261110/checkpoints/), os registros por bloco, a agenda, os hashes e o [parecer do verificador](../reports/frente-c-20261110/arena-portability.json). Os pesos dos dois B0 e o avaliador são reutilizáveis com outro ator ou crítico. Para conferir o agente e repetir as 120 partidas do candidato, execute na raiz do clone:

```bash
docker compose -f compose.frente-c.yml build cpu
docker compose -f compose.frente-c.yml run --rm cpu python -m arena.check reports/frente-c-20261110/agent
docker compose -f compose.frente-c.yml run --rm cpu python -m scripts.evaluate_population --candidate reports/frente-c-20261110/agent --schedule reports/frente-c-20261110/test-schedule.json --out results/frente-c-replay
```

Para repetir a série desde B0, o runner salva a cada 8.192 transições e ao concluir cada bloco. A pausa e a retomada preservam rede, otimizador, PopArt e geradores aleatórios. Partidas parciais recomeçam. O guia inclui monitoramento, o teste de pausa e os comandos em CPU ou GPU. [Guia de execução da frente C](frente-c.md) · [Registro da pausa](../reports/frente-c-20261110/pause-test.json)
