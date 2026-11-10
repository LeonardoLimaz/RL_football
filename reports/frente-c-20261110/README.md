# Frente C — resultado do experimento

Base 03bfc8faeb142a4a3113eaffcbb04e5848dd1283. B0 gerado do zero com 524,288 transições. 262,144 transições por continuação; seeds [97, 113, 167].

| Comparação | Diferenças pareadas de score | Média | IC95%* | Atingiu o critério? |
|---|---|---:|---|---|
| C1-C0 | +0.000, +0.014, -0.007 | +0.002 | [-0.007, +0.014] | não |
| C2-C1 | +0.118, -0.056, +0.014 | +0.025 | [-0.056, +0.118] | não |

*Bootstrap dos pares de seeds de treino. Poucas sementes limitam a precisão. Todas as continuações compartilham a mesma inicialização B0.

Submissão escolhida por validação: `runs/front_c/study/seed97/C2/r2/submission`. Verificador oficial: PASS.

## O que integrar

- C1-C0 ficou abaixo do critério pré-fixado. Os dados desta série não justificam adotar o sorteio adaptativo.
- C2-C1 ficou abaixo do critério pré-fixado. Os dados desta série não justificam adotar a inclusão de snapshots próprios sobre C1.

## Agente selecionado no teste reservado

| Adversário | V | E | D | Gols pró | Gols contra | Score | Comandos de passe com posse | Comandos de chute com posse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| builtin | 0 | 20 | 4 | 0 | 4 | 0.417 | 0 | 2677 |
| B0 intermediário | 9 | 15 | 0 | 9 | 0 | 0.688 | 0 | 238 |
| B0 final | 12 | 12 | 0 | 12 | 0 | 0.750 | 0 | 252 |
| random | 2 | 22 | 0 | 2 | 0 | 0.542 | 0 | 103 |
| template | 0 | 0 | 24 | 0 | 228 | 0.000 | 0 | 0 |

Score = (vitórias + 0,5 × empates) / partidas. Os comandos são decisões da política enquanto o jogador controlado tem a bola.

Contra as duas versões de B0, o agente venceu 21 de 48 partidas. Contra o adversário de regras reservado, venceu 0 de 24, com saldo de -228 gols. Nesse confronto, chegou à região avançada em 0 de 20774 decisões com posse. Esse adversário controla um jogador e usa os companheiros da IA do jogo. O teste mede a transferência para esse estilo específico.

2472 jogos de avaliação distintos. A matriz inclui o marco selecionado e o último, ambos os lados, random e o adversário reservado arena/template.

![Amostragem](sampling.png)

![Adversários](opponents.png)

Os testes A/B+C dependem dos candidatos congelados das outras frentes. Os mesmos jogos reaproveitados entre braços não ampliam o tamanho da amostra independente.
Na avaliação paralela, 120 partidas também foram executadas pelo processo principal. Em 0 delas houve divergência de agenda, placar ou contadores. A matriz conta cada confronto uma vez. O custo adicional consta em summary.json.
