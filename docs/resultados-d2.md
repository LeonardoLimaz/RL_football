# D2 — diagnóstico da transferência do currículo

Concluído em 29/10/2026. Dados em `results/d2_e3_transfer/`, com hashes dos
checkpoints em `plan.json`, arquivos por episódio e bancos de observações.
São 300 episódios: cinco checkpoints × três cenários × 20 seeds, scoring e
argmax. O teste é diagnóstico, apenas do lado esquerdo, não um novo torneio.

## Resultado observado

| Checkpoint | Sucesso no gol próximo | Chutes com posse nesse exercício | Sucesso na corrida com goleiro | Saldo no 5v5 |
|---|---:|---:|---:|---:|
| E2 | 0/20 | 0 | 0/20 | -2,00 |
| Currículo fase 1 | 20/20 | 140 | 0/20 | -0,95 |
| Currículo fase 2 | 20/20 | 0 | 10/20 | -2,20 |
| Currículo fase 3 | 20/20 | 0 | 1/20 | -1,40 |
| Controle direto final | 0/20 | 0 | 1/20 | -1,40 |

Sucesso significa saldo positivo no episódio; no exercício curto equivale ao gol.
Contagens de chute são comandos emitidos quando o jogador ativo constava como
dono da bola antes da ação, não eventos oficiais do simulador.

![Comparação nos mesmos cenários](../results/d2_e3_transfer/cross_evaluation.png)

## A preferência por chutar mudou nas mesmas observações

A amostragem inicial a cada 20 passos não capturou posse no exercício muito
curto. Por isso um diagnóstico suplementar, `scripts/probe_e3_shooting.py`,
reexecutou as mesmas seeds com a política da fase 1 e reteve todos os frames
com posse. Todos os cinco modelos foram consultados nas mesmas 140 observações,
sem alterar pesos ou treinar com esses estados.

| Checkpoint | Probabilidade média de chute | Chute escolhido por argmax |
|---|---:|---:|
| E2 | 2,9846% | 0% |
| Currículo fase 1 | 47,1421% | 100% |
| Currículo fase 2 | 0,0155% | 0% |
| Currículo fase 3 | 0,1406% | 0% |
| Controle direto final | 0,0176% | 0% |

![Probabilidade de chute nas mesmas observações](../results/d2_e3_transfer/shooting_probability.png)

Isso é evidência de substituição da preferência de ação aprendida na fase 1,
não apenas de visitar outros estados nem apenas de um empate no argmax. O
checkpoint final ainda resolve o gol próximo, portanto chamar o resultado de
"esqueceu tudo" seria errado. A política encontrou outra forma de marcar nesse
exercício, cujo mecanismo exato exige replay. Em 165 observações amostradas do
5v5 com posse perto do gol, visitadas pela fase 1, a probabilidade média de chute
também caiu: 7,968% na fase 1 para 0,0141% na fase 3.

A fase 1 apresentou saldo melhor neste diagnóstico, mas não venceu partidas de
5v5. Isso não a torna automaticamente o melhor agente de torneio; não selecionar
um vencedor com um único painel, lado e seed de treino. Estados consecutivos e
repetições de cenários simples não são réplicas independentes de treinamento.

## Consequências para os próximos testes

Manter como referência a capacidade de chutar da fase 1, além do placar. Testar
a observação ampliada como ablação isolada, conforme a sequência aprovada, e
registrar probabilidades e comandos contextualizados na avaliação. Uma mistura
de exercícios para preservar habilidades permanece hipótese posterior; não
alterar currículo e observação juntos. Repetir as comparações principais em
mais seeds antes de uma decisão final.
