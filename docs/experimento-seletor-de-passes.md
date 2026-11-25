# Aprender quando passar a partir de duas continuações da mesma jogada

No [diagnóstico do passe sob pressão](experimento-passe-sob-pressao.md), o passe direto evitou 46 perdas de bola e introduziu outras 38 nas mesmas 346 situações. Este estudo testa se as observações disponíveis ao agente permitem distinguir esses casos antes da ação. A rede de ataque de quatro jogadores (semente 167, época 16) permanece congelada. Um classificador pequeno pode substituir uma decisão do portador por um pedido de passe direto.

## Coleta e rótulos

Coletamos partidas contra o template e as regras v2 nos dois lados. Os bancos usam sementes de partidas inteiras sem sobreposição.

| Finalidade | Sementes inclusivas | Partidas |
|---|---|---:|
| Estimar os pesos do seletor | 17.900.000 a 17.900.023 | 96 |
| Escolher o limiar | 18.000.000 a 18.000.007 | 32 |
| Testar a decisão local com o seletor congelado | 18.100.000 a 18.100.011 | 48 |
| Testar o resultado em 5×5 contra quatro estilos | 18.200.000 a 18.200.011 | 96 por agente |

A coleta parte da primeira oportunidade elegível de cada posse da política original, em jogo corrido antes de x = 0,70, sob pressão, com pelo menos 20 passos restantes. O alvo segue a mesma geometria do estudo anterior. O pedido é passe curto (11) até a distância de 0,30, ou longo (9) acima disso, e precisa estar liberado pela máscara. Guardamos o estado do motor. Em uma continuação o agente executa a decisão original. Na outra, apenas o portador troca a primeira ação por passe. A partir do passo seguinte, ambos seguem suas políticas habituais. Conferimos as posições, movimentos, placar, posse e comandos persistentes ao reproduzir a trajetória original. Pares cuja trajetória de referência diverge são excluídos e contabilizados.

O rótulo favorece a alternativa de melhor saldo de gol dentro da janela. Em igualdade, favorece o passe se ele (a) evita uma perda, mantém a posse até o fim e preserva o avanço ou (b) produz avanço que faltou na trajetória original sem introduzir uma perda. Avanço significa levar a bola pelo menos 0,10 em x com posse antes da perda ou interrupção. Nos empates ou conflitos restantes, o rótulo é manter a decisão original. A janela curta permite medir consequências locais e é complementada pelas partidas completas.

## Treino, validação e decisão

Usamos a posição do portador, o deslocamento até o alvo, as velocidades do portador e do receptor, a posição e a velocidade relativa do marcador mais próximo, o movimento da bola, o alinhamento do portador com a linha, as distâncias de marcação e os comandos persistentes. Incluímos a ação que a rede base escolheria. O seletor recebe apenas informações disponíveis no instante da decisão. Ele não recebe a semente, o adversário, o resultado da continuação ou uma observação futura.

O classificador tem uma camada oculta de 16 unidades com tanh e saída logística. A normalização é estimada apenas no treino e limitada a seis desvios-padrão. Treinamos em CPU por 80 épocas com o conjunto de treino inteiro por atualização, entropia cruzada binária e AdamW (taxa 0,01 e decaimento 0,01). A semente é 179. O script salva modelo, otimizador e histórico a cada dez épocas e retoma do último checkpoint completo.

Os limiares candidatos vêm dos percentis 50, 70, 80, 90, 95 e 98 das probabilidades **de treino**. Na validação, exigimos oito ou mais intervenções para comparar um limiar. Procuramos ganho líquido de posses salvas, avanço preservado e saldo de gol local preservado. Entre os limiares que atendem ao critério, a ordem é saldo de gol, soma de perdas evitadas líquidas e avanços líquidos, perdas evitadas líquidas e, por fim, limiar mais conservador. Se nenhum passar, congelamos o melhor limiar com intervenções suficientes como variante exploratória e registramos a falha. A mesma regra é levada ao teste local e às partidas completas, inclusive se a validação for negativa.

O teste local compara o seletor com manter sempre e passar sempre. Na avaliação de 5×5, a métrica principal é o score, com 1 por vitória e 0,5 por empate. Também medimos gols marcados e sofridos, posses com avanço de pelo menos 0,10 desde a primeira posse confirmada, pedidos de passe e recepções detectadas. O painel dá o mesmo peso a builtin, template, regras v2 e MAPPO do passo 131.072. Os intervalos pareados de 95% reamostram 12 sementes 20.000 vezes, mantendo juntos lados, braços e adversários. A candidatura depende de benefício em partidas inéditas. Uma boa classificação no conjunto de jogadas, isoladamente, não decide o torneio.

## O que o seletor aprendeu

Das 2.247 oportunidades coletadas, 2.236 reproduziram exatamente a trajetória de referência. Excluímos seis do treino, três da validação e duas do teste local. O rótulo favorável ao passe foi raro nos três bancos.

| Banco | Pares verificados | Rótulos favoráveis ao passe | Passes escolhidos | Perdas evitadas / introduzidas | Avanços ganhos / perdidos | AUC |
|---|---:|---:|---:|---:|---:|---:|
| Treino | 1.197 | 84 | 240 | 72 / 21 | 6 / 27 | 0,88 |
| Validação | 407 | 33 | 116 | 34 / 10 | 2 / 11 | 0,71 |
| Teste local | 632 | 42 | 146 | 32 / 13 | 0 / 8 | 0,67 |

Nenhum dos seis limiares satisfez conjuntamente as condições da validação. Pelo procedimento exploratório definido no protocolo, o limiar congelado foi 0,11496 (percentil 80 dos valores de treino). O modelo chegou à época 80. A perda binária passou de 0,6973 para 0,1859 no treino e de 0,6951 para 0,2677 na validação.

No teste local, o seletor escolheu 18 dos 42 lances com rótulo favorável. Dos 146 pedidos, 12,3% satisfizeram a definição completa de benefício, frente a 6,6% das oportunidades no banco. Foram 19 perdas líquidas evitadas e cinco posses confirmadas adicionais ao fim da janela. Oito jogadas perderam o avanço que o agente original havia conseguido. Pedir passe nas 632 oportunidades teria evitado 27 perdas líquidas e custado 168 avanços líquidos. A capacidade de ordenar oportunidades passou do acaso para AUC 0,67 no teste, mas ficou abaixo da AUC 0,88 do treino. [Rótulos e decisões por lance](../reports/seletor-passe/local_cases.csv) · [Alternativas simuladas e características](../reports/seletor-passe/counterfactuals.jsonl.gz) · [Comparação de limiares](../reports/seletor-passe/selection.json)

O verificador oficial aprovou a pasta de submissão e reproduziu 864 de 864 ações, incluindo casos de passe aceito e recusado. O tempo médio de decisão na verificação foi de 0,71 ms. O manifesto experimental tem a lista de integrantes vazia. [Comprovante da arena](../reports/seletor-passe/check_full.json)

## Resultado em partidas completas

As 192 partidas terminaram com 3.001 transições registradas pelo motor. Cada agente disputou 24 jogos por adversário. A coluna de gols mostra marcados–sofridos. Os dois agentes usaram pesos idênticos para a política de ataque.

| Adversário | Score original | Score seletor | Gols original | Gols seletor | Passes completos / pedidos do seletor | Passes progressivos |
|---|---:|---:|---:|---:|---:|---:|
| Builtin | 64,58% | 50,00% | 45–36 | 31–33 | 37/73 | 3 |
| Template | 6,25% | 14,58% | 50–107 | 70–111 | 24/78 | 1 |
| Regras v2 | 35,42% | 33,33% | 16–26 | 13–29 | 13/48 | 4 |
| MAPPO de referência | 18,75% | 14,58% | 37–90 | 22–98 | 56/131 | 3 |
| **Painel** | **31,25%** | **28,13%** | **148–259** | **136–271** | **130/330** | **11** |

O seletor terminou com 16 vitórias, 22 empates e 58 derrotas, contra 20 vitórias, 20 empates e 56 derrotas do agente original. A diferença de score foi −3,13 pontos percentuais (IC pareado de 95% de −10,94 a +4,69). O melhor resultado relativo ocorreu contra o template, com 20 gols marcados a mais. Nesse confronto a diferença de score foi +8,33 pontos (IC de −2,08 a +22,92). O painel inteiro registrou 12 gols sofridos a mais com o seletor, um aumento de 0,125 por jogo (IC de −0,26 a +0,47).

O agente original fez zero pedidos de passe com o portador. O seletor fez 330 e o rastreador detectou 130 passes completos, dos quais 11 avançaram pelo menos 0,10 em x. As posses com avanço dessa magnitude caíram de 752/1.893 (39,73%) para 723/1.923 (37,60%). A diferença foi −2,13 pontos percentuais (IC de −4,09 a −0,29). A taxa de posses que terminaram em perda variou −0,40 ponto (IC de −2,66 a +2,24).

**Decisão para o torneio.** Manter o candidato vigente e arquivar esta versão como experimental. O resultado mostra que informações disponíveis antes da ação permitem identificar algumas perdas evitáveis. A melhoria local de posse não preservou a progressão e não elevou o score médio no painel. O teste se limita a uma semente de treino do seletor, à política de ataque congelada e a 12 sementes de avaliação por estilo. [Placares das 192 partidas](../reports/seletor-passe/games.csv) · [Resumo e intervalos pareados](../reports/seletor-passe/match_results.json) · [Gráfico do experimento](../reports/seletor-passe/resultados.png) · [Pasta de submissão experimental](../reports/seletor-passe/submission/)

## Reprodução

Após gerar a política de ataque do [estudo dos jogadores controlados](experimento-jogadores-controlados.md), o MAPPO do piloto ABC e as regras v2, executar na raiz do projeto no ambiente de Google Research Football.

```bash
python -m scripts.collect_pass_selector --workers 8
python -m scripts.train_pass_selector
python -m scripts.train_pass_selector --test
python -m scripts.export_pass_selector
python -m scripts.evaluate_pass_selector --workers 8
python -m scripts.plot_pass_selector
```

A coleta e a avaliação guardam uma partida por arquivo em `runs/pass-selector`. Os comandos podem ser repetidos após interrupção. A exportação inclui o ator original, o codificador, a geometria, os pesos do seletor e uma sonda comparada com a rede de treino. A submissão executa apenas inferência durante o jogo.
