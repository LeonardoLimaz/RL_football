# Apoio diagonal de um jogador sem bola no 5×5

No [estudo de passes sob pressão](experimento-passe-sob-pressao.md), o receptor disponível estava atrás do portador em 342 das 346 posses analisadas. O novo experimento testa se movimentar um companheiro antes de o portador sofrer pressão cria uma linha de passe livre à frente.

## Comparação

Usamos o mesmo ator de ataque da semente 167, época 16, com quatro jogadores de linha e a ação mais provável. No controle ele decide todas as ações. Na variante de apoio, durante o jogo corrido com posse própria e bola antes de x = 0,70, a regra pode alterar a ação de um único companheiro de linha sem bola. O portador e os demais continuam a escolher suas ações com a mesma rede. O motor controla os goleiros.

O alvo fica 0,12 à frente e 0,15 para um dos lados, nas coordenadas do campo. A regra escolhe inicialmente o companheiro e o lado considerando a distância de corrida, a marcação no destino e o espaço até a lateral. Enquanto o mesmo jogador conduz, o companheiro designado acompanha o alvo móvel pelo mesmo lado. O destino respeita a largura do campo e a linha estimada de impedimento. Se não houver espaço para avançar ao menos 0,05, vale a ação original.

A medida principal é a proporção de **posses sob pressão que oferecem pelo menos uma linha livre à frente** contra o template. Cada posse conta uma vez. Reutilizamos o critério estrito do estudo anterior. O adversário mais próximo do portador deve estar a menos de 0,10. O receptor deve estar pelo menos 0,05 à frente, em posição legal estimada, com pelo menos 0,10 de espaço e nenhum rival a menos de 0,05 do segmento de passe. Bola solta mantém a sequência. Posse adversária, bola parada e gol encerram a sequência. Esse indicador descreve uma opção geométrica, observada antes da ação em cada passo.

As sementes novas 17.700.000 a 17.700.011 foram usadas nos dois lados do campo. Cada variante joga 24 partidas contra o template e outras 24 contra as regras v2, totalizando 96. O score conta um ponto por vitória e meio por empate. Os intervalos de 95% usam 20.000 reamostragens pareadas das sementes, mantendo juntas as duas variantes e os dois lados. Para as linhas de passe, a estimativa divide a soma das posses com linha livre pela soma das posses sob pressão.

## Resultados

As 96 partidas terminaram com 3.001 transições registradas pelo motor em cada uma. O apoio mudou 15.942 ações sem bola contra o template e 9.247 contra as regras v2. A auditoria registrou zero substituições de ação do portador. O portador também não pediu passe em nenhum dos quatro grupos.

| Adversário | Variante | Posses com linha livre / sob pressão | Frequência | Gols pró–contra | Vitórias–empates–derrotas | Score |
|---|---|---:|---:|---:|---:|---:|
| Template | Original | 6 / 575 | 1,04% | 61–114 | 2–3–19 | 14,58% |
| Template | Apoio | 10 / 552 | 1,81% | 44–117 | 1–3–20 | 10,42% |
| Regras v2 | Original | 2 / 351 | 0,57% | 11–24 | 1–12–11 | 29,17% |
| Regras v2 | Apoio | 5 / 356 | 1,40% | 8–25 | 3–11–10 | 35,42% |

No desfecho principal, a diferença foi +0,77 ponto percentual contra o template (IC 95% de −0,19 a +1,75). Houve pelo menos uma oportunidade em oito dos 24 jogos com apoio e em cinco dos 24 jogos de controle. O número de passos com oportunidade subiu de 45 para 261. Duas posses, nas sementes 17.700.007 à direita e 17.700.010 à esquerda, responderam por 128 desses 261 passos. Contar cada posse uma vez reduz o peso dessas janelas longas. Contra o v2, a diferença na frequência foi +0,83 ponto (IC de −1,18 a +2,88).

O score variou −4,17 pontos contra o template (IC de −16,67 a +8,33) e +6,25 contra o v2 (IC de −8,33 a +22,92). A equipe marcou menos gols com apoio nos dois confrontos. A medição usa uma única política e um critério geométrico estrito. Um rival a menos de 0,05 do portador já fecha o segmento na origem, mesmo se o receptor estiver livre. Os dados sugerem que o apoio pode criar algumas opções, mas a frequência continuou abaixo de 2% nos dois adversários e os intervalos incluem zero.

A regra permanece experimental. Antes de treinar o portador a usar esse apoio, o próximo diagnóstico seria examinar as posses sem opção e contar quantas falham por falta de um companheiro à frente, por marcação sobre o receptor ou por bloqueio da trajetória. [Gráfico dos efeitos com intervalos pareados](../reports/apoio-diagonal/efeito.png)

## Reprodução

Depois de reproduzir o [estudo dos jogadores controlados](experimento-jogadores-controlados.md), execute a partir da raiz do projeto no ambiente de Google Research Football.

```bash
python -m scripts.test_diagonal_support --workers 8
python -m scripts.plot_diagonal_support
```

As partidas são gravadas individualmente em `runs/diagonal-support`. O primeiro comando retoma as partidas pendentes e confere o protocolo. [Protocolo](../reports/apoio-diagonal/protocol.json) · [Dados por partida](../reports/apoio-diagonal/games.csv) · [Resultados pareados](../reports/apoio-diagonal/summary.json)
