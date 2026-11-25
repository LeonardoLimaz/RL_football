# Passe sob pressão contra o template

A [comparação de um, dois e quatro jogadores](experimento-jogadores-controlados.md) levantou uma hipótese. A política de ataque talvez perdesse a bola por continuar conduzindo quando havia um companheiro livre. Avaliamos a política de quatro jogadores da semente 167, época 16, primeiro nas mesmas posses e depois em jogos completos com novas sementes. Todos os testes usam os pesos congelados.

## Onde cabia um passe?

O diagnóstico reproduziu os 24 jogos contra o template das sementes 17.400.000 a 17.400.011, nos dois lados. Em cada jogo conferimos placar, duração e número de decisões do portador com o arquivo original. Os totais foram 61 gols marcados, 103 sofridos e 28.452 decisões com posse. Uma bateria preliminar usou quatro jogadores do lado do template. Ela foi descartada. Os resultados publicados usam um jogador do template, conforme o manifesto.

Consideramos o jogo corrido antes de a bola atingir x = 0,70. Em 24.171 dos 26.231 passos elegíveis, havia um adversário a menos de 0,10 do portador nas coordenadas do simulador. Em 2.095 desses passos (8,7%) encontramos um companheiro de linha livre, em posição legal estimada e com trajetória de passe desobstruída. A seleção prioriza um jogador pelo menos 0,05 à frente com corredor livre de 0,05 ao longo do segmento inteiro. Depois procura uma saída entre 0,08 e 0,50 de distância com o interior do segmento livre. Em ambos os casos exigimos pelo menos 0,10 entre o receptor e o rival mais próximo. Essas distâncias são uma aproximação geométrica em um instante do jogo.

A ação de passe estava disponível em todos os 2.095 passos. A rede atribuiu, em média, 0,71% de probabilidade à soma dos três tipos de passe. Escolheu um movimento para a direita em 1.794 passos e nenhum passe. Em cada posse examinamos a primeira oportunidade para evitar contar uma mesma decisão várias vezes. Das 346 oportunidades, 342 tinham o alvo atrás do portador. Apenas duas ofereciam ganho de ao menos 0,05 em x. Na mesma amostra de 346 estados, os checkpoints de imitação, MAPPO e ajuste defensivo anterior também escolheram zero passes. O professor da imitação original conduzia ou chutava quando tinha a bola. Essa origem é compatível com o comportamento observado.

## O que acontece quando mudamos a decisão?

Restauramos o mesmo estado do simulador nas 346 posses. Em cada uma, a repetição da política original reproduziu os 20 passos seguintes. Testamos pedir o passe imediatamente ou apontar para o alvo por um passo e pedir o passe se o portador ainda tivesse a bola. Todos os demais jogadores seguiram suas políticas. O simulador usa o comando 11 para passe curto e 9 para longo. A distância de corte foi 0,30.

| Desfecho nas 346 posses | Decisão original | Passe direto | Orientar e passar |
|---|---:|---:|---:|
| Pedidos de passe na intervenção | 0 | 346 | 293 |
| Passes completados até o alvo, segundo o rastreador | 0 | 26 | 29 |
| Perda para o adversário | 130 | 122 | 127 |
| Posse própria confirmada ao final da janela | 186 | 138 | 141 |
| Avanço de ao menos 0,10 com posse antes da perda ou interrupção | 111 | 18 | 22 |

Bola solta, gol e reinício são desfechos distintos, portanto perda e posse confirmada não somam 346. O passe direto evitou 46 perdas que ocorreram na trajetória original e introduziu outras 38. A diferença líquida na taxa de perda foi −2,3 pontos percentuais (IC 95% de −7,1 a +2,5). A posse confirmada caiu 13,9 pontos (IC de −18,5 a −9,3) e o avanço caiu 26,9 pontos (IC de −34,1 a −20,2). Os intervalos usam 20.000 reamostragens por semente, mantendo juntos os lados e as trajetórias de cada caso.

Dois exemplos permitem inspecionar o comportamento. Na semente 17.400.003, lado esquerdo, passo 232, o passe direto ao jogador 3 evitou a perda e preservou a posse. Na semente 17.400.001, lado esquerdo, passo 320, a condução original avançou com posse e o passe direto terminou em perda. [Dados por posse](../reports/passe-sob-pressao/possessions.csv) · [Gráfico dos desfechos](../reports/passe-sob-pressao/desfechos.png)

## Resultado em partidas completas

Cada variante enfrentou o template em 24 jogos, com as sementes inéditas 17.600.000 a 17.600.011 e troca de lado. Cada intervenção podia ocorrer uma vez por posse. O score vale um ponto por vitória e meio por empate. O rastreador contou passes recebidos por qualquer companheiro ao longo do jogo, inclusive depois de 20 passos. Essa contagem é mais abrangente do que a recepção pelo alvo específico no teste de trajetórias.

| Decisão | Vitórias–empates–derrotas | Gols pró–contra | Pedidos de passe | Passes completos | Com avanço ≥ 0,10 | Score |
|---|---:|---:|---:|---:|---:|---:|
| Política original | 1–4–19 | 66–117 | 0 | 0 | 0 | 12,50% |
| Passe direto | 1–1–22 | 42–142 | 388 | 118 | 7 | 6,25% |
| Orientar e passar | 0–3–21 | 29–122 | 328 | 111 | 7 | 6,25% |

O passe direto produziu 118 recepções e 24 gols a menos que a política original. Orientar antes de passar produziu 111 recepções e 37 gols a menos. A diferença observada no score foi −6,25 pontos percentuais para ambas. O intervalo de 95% foi de −16,67 a +2,08 pontos para o passe direto e de −14,58 a +2,08 para orientar e passar, pareando por semente e mantendo os lados juntos. As trajetórias mostram uma perda clara de progressão imediata. A magnitude do efeito no score permanece incerta com 12 sementes e um único adversário. [Placares das 72 partidas](../reports/passe-sob-pressao/heldout_games.csv) · [Resumo e intervalos](../reports/passe-sob-pressao/heldout_summary.json)

Para o torneio, a decisão é manter o candidato vigente. O próximo experimento proposto é mudar o movimento de **um companheiro sem bola**, oferecendo apoio diagonal à frente enquanto o portador conserva sua política. Medir a frequência das linhas de passe à frente com os mesmos critérios da política original. Se a oferta aumentar, testar separadamente a decisão do portador com novas sementes e medir passes progressivos, gols e score contra mais de um estilo de adversário.

## Reprodução

Na raiz do projeto, após gerar a política e as partidas do estudo de jogadores controlados, execute no ambiente do Google Research Football.

```bash
python -m scripts.investigate_pressure_pass --workers 8
python -m scripts.test_pressure_pass_matches --workers 8
```

Cada comando salva as partidas concluídas e aceita retomada. As agendas identificam as sementes, os lados, o adversário e os arquivos da política. [Agenda do diagnóstico](../reports/passe-sob-pressao/protocol.json) · [Resultados das trajetórias](../reports/passe-sob-pressao/summary.json)
