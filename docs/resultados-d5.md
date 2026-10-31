# D5 — o E6 chuta, mas longe do gol

Concluído em 30/10/2026. [Protocolo](diagnostico-d5.md). Agentes congelados E6
control e credit; três primeiras seeds da avaliação existente, ambos os lados,
contra builtin: seis partidas por agente, 36.012 transições. Os 12 placares e
histogramas de ações reproduziram os registros da arena. Nenhum agente foi treinado
ou alterado. A amostra descreve essas partidas, não estima desempenho independente.

## Pedidos e contatos

| Medida, seis partidas por agente | Controle | Crédito |
|---|---:|---:|
| Pedidos de chute | 5.570 | 434 |
| Pedidos com posse do jogador controlado | 238 | 432 |
| Pedidos sem essa posse | 5.332 | 2 |
| Sequências consecutivas de pedidos com posse, mesmo jogador | 44 | 68 |
| Maior sequência, passos | 21 | 15 |
| Contatos candidatos associados a chute | 90 | 54 |
| Candidatos classificados sem ambiguidade pelo detector | 81 | 54 |
| Contatos no próprio campo, x<0 | 54 | 46 |
| Contatos na região x>=0,6 e abs(y)<=0,2 | 0 | 0 |
| Contatos com velocidade inicial em direção ao centro do gol | 83 | 54 |
| Recuperação seguinte observada pelo adversário | 47 | 40 |
| Recuperação seguinte observada pelo próprio time | 15 | 3 |

O agente com crédito restringe melhor o comando ao momento de posse: 432/434
(99,5%), contra 238/5.570 (4,3%) no controle. Entretanto, comando não equivale a
contato: pedidos consecutivos acompanham a mesma animação. Há pedidos excluídos
ou não associados pelo detector; as diferenças não medem taxa oficial de falha.

Dos 54 contatos candidatos do crédito, **46 (85,2%) ocorreram no próprio campo**.
O x mais avançado foi apenas 0,0449, pouco além do meio-campo; mediana -0,4881.
No controle, máximo 0,3888 e mediana -0,3405. Nenhum contato observado entrou na
região avançada central definida antes da coleta. Todos ocorreram em game_mode=0.
Portanto, os dados não sustentam a interpretação de que o agente esteja criando
finalizações próximas do gol; ele frequentemente despacha a bola de longe.

A distância mediana ao adversário mais próximo, no momento do contato, foi
0,3239 para crédito e 0,0902 para controle, em coordenadas normalizadas do GRF.
No crédito, 42/54 contatos tinham distância maior que 0,1. Isso sugere que os
chutes longos não se limitam a situações de marcação próxima; não prova que
conduzir ou passar seria melhor em cada lance. Não converter essas medidas em
metros sem a transformação correta dos eixos do campo.

Em 40/54 casos do crédito, a primeira recuperação identificada foi adversária;
em três foi do próprio time. Os 11 restantes terminaram por timeout do rastreador
(9), mudança de modo (1) ou fim da partida (1). Uma recuperação adversária foi
pelo goleiro, o que **não permite afirmar uma defesa nem um chute no alvo**.
A velocidade inicial orientada ao gol tampouco comprova trajetória final no alvo.

![Contagens e origem dos contatos](../results/d5_e6_shots/analysis/shot_diagnostic.png)

## Intervenções e inspeção visual

Selecionamos o primeiro candidato não ambíguo de cada agente/lado pela regra
registrada. Quatro replays reproduziram os estados observados com diferença
máxima zero; quatro folhas de seis quadros foram inspecionadas visualmente.

| Caso, seed 2026111300 | Passo do contato | Pedidos removidos | Diferença XY máxima | Resultado original |
|---|---:|---|---:|---|
| control left | 135 | 128,129 | 0 | Sem efeito detectável |
| control right | 301 | 293–301 | 0,2573 | Influência sustentada |
| credit left | 12 | 5–12 | 0,1224 | Influência sustentada |
| credit right | 850 | 843–850 | 0,1694 | Influência sustentada |

No replay credit left, o jogador envia a bola a partir da região do meio-campo;
no credit right, a jogada começa no próprio campo, perto da lateral, e termina
com posse adversária. Os quadros são coerentes com o diagnóstico espacial.
Os dois casos do crédito têm influência dos pedidos sustentada pela intervenção.
Esses exemplos não validam individualmente todos os 54 contatos.

O caso nulo do controle revelou uma limitação concreta do detector. Havia também
um pedido no passo 127, a distância 0,06024 da bola: ele foi excluído pelo filtro
de proximidade 0,05. Em uma investigação **exploratória posterior**, remover a
sequência 127–129 alterou a trajetória em 0,2668. O grupo ampliado tem influência,
mas o grupo original 128–129 não teve efeito detectável sob a intervenção.
Isso demonstra atribuição incompleta de pedidos, não ausência de chute real.
Não identifica isoladamente qual pedido iniciou a animação.

Preservamos o resultado original de 3/4 intervenções e o teste adicional em
`counterfactuals/expanded_requests.json`. Não recalibramos o detector com estes
casos nem alteramos recompensas do E6. A validação D4 não garantia atribuição
perfeita no 5v5. Antes de novo treino com crédito, corrigir essa limitação em
experimento separado e verificar falsos positivos em trajetórias independentes.

## Implicação para o próximo experimento

O problema observado passou de ausência de pedidos úteis para escolha do local
de chute e construção de ataque. A hipótese a testar é um currículo com posições
iniciais variadas, inclusive longe do gol, que exija aproximar/construir a jogada
antes de finalizar. Preservar o currículo atual como controle, orçamento igual e
avaliação de contatos por região, recuperação de posse e gols. Simplesmente
aumentar a recompensa de chute não é motivado por estes dados.

Isso ainda não demonstra como ensinar passes: o diagnóstico de assistência e o
novo treino continuam pendentes. Uma seed de treino e três seeds de ambiente
limitam a generalização. Resultados contra builtin do E6 completo continuam
em `results/e6_credit_seed1/analysis/`; não substituir aqueles números por este
subconjunto nem tratar os contatos como estatísticas oficiais de finalização.

## Artefatos e reprodução

- `python scripts/diagnose_e6_shots.py`: coleta, análise, intervenções e vídeos.
- `python scripts/probe_d5_request_window.py`: investigação adicional do caso nulo.
- `python scripts/plot_e6_shots.py`: gráfico a partir dos dados salvos.
- Dados, planos e hashes: `results/d5_e6_shots/`.
- Tabelas por partida e todos os contatos: `analysis/summary.json` nesse diretório.
- [Replay crédito, lado esquerdo](../results/d5_e6_shots/replays/credit_left_2026111300.mp4).
- [Replay crédito, lado direito](../results/d5_e6_shots/replays/credit_right_2026111300.mp4).
- Replays do controle e folhas de quadros ficam na mesma pasta.
