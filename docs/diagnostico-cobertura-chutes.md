# Do primeiro defensor em cobertura ao chute adversário

No [experimento de cobertura](experimento-cobertura-mappo.md), a orientação colocou um jogador entre a bola e o gol na maioria das entradas adversárias, mas o MAPPO sofreu mais gols. Reproduzimos os 72 jogos do teste contra o template, com as mesmas 12 sementes (16.200.000 a 16.200.011), ida e volta e os três agentes distintos. Nas 72 reproduções, conferimos os pesos, o placar, o número de entradas adversárias e quantas ocorreram sem cobertura contra os registros do experimento.

| Medida em 24 jogos | MAPPO original | Controle final | Com orientação |
|---|---:|---:|---:|
| Entradas adversárias com posse em x ≤ −0,50 | 275 | 224 | 308 |
| Entradas seguidas por ao menos um chute detectado na mesma posse | 155 | 143 | 215 |
| Contatos de chute detectados na partida | 163 | 147 | 243 |
| Gols atribuídos a esses chutes / contatos detectados | 113/163 | 102/147 | 130/243 |
| Gols sofridos no placar | 118 | 107 | 136 |
| Chutes após entrada com algum jogador de linha no corredor projetado / chutes projetáveis | 1/159 | 0/146 | 188/238 |

O MAPPO com orientação concedeu 65% mais chutes detectados que o controle. A conversão adversária por contato detectado foi de 53,5%, contra 69,4% no controle. A defesa se alinhou com a trajetória em vários lances, mas permitiu que mais ataques chegassem à finalização.

## O que fez o mesmo jogador

Na política orientada havia pelo menos um jogador de linha em cobertura na entrada em 233 dos 241 chutes rastreados após uma entrada. O jogador acompanhado continuava do lado do gol no contato em 228/233 casos. Em 232 lances houve intervalo para medir sua velocidade antes do chute. Em 190/232, o defensor se deslocou simultaneamente em direção ao próprio gol e para longe da bola. Outro defensor estava perto e avançava em direção à bola em 183 desses 190 lances. Em somente 3 dos 183 havia um segundo defensor pressionando pelo lado do gol. Em 99 gols atribuídos, o próprio jogador acompanhado estava no corredor projetado quando saiu o chute.

Na semente 16.200.000, com o MAPPO orientado à esquerda, o defensor 1 estava em x = −0,556 no passo 468 e em x = −0,823 no passo 497. Sua distância à bola foi de 0,050 para 0,052 enquanto ambos avançavam na direção do gol do MAPPO. No passo 497 saiu o chute e no 503 o placar mudou. A figura `lance.png` mostra as posições e o trajeto observado.

## Método e limites

- O detector de eventos do projeto identifica um comando de chute do jogador controlado do template, seguido de contato provável e mudança de velocidade da bola. São hipóteses de contato. Um gol entra na conversão apenas se o detector o atribui a um desses chutes. Os totais de gols sofridos vêm do placar.
- A entrada e a posse contínua seguem o diagnóstico anterior. Na entrada, acompanhamos pelo índice físico o jogador de linha do lado do gol mais próximo do segmento bola–centro do gol, até o contato de chute. Essa escolha operacional não identifica o papel interno aprendido pela rede.
- O corredor do chute parte da bola e segue a velocidade horizontal observada logo depois do contato até o plano do gol. Contamos um jogador quando sua projeção cai no segmento e sua distância perpendicular é de até 0,05. É uma medida em duas dimensões e não garante contato físico nem bloqueio.
- O movimento é medido em até cinco passos anteriores ao chute, sem voltar além da entrada. Classificamos como recuo simultâneo os deslocamentos médios superiores a 0,001 por passo rumo ao próprio gol e para longe da bola. Para pressão próxima, o outro jogador precisa terminar a até 0,10 da bola e avançar em sua direção mais de 0,001 por passo. Todas as distâncias usam as coordenadas do simulador. Os goleiros são excluídos dessas medidas.
- Os lances selecionados já chegaram ao chute. Os dados descrevem a falha contra este adversário e não mostram o que teria ocorrido se o defensor tivesse tentado uma abordagem diferente.

O próximo teste sugerido é ensinar a troca de responsabilidade antes da zona de finalização: o defensor já posicionado de frente para a jogada encurta a distância e o segundo recompõe atrás dele. Medir chutes adversários por partida, entradas que chegam a chute, gols sofridos e gols marcados nos mesmos jogos de controle.

## Reprodução

Com o teste do experimento concluído e na raiz do projeto:

```bash
python -m scripts.replay_cover_shots --workers 7
python -m scripts.analyze_cover_shots
python -m scripts.plot_cover_shot
```

Em `runs/cover-study/seed167/shot-diagnosis/`, `shots.csv` tem uma linha por chute detectado, `summary.json` contém os agregados e as subpastas guardam as posições de cada partida. A coleta usa o ambiente de futebol do experimento e funciona em CPU.
