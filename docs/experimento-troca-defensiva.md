# Troca de funções antes da finalização

O [diagnóstico dos chutes](diagnostico-cobertura-chutes.md) observou que o defensor da frente frequentemente recuava ao mesmo tempo que outro jogador perseguia a bola por trás. Este piloto testa se a política melhora ao aprender a inverter esses dois papéis na aproximação da área.

## Agentes e treino

O ponto de partida é o último checkpoint do treino com cobertura, no qual o recuo foi observado. Comparamos três agentes: a política congelada, uma cópia ajustada com a regra anterior e outra ajustada com a troca. Ambos os ajustes são supervisionados e partem dos mesmos pesos. A comparação entre os dois ajustes isola a mudança de rótulo. A comparação com a política congelada mede o efeito do procedimento inteiro.

Os exemplos vêm de jogos completos do agente congelado contra o template. A coleta usa as sementes 17.000.000 a 17.000.007 em ida e volta para treino e 17.000.100 e 17.000.101 para validação. Nas posses do rival após perda própria, observamos a primeira pressão e o segundo jogador de cobertura definidos no estudo anterior. Um exemplo é elegível quando a bola está em x ≤ −0,50, o pressionador está atrás da bola e o defensor da frente está a até 0,18 da bola, com diferença lateral de até 0,12. As distâncias estão nas unidades do simulador. São escolhas operacionais do piloto.

Na regra nova, o defensor da frente tenta encurtar até a bola. Quem vinha atrás passa a cobrir um ponto entre a bola e o gol. Os dois professores rotulam as mesmas linhas de observação e só entram ações disponíveis para ambos. Para preservar o jogo aprendido, ambos os atores recebem também exemplos do professor congelado a cada 12 passos, incluindo momentos com posse. O ajuste usa entropia cruzada no alvo defensivo e divergência KL de peso 1 nessas observações adicionais, Adam com taxa 0,0001, minibatches de 256 e gradiente limitado a 0,5. As duas cópias usam a mesma ordem de exemplos e 16 épocas, com checkpoint por época e retenção das duas últimas. O checkpoint final é definido antes da avaliação. O ator exportado usa argmax e não recebe instruções externas durante as partidas.

## Teste

São 12 sementes novas (17.100.000 a 17.100.011), com os lados invertidos, para cada agente contra o template e contra o professor de regras v2, que também passa sob pressão. Cada combinação joga 24 partidas. Uma entrada é a primeira posse adversária em x ≤ −0,50 dentro da mesma sequência. Uma entrada com chute conta uma única vez mesmo que ocorram várias finalizações. Os chutes são contatos prováveis registrados pelo detector da equipe; os gols vêm do placar do motor.

Comparamos entradas com chute por 24 partidas e sua fração das entradas totais, além dos gols sofridos e marcados. Para recomendar a troca, procuramos redução das entradas com chute e dos gols sofridos, sem queda nos gols marcados, em relação ao ajuste com a orientação antiga e à política congelada. O resultado é informado por estilo adversário. As sementes de avaliação variam as partidas e a semente de ajuste é única.

## Reprodução

Partindo do experimento de cobertura concluído e do ambiente de futebol do projeto, execute:

```bash
python -m scripts.collect_role_switch
python -m scripts.train_role_switch
python -m scripts.test_role_switch_matches
```

Os resultados ficam em `runs/role-switch/seed167`. A coleta e as partidas são retomáveis por jogo. O ajuste usa CUDA e retoma a partir da última época salva. As pastas `old/submission` e `new/submission` guardam os recibos do verificador oficial. O cronograma pareado fica em `matches/schedule.json` e os totais finais em `comparison.json`.

## Resultados

Ambos os agentes completaram 16 épocas e passaram no verificador oficial. Houve 2.910 exemplos de treino e 925 de validação. Entre as 671 decisões reservadas em que os professores divergiam, a ação nova foi reproduzida 183 vezes pelo agente congelado, 53 pelo controle e 604 pelo agente que aprendeu a troca.

| Adversário | Agente | Entradas com chute / entradas | Gols pró | Gols contra | V–E–D |
|---|---|---:|---:|---:|---:|
| Template | Congelado | 219/349 | 38 | 150 | 0–1–23 |
| Template | Ajuste com regra anterior | 173/310 | 58 | 94 | 5–5–14 |
| Template | Ajuste com troca | 110/341 | 38 | 61 | 5–2–17 |
| Regras v2 | Congelado | 265/319 | 18 | 48 | 3–5–16 |
| Regras v2 | Ajuste com regra anterior | 252/295 | 17 | 35 | 2–5–17 |
| Regras v2 | Ajuste com troca | 217/304 | 23 | 32 | 5–10–9 |

Em relação ao ajuste com a regra anterior, a troca reduziu as entradas que terminaram em chute em 11 de 12 sementes contra o template (um empate) e em 9 de 12 contra o v2 (um empate e duas com aumento). Contra o template, foram 1,38 gol sofrido a menos por partida e 0,83 gol marcado a menos. Ambos os agentes venceram cinco jogos e o controle empatou três a mais. Contra o v2, a troca aumentou as vitórias de duas para cinco. A diferença de gols sofridos por jogo contra o v2 foi −0,13, com intervalo bootstrap de 95% de −0,79 a +0,63.

A hipótese defensiva merece continuidade. A variante perdeu produção ofensiva contra o template em comparação com o controle de ajuste e, portanto, não atendeu ao critério completo para promoção. O próximo teste sugerido é reforçar a preservação das ações com posse durante o ajuste e comparar com esta variante tanto em gols marcados quanto em entradas adversárias com chute.

Os [placares por partida](../reports/troca-defensiva-seed167/games.csv), o [cronograma com hashes](../reports/troca-defensiva-seed167/schedule.json) e as [diferenças pareadas](../reports/troca-defensiva-seed167/paired.csv) acompanham o estudo. O comando `python -m scripts.analyze_role_switch` gera o gráfico e as tabelas a partir das partidas.
