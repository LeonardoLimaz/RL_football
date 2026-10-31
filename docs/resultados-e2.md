# E2 — avaliação do bônus de avanço com posse

Avaliação concluída em 24/10/2026: **200 partidas completas, nenhum forfeit**.
E2 supera E0 no confronto direto desta amostra e melhora o saldo contra random.
Contra builtin, a diferença de saldo ainda é inconclusiva. O E2 não emitiu
comandos de chute nem pedidos de passe com posse nos seus 120 jogos.

**Decisão:** preservar E2 como candidato e referência para a próxima ablação,
mantendo E0 como controle. O bônus não resolveu a finalização; ainda não há
evidência suficiente para escolher o agente definitivo do torneio.

## Modelos e treino

E0 usa `scoring`; E2 usa `scoring,checkpoints`. Os arquivos de configuração
efetivamente salvos nos runs diferem apenas na recompensa e nos identificadores
derivados do experimento. Ambos começaram do zero com seed 1, PPO, simple115v2,
MLP de duas camadas de 256 unidades por ramo, um jogador controlado, quatro
ambientes 5_vs_5 contra builtin e 2.097.152 passos do loop. Cada run registrou
2.096.456 transições reais e 696 episódios completos. Os slots de autoreset são
excluídos do contador de transições reais.

| Identificação | E0 | E2 |
|---|---|---|
| Configuração | `ppo_football_baseline` | `ppo_football_shaping` |
| Run | `GFootball-5_vs_5-v0__a1ff80e299ee70c4__1__20261024_093226` | `GFootball-5_vs_5-v0__fcaacbd5b02534fd__1__20261024_192021` |
| Checkpoint | `checkpoint_gs2097152.pt` | `checkpoint_gs2097152.pt` |
| Submissão congelada | `submissions/e0_seed1_final` | `submissions/e2_seed1_final` |
| Tempo de treino | 5.275,70 s | 5.295,72 s |
| Saldo, últimos 100 episódios de treino | −2,24 | −1,35 |
| Bônus, últimos 100 episódios | 0 | +0,967 |
| Retorno, últimos 100 episódios | −2,24 | −0,383 |

Os tempos acima excluem a avaliação automática posterior. GPU RTX 4060 Ti 8 GB,
imagem `t-zero-gfootball:gpu`. SHA-256 do checkpoint E0:
`43dbea2e0246313aa474140026f84ed264a7543ca1e6b1e5b3374cb910f785a9`.
SHA-256 do checkpoint E2:
`acd62fe0282d326ede228f2bd50b62844987f4c610f29ca86ff542f867967e6a`.

A motivação e os hiperparâmetros completos estão no
[protocolo E2](experimento-e2.md). O bônus paga +0,1 por faixa nova, até dez
faixas por episódio; o primeiro gol também paga as faixas restantes. Portanto,
bônus próximo de 1 não comprova dez avanços distintos nem finalização aprendida.
O retorno com bônus não é comparável diretamente ao retorno de E0.

![Treino e decomposição da recompensa](../results/e2_vs_e0/analysis/training.png)

## Protocolo de avaliação

- Checkpoints finais fixados antes das partidas, sem seleção retrospectiva pelo placar.
- Argmax nas duas políticas; não houve amostragem de ações nesta comparação.
- 20 seeds de ambiente, `2026102600` a `2026102619`, distintas de D1. Cada modelo
  enfrenta random e builtin em ambos os lados: 40 partidas por modelo/adversário.
- Mais 40 confrontos diretos E2 × E0, nas mesmas 20 seeds e ambos os lados.
- Total concluído: 200 partidas completas. `arena.match.play_match`, `RemoteAgent`
  e limites oficiais; quatro workers. O runner registra 3.001 chamadas por partida,
  sem corte manual, no cenário oficial de 3.000 passos.
- A âncora random recebe a mesma seed em cada par. Ela controla um jogador;
  os companheiros continuam usando a IA. Builtin controla seu time pela IA.
- Agenda embaralhada com RNG 2601 e salva antes da execução, com SHA-256 de todos
  os arquivos das submissões. Resultados individuais são persistidos a cada jogo.
  Retomar exige agenda e hashes iguais e só executa jogos pendentes.
- A comparação usa apenas placar. Jogos do verificador, vídeo diagnóstico e
  avaliações E0/D1 anteriores são separados dos 200 jogos.

Dados: `results/e2_vs_e0/schedule.json` e `matches.jsonl`. O pareamento controla
seed inicial e lado; não produz trajetórias idênticas depois que as ações diferem.

E2 passou em `arena.check`: 600/600 ações reproduzidas, pasta de 1,4 MB,
carregamento de 1,90 s e inferência média de 0,15 ms, dentro dos limites oficiais.
Registro: `results/e2_vs_e0/check_e2.json`. E0 já tinha passado no mesmo verificador.

## Resultados na arena

| Adversário | Agente | Jogos | V | E | D | Gols pró–contra | Saldo/jogo | Pontos/jogo |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| random | E0 | 40 | 16 | 24 | 0 | 17–0 | +0,425 | 1,800 |
| random | E2 | 40 | 21 | 19 | 0 | 32–0 | +0,800 | 2,050 |
| builtin | E0 | 40 | 0 | 6 | 34 | 0–67 | −1,675 | 0,150 |
| builtin | E2 | 40 | 1 | 7 | 32 | 14–71 | −1,425 | 0,250 |
| E0 | E2 | 40 | 11 | 29 | 0 | 11–0 | +0,275 | 1,550 |

Pontos: vitória 3, empate 1, derrota 0. Não juntar estas linhas com os resultados
anteriores de E0/D1: são agendas distintas. Contra builtin, E2 marcou mais, mas
também sofreu mais gols (71 contra 67); não há evidência de melhora defensiva.

![Comparação dos placares](../results/e2_vs_e0/analysis/comparison.png)

### Diferenças pareadas e incerteza

Para cada seed, calculamos a diferença E2 menos E0, agregando os dois lados.
Reamostramos os 20 blocos de seed 10.000 vezes, RNG 2602, e usamos os percentis
2,5 e 97,5%. Os intervalos abaixo são exploratórios, sem correção por múltiplas
métricas, e condicionados a estes checkpoints.

| Adversário | Diferença de saldo/jogo | IC95% | Diferença de pontos/jogo | IC95% |
|---|---:|---|---:|---|
| random | +0,375 | [+0,050; +0,725] | +0,250 | [−0,200; +0,700] |
| builtin | +0,250 | [−0,250; +0,800] | +0,100 | [−0,125; +0,375] |

![Intervalos das diferenças](../results/e2_vs_e0/analysis/paired_effects.png)

Contra random, há evidência de maior saldo nesta comparação, mas a diferença
de taxa de vitória (+12,5 pontos percentuais; IC95% [−10; +35]) permanece incerta.
Contra builtin, os intervalos de saldo e pontuação incluem zero. Uma vitória
em 40 jogos não demonstra uma política competitiva contra esse adversário.
O bootstrap de vitórias, com um evento em E2 e nenhum em E0, tem pouca informação
sobre eventos raros; não usar o limite zero como prova de ausência de risco.

### Dependência do lado

No confronto direto, E2 fez **10V/10E/0D à esquerda** e **1V/19E/0D à direita**.
Contra random, fez 13V/7E à esquerda e 8V/12E à direita. Contra builtin,
1V/3E/16D à esquerda e 0V/4E/16D à direita. São 20 jogos em cada linha implícita;
os detalhes de ambos os agentes estão em `analysis/by_side.csv`.

Essa assimetria limita a interpretação do agregado. A avaliação não isolou sua
causa: lado, condições iniciais e dinâmica do jogo podem contribuir. Não atribuir
automaticamente a diferença a um erro de espelhamento ou a uma estratégia aprendida.

## Comportamento observado

| Adversário | Agente | Pedidos de passe | Passes com posse | Pedidos de chute | Chutes com posse | Passos com posse do jogador controlado |
|---|---|---:|---:|---:|---:|---:|
| random | E0 | 0 | 0 | 13.673 | 2.911 | 34,34% |
| random | E2 | 75 | 0 | 0 | 0 | 53,55% |
| builtin | E0 | 0 | 0 | 13.198 | 1.004 | 29,83% |
| builtin | E2 | 2.411 | 0 | 0 | 0 | 42,49% |
| E0 | E2 | 989 | 0 | 0 | 0 | 54,36% |

Cada linha contém 120.040 chamadas de ação. A posse é consultada antes da ação:
o time observado possui a bola e seu dono é o jogador ativo. É uma fração dos
passos de controle, não a estatística oficial de posse do time. Pedidos repetidos
durante animações podem inflar os números; os dados não medem passes concluídos.

![Distribuição de comandos](../results/e2_vs_e0/analysis/actions.png)

O E2 concentra comandos em deslocamento à direita, na referência de ataque do
agente, e passa mais tempo com a bola. Isso é compatível com a hipótese de que o
bônus favoreceu condução/posse, mas não demonstra sozinho progressão eficiente.
Os 3.475 pedidos de passe nos 120 jogos de E2 ocorreram sem posse naquele instante;
não há evidência de que tenha aprendido a passar com a bola. Nenhum desses jogos
teve comando `shot` do E2, embora seu time tenha marcado gols. O placar do time
inclui toda a dinâmica do simulador e companheiros controlados pela IA; estas
contagens não identificam quem marcou nem o mecanismo de cada gol.

### Vídeo separado

[Partida completa E2 × builtin](../videos/e2_seed1_final/vs_builtin.mp4), seed
2026102600, E2 à esquerda: 0–1, 3.001 passos, 1.230 com posse do jogador controlado,
156 pedidos de passe sem posse e nenhum chute. Em 163 passos, o jogador ativo
estava próximo à lateral (`abs(y) > 0,38`). Trajetória e resumo em
`results/e2_vs_e0/diagnostic_builtin/`.

![Quadros do vídeo](../results/e2_vs_e0/diagnostic_builtin/frames.jpg)

A partida sem vídeo da agenda com essa mesma seed/lado terminou 1–1. Portanto,
o vídeo é outra execução diagnóstica, não uma reprodução exata daquela partida.
A causa da divergência não foi isolada; não atribuí-la automaticamente à
renderização. O vídeo não entra nas tabelas nem nos intervalos acima.

## Próximo experimento motivado pelos dados

O avanço observado justifica manter E2 como candidato; os zeros em chute e passe
com posse motivam testar **currículo de finalização**, seguido de 5_vs_5, contra
um controle com treino direto e o mesmo orçamento total, incluindo o pré-treino.
Manter inicialmente rede, observação, regra argmax e shaping fixos para isolar o
currículo. Não adicionar simultaneamente bônus de passe, self-play e nova rede.

Antes de promover uma configuração a agente final, repetir E0/E2 com outras seeds
de treino e avaliar com novas seeds de partidas. Medir saldo, pontos, gols e ações
com posse, sempre em ambos os lados. Esta etapa concluiu apenas a avaliação E2;
nenhum treino adicional foi iniciado.

## Reproduzir a avaliação e a análise

No contêiner do projeto:

```text
python scripts/compare_football_models.py --baseline submissions/e0_seed1_final --candidate submissions/e2_seed1_final --out results/e2_vs_e0 --workers 4
```

Com NumPy e Matplotlib instalados:

```text
python scripts/summarize_model_comparison.py --results results/e2_vs_e0 --baseline-run runs/ppo_football_baseline/GFootball-5_vs_5-v0__a1ff80e299ee70c4__1__20261024_093226 --candidate-run runs/ppo_football_shaping/GFootball-5_vs_5-v0__fcaacbd5b02534fd__1__20261024_192021
```

O analisador exige os 200 IDs únicos, correspondência com a agenda, jogos
completos, ausência de forfeit e consistência do placar com o lado controlado.
Saídas: `analysis/summary.json`, `summary.csv`, `actions.csv`, `by_side.csv` e quatro figuras.
O analisador passou nas verificações dos 200 jogos; as quatro figuras foram
inspecionadas. A retomada reconheceu `0 games remaining; 200 saved`, validando
novamente agenda e hashes sem repetir partidas. Código desta etapa preservado
em `logs/source-e2-evaluation-complete-20261024.zip`.

## Limites da comparação

Há uma seed de treino por configuração. Os intervalos por seed de ambiente
medem variação dos jogos desses dois checkpoints, não a variabilidade de treinar
PPO novamente. As seeds de avaliação pertencem a uma avaliação de desenvolvimento;
a avaliação final da entrega deve usar outras seeds e adversários reservados.

As curvas de treino usam seleção estocástica durante a coleta; a arena usa
argmax. Por isso, diferenças entre curva e arena não são diretamente uma falha
de medição. Pedidos de passe/chute registrados antes de `env.step` também não
equivalem a passes concluídos ou finalizações efetivas.
