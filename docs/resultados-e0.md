# E0: avaliação do primeiro baseline — 24/10/2026

O baseline supera a âncora random nesta amostra, mas não marca contra builtin.
Há forte concentração em poucas ações, ausência de comandos de passe e muitos
pedidos de chute sem posse. Ainda não há evidência de um agente competitivo.

## Agente e protocolo

- Run: `GFootball-5_vs_5-v0__a1ff80e299ee70c4__1__20261024_093226`.
- PPO, seed de treino 1, simple115v2, um jogador, recompensa `scoring`.
- 2.097.152 passos do loop / 2.096.456 interações reais; treino de 87 min 56 s.
- Checkpoint: `checkpoint_gs2097152.pt`; submissão: `submissions/e0_seed1_final`.
- SHA-256 do checkpoint: `43dbea2e0246313aa474140026f84ed264a7543ca1e6b1e5b3374cb910f785a9`.
- Inferência determinística: ação de maior probabilidade. Demais jogadores são IA.
- `arena.check`: **PASS**, 600/600 ações reproduzidas, 1,4 MB, carregamento 1,83 s,
  inferência média 0,15 ms (limite 20 ms). Nenhum forfeit no torneio.
- Torneio oficial: 20 partidas por adversário, dez em cada lado, sem corte de
  duração. O runner registrou 3.001 passos por partida. Seeds e placares em
  `results/e0_seed1_final/tournament/matches.jsonl`.

## Resultados

| Adversário | Jogos | Vitórias | Empates | Derrotas | Gols pró–contra | Vitória, IC95% Wilson |
|---|---:|---:|---:|---:|---:|---:|
| random | 20 | 9 | 11 | 0 | 9–0 | 45%; 25,8–65,8% |
| builtin | 20 | 0 | 3 | 17 | 0–37 | 0%; 0–16,1% |

![Resultados E0](../results/e0_seed1_final/analysis/results.png)

Foram executadas 60 partidas no torneio: 40 envolvendo E0 e 20 entre as âncoras.
Jogos do verificador, vídeos e partidas entre âncoras não entram na tabela acima.
Random controla só um jogador aleatoriamente; seus outros jogadores usam IA.

Esta amostra envolve apenas uma seed de treinamento. Os intervalos descrevem a
incerteza da proporção de vitórias por partida, não a variação entre treinos.
Zero vitórias observadas não prova chance verdadeira zero. A avaliação não é
pareada entre candidatos e não demonstra ganho em relação à política inicial,
que não foi avaliada na mesma agenda. E0 ficará congelado como referência.

## O que motivará as próximas mudanças

![Ações na arena](../results/e0_seed1_final/analysis/actions.png)

Nas **40 partidas**, o agente enviou **zero comandos de passe**. Contra random,
46,89% das ações foram `bottom_right` e 38,72% `release_sprint`; contra builtin,
foram 53,91% e 13,96%, respectivamente. A ação `sliding` representou 19,35% contra
builtin. Isto mede comandos, não eventos executados pelo motor. `release_sprint`
solta a corrida; não cancela necessariamente uma direção persistente.

Dois jogos separados foram gravados com trajetórias por passo:

| Diagnóstico | Seed | Placar E0 | Pedidos de chute sem posse / total | Pedidos de passe | Passos perto da lateral |
|---|---:|---:|---:|---:|---:|
| vs random | 2026102401 | 3–0 | 241/278 (86,7%) | 0 | 897/3001 (29,9%) |
| vs builtin | 2026102402 | 0–2 | 374/392 (95,4%) | 0 | 426/3001 (14,2%) |

Posse aqui significa `ball_owned_team == 0` e `ball_owned_player == active`,
observada antes da ação. Perto da lateral significa `abs(y) > 0.38` nas coordenadas
normalizadas do jogador ativo. Não é uma métrica oficial nem demonstra, sozinha,
que o agente esteja preso. A amostragem visual em seis momentos de cada vídeo
mostra presença perto da lateral em alguns trechos; as trajetórias quantificam a
frequência. Não inferir habilidade de passe dos companheiros a partir dos comandos
do único jogador controlado.

Vídeos completos: `videos/e0_seed1_final/vs_random.mp4` e `vs_builtin.mp4`.
Trajetórias, contagens e quadros: `results/e0_seed1_final/diagnostic_*`.

![Treino E0](../results/e0_seed1_final/analysis/training.png)

Retorno dos primeiros 100 episódios: −2,35; últimos 100: −2,24. A diferença pequena
e a curva oscilante não sustentam uma conclusão de melhora robusta. A média de
−1,4 da avaliação automática final veio de dez episódios separados e com política
determinística; não é diretamente comparável ao retorno estocástico do treino.
A entropia final foi 2,616 nats, frente a ln(19)=2,944 para a distribuição uniforme.
Isso indica que o treino não produziu uma distribuição concentrada numa única
ação, embora o argmax da submissão escolha um repertório pequeno nos estados
visitados na arena. As distribuições de estados também diferem.

## Próximos experimentos propostos, ainda não executados

1. **D1, diagnóstico sem novo treino:** comparar argmax e amostragem da política
   com exatamente os mesmos pesos, em uma agenda comum de seeds, ambos os lados
   e seeds de ação registradas. Motivo: contraste entre entropia no treino e ações
   concentradas na submissão. Medir placar, distribuição de ações e comandos com
   posse; repetir a amostragem para separar variância. Não presumir que amostrar
   melhora o desempenho. Manter E0 exportado imutável.
2. **E2, recompensa:** comparar `scoring,checkpoints` com `scoring`, mantendo rede,
   observação, orçamento de 2.097.152 passos, número de jogadores e hiperparâmetros.
   Iniciar do zero para comparação de custo; não continuar E0 mudando a recompensa.
   Motivo: zero gols contra builtin e pouca melhora no retorno. Hipótese: feedback
   intermediário de avanço facilita aprender a criar chances. Bônus de zonas não
   prova sucesso ofensivo e paga apenas uma vez por zona por episódio; medir gols
   e resultados na arena sem shaping, além de registrar as componentes da recompensa.
3. Se persistir repetição de comandos, testar observação com ações persistentes
   (E1) em uma ablação separada. Os dados atuais motivam investigar isso, mas não
   demonstram que a ausência dessa informação seja a causa do comportamento.

Para a comparação de treino principal, repetir baseline e variante em pelo menos
três seeds, selecionar candidatos em jogos de desenvolvimento e confirmar em
seeds novas. Não selecionar vencedor por recompensa com shaping ou por uma única
partida/vídeo. A prioridade imediata é D1, mais barato que um novo treino.

## Artefatos e reprodução

CSV e figuras: `results/e0_seed1_final/analysis/`. Dados do torneio:
`results/e0_seed1_final/tournament/`. Logs: `logs/check-e0-final.log`,
`logs/e0-tournament.log`, `logs/e0-video-random.log`, `logs/e0-video-builtin.log`.
Comandos e separação das amostras em [avaliacao-reproducivel.md](avaliacao-reproducivel.md).
Este documento é uma análise de desenvolvimento para alimentar o relatório final;
não é o PDF de entrega de seis páginas.
