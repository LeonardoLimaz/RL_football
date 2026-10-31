# D1 — argmax versus amostragem com os mesmos pesos

Avaliação concluída em 24/10/2026: **160 partidas completas, nenhum forfeit**.
As duas submissões passaram no verificador oficial. Não houve novo treino.

**Decisão:** manter argmax como referência e avançar para uma mudança controlada
no aprendizado. Amostrar aumenta a variedade dos comandos, mas não resolve a
incapacidade de marcar contra builtin. Nesta amostra, piora o saldo contra ele.

## O que foi mantido igual

Checkpoint E0 `checkpoint_gs2097152.pt`, run
`GFootball-5_vs_5-v0__a1ff80e299ee70c4__1__20261024_093226`, seed de treino 1.
O ator, a observação simple115v2, as 19 ações e o controle de um jogador são iguais.
As duas pastas contêm o mesmo arquivo `actor.pt`, copiado byte a byte:

`b5e6aa08602e2ff725c967e223c22b4a2d0c223618da7c7a29d118f817ae64ad` (SHA-256).

Argmax escolhe o maior logit; amostragem usa `softmax` dos mesmos logits e
`torch.multinomial`, temperatura 1, sem máscara nem ajuste de probabilidades.
Um gerador CPU dedicado recebe uma seed registrada e reinicia a cada partida.

Validação prévia: logits eager/TorchScript consistentes, argmax igual à exportação
anterior em 600 observações do probe, reprodução de 600/600 ações em ambos os
verificadores (seed de amostragem 0 no probe). Um teste de 50 mil sorteios com
probabilidades 40/35/25% produziu 40,358/34,884/24,758%. Evidência em
`submissions/e0_d1/validation.json`. Inferência média no verificador: 0,14 ms
para argmax e 0,20 ms para amostragem, abaixo de 20 ms.

## Protocolo pareado

- Dez seeds do motor, `2026102500` a `2026102509`, com os dois lados para cada
  adversário. A âncora random recebe a mesma seed nos modos comparados.
- Por adversário: 20 jogos argmax e 60 com amostragem, divididos em três
  repetições de 20. Seed de ação: `710000 + 10*índice_da_seed_do_motor + repetição`.
- Agenda embaralhada com seed 24601 e gravada antes das partidas. Quatro workers;
  o mesmo runner `arena.match.play_match`, isolamento `RemoteAgent` e limites da arena.
- Cada partida executou 3.001 passos conforme o runner, sem truncamento manual.
- A trajetória muda depois que as ações diferem, mesmo com seeds iniciais iguais.
  Pareamento não significa observações idênticas durante a partida.
- Resultados do verificador e da avaliação E0 anterior não entram nesta análise.
  Os novos números argmax diferem dos anteriores porque a agenda de seeds é nova.

Agenda, hashes dos arquivos de submissão e resultados por jogo:
`results/d1_selection/schedule.json` e `matches.jsonl`. O runner salva cada jogo
concluído e recusa retomada se mudar a agenda ou qualquer arquivo da submissão.

## Resultados

| Adversário | Seleção | Jogos | V | E | D | Gols pró–contra | Saldo/jogo | Pontos/jogo |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| random | argmax | 20 | 6 | 14 | 0 | 7–0 | +0,350 | 1,600 |
| random | amostragem, repetição 0 | 20 | 8 | 9 | 3 | 13–4 | +0,450 | 1,650 |
| random | amostragem, repetição 1 | 20 | 11 | 9 | 0 | 16–2 | +0,700 | 2,100 |
| random | amostragem, repetição 2 | 20 | 8 | 10 | 2 | 14–3 | +0,550 | 1,700 |
| random | amostragem, total | 60 | 27 | 28 | 5 | 43–9 | +0,567 | 1,817 |
| builtin | argmax | 20 | 0 | 1 | 19 | 0–38 | −1,900 | 0,050 |
| builtin | amostragem, repetição 0 | 20 | 0 | 0 | 20 | 0–50 | −2,500 | 0,000 |
| builtin | amostragem, repetição 1 | 20 | 0 | 2 | 18 | 0–40 | −2,000 | 0,100 |
| builtin | amostragem, repetição 2 | 20 | 0 | 3 | 17 | 0–55 | −2,750 | 0,150 |
| builtin | amostragem, total | 60 | 0 | 5 | 55 | 0–145 | −2,417 | 0,083 |

Pontos: vitória 3, empate 1, derrota 0. As linhas totais de amostragem agregam as
repetições acima; não são jogos adicionais. Compare taxas/médias, não totais entre
20 e 60 jogos.

![Comparação](../results/d1_selection/analysis/comparison.png)

## Incerteza e interpretação

Calculamos a diferença amostragem menos argmax dentro de cada seed de ambiente,
agregando ambos os lados e as três repetições. Depois reamostramos os **dez blocos
de seed**, 10 mil vezes, com RNG 4242. Assim, a mesma partida argmax não é contada
três vezes como evidência independente. IC95% percentil, sem correção por múltiplas
métricas; análise exploratória, condicionada a este único checkpoint.

| Adversário | Diferença de saldo/jogo | IC95% | Diferença de pontos/jogo | IC95% |
|---|---:|---|---:|---|
| random | +0,217 | [−0,050; +0,483] | +0,217 | [−0,250; +0,650] |
| builtin | −0,517 | [−0,967; −0,100] | +0,033 | [−0,067; +0,117] |

![Diferenças pareadas](../results/d1_selection/analysis/paired_effects.png)

Contra random, a taxa observada de vitória passa de 30% para 45%, mas o IC95% da
diferença é [−10,0; +36,7] pontos percentuais. A amostra não confirma uma vantagem
consistente. Contra builtin, o saldo piora cerca de meio gol por partida e não
houve gol marcado em nenhum modo; a pequena diferença em empates não sustenta
melhoria de pontuação. Não interpretar a ausência de vitórias como probabilidade
real zero. O bootstrap da diferença de vitórias contra builtin é degenerado
([0; 0]) porque todos os jogos observados tiveram zero vitórias; ele não consegue
estimar a incerteza de eventos nunca observados e não deve embasar equivalência.

Há apenas dez blocos de ambiente e uma seed de treino. Os intervalos não medem a
variação de um PPO treinado novamente nem generalizam automaticamente a outros
adversários. Mais partidas e seeds de treino podem alterar as estimativas.

## O que aconteceu com os passes e chutes

| Adversário | Seleção | Pedidos de passe | Pedidos de passe com posse | Passes com posse / 1.000 passos | Chutes com posse / 1.000 passos |
|---|---|---:|---:|---:|---:|
| random | argmax | 0 | 0 | 0,00 | 44,02 |
| random | amostragem | 9.217 | 688 | 3,82 | 6,39 |
| builtin | argmax | 0 | 0 | 0,00 | 6,95 |
| builtin | amostragem | 9.127 | 391 | 2,17 | 4,19 |

Posse é verificada antes da ação: o time observado possui a bola e seu dono é o
jogador ativo. Estes são **pedidos de ação**, não passes concluídos ou finalizações
reais. Repetir chute com posse durante animações pode inflar a contagem; o valor
alto do argmax contra random não prova melhor qualidade ofensiva. Companheiros
controlados pela IA também contribuem para o placar.

A amostragem eliminou a ausência absoluta de comandos de passe, mas só 7,46% dos
pedidos contra random e 4,28% contra builtin ocorreram com posse. Portanto,
diversidade de ação por si só não equivale a coordenação ou aprendizado de passe.

## Decisão para o projeto

Preservar E0 argmax como baseline e D1 amostragem como resultado de ablação. Não
substituir o agente final apenas porque a amostragem pede mais passes. O diagnóstico
mostra que a regra de seleção contribui para a concentração dos comandos, mas
alterá-la não basta para resolver o ataque contra builtin.

O próximo treino proposto é **E2**, `scoring,checkpoints` versus `scoring`, do zero,
mantendo rede, observação e orçamento. A ausência de gols nas duas seleções motiva
a hipótese de que feedback intermediário ajude a aprender progressão ofensiva.
É uma hipótese a testar, não uma causa já demonstrada. Medir desempenho na arena
sem shaping, manter comparação com E0 e repetir seeds antes de escolher vencedor.
Currículo e observação ampliada permanecem ablações posteriores, sem misturar todas
as mudanças no mesmo run. Nenhum novo treino foi iniciado nesta etapa.

## Reprodução e arquivos

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm -T gfootball python -u scripts/compare_action_selection.py --submissions submissions/e0_d1 --out results/d1_selection --workers 4
.venv\Scripts\python scripts/summarize_d1.py --results results/d1_selection
```

O primeiro comando retoma apenas jogos pendentes; se já terminou, não joga de novo.
Para nova amostra, altere a agenda em uma cópia versionada do código e use uma
pasta de resultados nova. O segundo comando valida todas as 160 condições antes
de gerar tabelas e figuras. A agregação pareada também foi verificada com dados
sintéticos de efeito conhecido +1 gol; esses dados não entram nos resultados.

- Preparação: `scripts/prepare_d1_exports.py`.
- Submissões: `submissions/e0_d1/argmax` e `submissions/e0_d1/sampling`.
- Evidência de compatibilidade: `results/d1_selection/check_argmax.json` e `check_sampling.json`.
- Dados e figuras: `results/d1_selection/analysis/summary.csv`, `summary.json` e PNGs.
- Log: `logs/d1-comparison.log`.
- Pesos, logs e resultados são ignorados pelo Git; precisam de backup próprio.

Este documento registra um experimento de desenvolvimento para o relatório final;
não é o PDF de entrega.
