# E5 — resultado da máscara conservadora

Treino concluído em 29/10/2026 às 17:36 (Brasília); avaliação e resumo concluídos
às 17:57. Protocolo: `experimento-e5.md`. Uma seed de treino, quatro ambientes,
2.097.152 slots, 2.096.456 interações reais, 696 episódios; 5.583,10 segundos
(93,05 minutos). Houve sobreposição inicial com D3: tempo não é benchmark isolado.

Run `e5_mask_seed1_masked/GFootball-5_vs_5-v0__2cb4d1ab22a12977__1__20261029_190308`.
Checkpoint final `checkpoint_gs2097152.pt`, SHA256
`a2ac9c23fb8eb9829509e09fe798ec904001fc0e98bcc697c82ad6f6559ebaa0`.
Cinco checkpoints recentes preservados. Exportação
`submissions/e5_mask_seed1_masked`: PASS, 600/600 ações reproduzidas, média
de inferência 0,32 ms. A pausa e retomada haviam sido verificadas em smoke.

## Resultados de jogo

280 partidas completas, sem forfeit. Vinte seeds novas de ambiente, ambos os
lados. Controle E4 com mesmo orçamento e demais hiperparâmetros; E2 como referência.

| Agente | Adversário | V/E/D | Gols pró–contra | Saldo/jogo |
|---|---|---|---|---:|
| E4 | random | 17/21/2 | 25–3 | +0,550 |
| E5 | random | 15/25/0 | 20–0 | +0,500 |
| E4 | builtin | 0/10/30 | 24–79 | −1,375 |
| E5 | builtin | 1/8/31 | 9–86 | −1,925 |
| E5 | E4 | 10/24/6 | 18–12 | +0,150 |
| E4 | E2 | 4/32/4 | 7–5 | +0,050 |
| E5 | E2 | 4/25/11 | 8–17 | −0,225 |

Diferença de saldo E5−E4, IC95% exploratório em blocos de seed: random −0,050
[−0,350; +0,275]; builtin −0,550 [−1,225; +0,150]; E2 −0,275
[−0,575; +0,001]. Não mede incerteza entre diferentes treinos.

O candidato E5 não pediu chute ou passe com posse nos 160 jogos em que foi
instrumentado, inclusive contra E4. Isso não significa ausência de gols ou de
ações da IA que controla seus companheiros. A máscara conservadora não resolveu
o comportamento alvo neste piloto. A vantagem pontual no confronto direto com E4
não se traduziu em melhora geral contra os adversários fixos. Não promover E5
como melhor agente e não afirmar que máscaras em geral são ineficazes.

## Interpretação e próxima hipótese

D3 mostrou que as probabilidades de chute/passe do E4 já eram muito baixas com
posse, inclusive perto do gol. E5 alterou disponibilidade, não incentivo por
participar da jogada, e o comportamento desejado não apareceu no argmax final.
Essa combinação justifica investigar atribuição de recompensa e preservação das
habilidades do currículo; não prova que uma dessas mudanças resolverá o problema.

Próxima intervenção planejada: validar por trajetórias/replays o detector de
passes, chutes e contribuição para gols, antes de testar recompensa contextual
ou redistribuição de crédito inspirada no DB-Football. Usar controle com orçamento
igual e uma intervenção por vez. Não combinar imediatamente gamma, vários
jogadores e self-play. Nenhum novo treino dessas intervenções foi iniciado aqui.

Dados brutos, tabelas e gráficos: `results/e5_mask_seed1/analysis/`.
Painel local restaurado: http://127.0.0.1:8769/.

![Comparação](../results/e5_mask_seed1/analysis/comparison.png)

![Incerteza](../results/e5_mask_seed1/analysis/paired_effects.png)
