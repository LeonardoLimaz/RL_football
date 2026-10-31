# Análise de DB-Football e cuju

Data: 29/10/2026. Análise de documentação e código; nenhuma instalação,
migração ou rodada de treino foi executada nesta análise. Ganhos externos são
relatos dos autores, não resultados medidos no nosso hardware.

Revisões consultadas:

- DB-Football: `a89b2c230e68e37752be6bb912c39d87796039da`.
- cuju: `a3a8ec3d111126ebbdc6e1048daabdba3c58a572`.

## Ponto de partida e conclusão

Nosso agente usa PPO, um jogador controlado, 19 ações, `simple115v2`, ator e
crítico MLP 2×256 e recompensa `scoring,checkpoints`. O E3 terminou com 280
partidas: currículo contra builtin fez 3V/7E/30D; controle direto, 2V/8E/30D.
A diferença de saldo foi +0,15 por jogo, IC95% exploratório [-0,375; +0,675].
Não há evidência clara de superioridade do currículo nesta única seed de treino.
Dados: `results/e3_curriculum_seed1/analysis/`.

Nas contagens do agente acompanhado, os dois finais não solicitaram passes ou
chutes enquanto o jogador controlado tinha posse. Isso não equivale a zero
finalizações reais da equipe. O diagnóstico da primeira fase do currículo teve
140 pedidos de chute com posse e sucesso em 20/20 episódios, mas em outro cenário.
Ainda precisamos avaliar todos os checkpoints nos mesmos cenários antes de
atribuir a diferença a esquecimento.

DB-Football oferece hipóteses para melhorar a aprendizagem; cuju oferece um
simulador potencialmente mais rápido para testar essas hipóteses. A prioridade
proposta é diagnóstico, observação ampliada, máscara conservadora, horizonte de
recompensa e adversários variados. O benchmark de cuju pode anteceder novos
treinos longos, desde que mantenha a arena original como avaliação externa.

## 1. O que aproveitar do DB-Football

### Complemento após D2/E4 — atribuição de crédito

A leitura adicional da mesma revisão encontrou `credit_reassign` em
[`rollout_func.py`](https://github.com/Shanghai-Digital-Brain-Laboratory/DB-Football/blob/a89b2c230e68e37752be6bb912c39d87796039da/light_malib/rollout/rollout_func.py).
O worker passa a configuração e, antes de enviar os dados de treino, acrescenta
recompensa ao jogador e ao instante associados aos eventos identificados pelo
GameGraph. No exemplo, `goal` e `assist` valem 0,2. O detector de assistência em
`env.py` procura o último passe anterior ao gol, verificando equipe e jogador;
é uma heurística, não validação oficial de assistência. A indexação player−1
pressupõe controle dos jogadores de linha e não pode ser copiada diretamente
para nosso controle dinâmico de um jogador.

Outra diferença: o `get_reward` do ambiente substitui a recompensa do motor pelo
resultado do rewarder. Na configuração consultada, `preprocess_score=0`,
`goal_reward=5` e `yellow_reward=5`; os demais termos estão zerados. Assim,
`rewards: scoring, checkpoints` na configuração do motor não significa que o
bônus por faixas chegue ao aprendizado. O gol tem peso ±5, além dos ajustes por
cartão e redistribuição de crédito. `shot_reward=0`: não há bônus por simplesmente
apertar chute nesse exemplo. Recompensar eventos, após validar o detector, é uma
ablação futura separada de máscaras/gamma.

E4 implementou apenas parte das ideias de observação e não reproduz integralmente
o encoder deles. D2 confirmou a queda de probabilidade de chute nas mesmas
observações; E4 não demonstrou melhora geral no painel. Ver os dados e protocolos
mais recentes em `resultados-d2.md` e `experimento-e5.md`.

### Observação com informações relevantes para decidir

O [encoder para 5v5](https://github.com/Shanghai-Digital-Brain-Laboratory/DB-Football/blob/a89b2c230e68e37752be6bb912c39d87796039da/light_malib/model/gr_football/basic_5/encoder_basic.py)
explicita posição relativa e distância da bola ao jogador, velocidade, função,
cansaço, sprint/drible ativos, distâncias a jogadores e jogadores mais próximos.
O [encoder ampliado](https://github.com/Shanghai-Digital-Brain-Laboratory/DB-Football/blob/a89b2c230e68e37752be6bb912c39d87796039da/light_malib/envs/gr_football/encoders/encoder_enhanced.py)
também inclui relógio, placar, cartões e o vetor de ações persistentes.

Nosso vetor não contém placar, relógio, funções, cansaço ou ações persistentes,
conforme `docs/gfootball-environment.md`. A arena entrega as observações raw,
portanto esses dados estão disponíveis também na submissão.

Proposta: um encoder próprio e único para treino e arena, inicialmente com
`simple115v2` mais ações persistentes, posse do jogador ativo, relógio, placar,
cansaço e relações espaciais relevantes. Distância/ângulo ao gol e pressão do
defensor mais próximo são extensões propostas por nós, não uma descrição literal
de todos os campos do repositório. Normalizar escalas explicitamente e definir
presença/padding para cenários com jogadores ausentes.

Hipótese: reduzir a dificuldade de inferir quem está com a bola, como se posicionar
e quais comandos continuam ativos. Não há prova de que a observação atual seja a
causa da ausência de chutes. Manter recompensa, MLP, adversário e orçamento no
primeiro teste. Como muda a entrada, comparar novos treinos desde o início com
controle equivalente; não carregar diretamente pesos incompatíveis do E2/E3.

### Máscara de ações

O mesmo encoder gera disponibilidade de ações; a
[política](https://github.com/Shanghai-Digital-Brain-Laboratory/DB-Football/blob/a89b2c230e68e37752be6bb912c39d87796039da/light_malib/algorithm/mappo/policy.py)
aplica a máscara aos logits antes de construir a distribuição categórica.
Há regras para proximidade/posse da bola, liberação de comandos persistentes,
bolas paradas e região do campo. Algumas são restrições táticas: bloquear chute
fora de determinada região e passes altos/longos perto do gol.

Proposta: testar primeiro uma máscara conservadora, após observar frequências
e efeitos das ações. Exemplo simples: liberar sprint quando sprint não está ativo
não muda esse estado. Restrições de passe/chute devem considerar bola próxima,
disputa e primeira finalização, sem exigir cegamente posse registrada no frame
anterior. Não começar proibindo todas as finalizações de longa distância.

A máscara precisa ser idêntica na coleta, no cálculo das probabilidades do PPO
e na submissão. Guardar as máscaras do rollout ou reconstruí-las dos mesmos
dados. Aplicá-la somente no torneio mudaria a política avaliada.
Ela reduz escolhas inúteis; não obriga a aprender passes ou chutes.

### Horizonte de recompensa e normalização do crítico

A [configuração de liga](https://github.com/Shanghai-Digital-Brain-Laboratory/DB-Football/blob/a89b2c230e68e37752be6bb912c39d87796039da/light_malib/expr/gr_football/expr_10_vs_10_seq_league.yaml)
usa gamma 1,0 no agente principal e 0,9995 no exploiter, além de normalização de
features e PopArt. Nossa configuração usa gamma 0,99. Para uma recompensa 300
passos adiante, os fatores são aproximadamente 0,049 e 0,861 para 0,99 e 0,9995.
Isso descreve o desconto, não o horizonte completo de aprendizagem: GAE,
bootstrapping, rollout e qualidade do crítico também importam.

Proposta: ablação isolada de gamma 0,99 versus 0,995/0,999, mantendo o restante.
O motivo é o possível conflito entre bônus imediato de avanço e gols distantes;
ainda não foi demonstrado que esse seja o gargalo. Observar retorno sem shaping,
erro do crítico e saldo na arena. PopArt é um candidato posterior se a escala
dos alvos variar e o crítico ficar instável, especialmente com adversários ou
recompensas diferentes. Não copiar toda a tabela de hiperparâmetros de 11v11.

### Self-play com diversidade de adversários

O projeto organiza populações, históricos e matrizes de confronto. Há um
[solver PFSP](https://github.com/Shanghai-Digital-Brain-Laboratory/DB-Football/blob/a89b2c230e68e37752be6bb912c39d87796039da/light_malib/framework/meta_solver/pfsp.py),
embora a configuração de exemplo consultada selecione `nash`.

Proposta: começar com uma mistura pequena e explícita de builtin e snapshots
congelados E2/E3 e de futuros candidatos. Manter versões antigas para reduzir
especialização e ciclos de derrotas; atualizar probabilidades após avaliações,
com probabilidade mínima para preservar diversidade. Comparar com treino apenas
contra builtin pelo mesmo orçamento. Separar painel de seleção e seeds finais.
Uma liga completa com exploiters e PSRO tem custo maior e fica para depois.

### Multiagente e instrumentação

IPPO/MAPPO e compartilhamento de política são referências úteis para controlar
os quatro jogadores de linha. A arena local permite 1–4 jogadores e conserva
goleiros na IA. Primeiro comparar um jogador versus quatro com política
compartilhada; depois considerar um crítico centralizado. MAPPO não é uma
melhoria automática do nosso caso atual de um jogador. Contar separadamente
passos de ambiente e amostras por jogador, além de tempo e custo de inferência.

O [módulo de estatísticas](https://github.com/Shanghai-Digital-Brain-Laboratory/DB-Football/blob/a89b2c230e68e37752be6bb912c39d87796039da/light_malib/envs/gr_football/stats_basic.py)
acompanha sequências de posse para estimar passes bons/ruins, chutes,
interceptações e perdas. São heurísticas a validar por replays, não eventos
oficiais infalíveis. Podemos melhorar nosso diagnóstico com comandos, contato
efetivo, destinatário, perda/recuperação, distância ao gol e resultado da jogada.
Isso evita confundir intenção de ação com execução bem-sucedida.

O [rewarder](https://github.com/Shanghai-Digital-Brain-Laboratory/DB-Football/blob/a89b2c230e68e37752be6bb912c39d87796039da/light_malib/envs/gr_football/rewarder_basic.py)
contém vários termos opcionais, mas a configuração consultada deixa muitos em
zero, inclusive `shot_reward`. A existência de uma função não comprova seu
benefício. Não recomendo bônus por apertar chute/passe: pode aumentar comandos
sem melhorar jogo. Se necessário, testar eventos contextualizados, após validar
o detector e mantendo o placar como objetivo principal de avaliação.

O [README](https://github.com/Shanghai-Digital-Brain-Laboratory/DB-Football/blob/a89b2c230e68e37752be6bb912c39d87796039da/README.md)
relata vitória sobre hard bot em 11v11 e reconhece exploração de falhas do builtin.
Isso reforça a necessidade de vários adversários. A configuração examinada tem
100 workers e oito trainers: não é um orçamento transplantável para nossa GPU.
Ela usa MLP e `use_rnn: False`; não há motivo, com base apenas nela, para trocar
imediatamente nossa rede por LSTM ou Transformer.

## 2. O que aproveitar do cuju

### Mais experiência e avaliações por unidade de tempo

Cuju reimplementa a simulação em C++/CUDA com lotes de partidas em CPU ou GPU.
Não oferece por si só um agente melhor. Seu benefício esperado é permitir mais
seeds, ablações, partidas de avaliação e treino no tempo disponível.

O [benchmark publicado](https://github.com/AndreKoraleski/cuju/blob/a3a8ec3d111126ebbdc6e1048daabdba3c58a572/docs/performance.md)
relata, em 5v5 com quatro agentes por lado, 5.819 passos/s em 31 processos GRF,
38.497 em cuju CPU com 31 threads e 32.582 em uma RTX 4090 com 16.384 ambientes.
São taxas de simulação com ações aleatórias, não de um ciclo PPO completo.
Nesse benchmark a CPU cuju supera a GPU. Nosso caso atual tem um jogador e outra
CPU; nenhuma dessas taxas deve ser usada como previsão local.

Proposta: benchmark isolado de GRF atual, cuju CPU e cuju GPU, primeiro com a
mesma política, cenário, controle e recompensas. Medir simulação, coleta com
inferência e atualização PPO separadamente; depois comparar tempo total até um
nível fixo de desempenho. Experimentar tamanhos de lote conforme memória medida.
Uma comparação de velocidade não deve trocar simultaneamente o problema.

Na GPU, o número de ambientes não pode ser escolhido apenas pela memória das
observações. Há estado do simulador, reserva dos kernels, buffers PPO, ativações
e otimizador. Os autores medem cerca de 0,37 MiB por ambiente e uma reserva fixa
dos kernels de aproximadamente 8,9 GiB na 4090 da medição. Esse valor não é uma
medição da nossa 4060 Ti. Usar `memory_estimate`, incluindo `local_memory_bytes`,
e memória livre real; começar pequeno e evitar paginação para RAM no Windows.

### Compatibilidade precisa ser verificada na nossa instalação

A [equivalência declarada](https://github.com/AndreKoraleski/cuju/blob/a3a8ec3d111126ebbdc6e1048daabdba3c58a572/docs/exactness.md)
é com GRF 2.10.3, commit `3d9e754`, sem renderização, GCC/x86-64 Linux,
glibc 2.39/FMA. O commit do motor coincide com o registrado no nosso projeto,
mas nosso Dockerfile parte de Ubuntu 22.04, diferente da referência Ubuntu 24.04.
Portanto o commit sozinho não estabelece igualdade bit a bit.

Validar `python -m cuju.check` e comparações diretas com GRF usando seeds e ações
iguais, incluindo partidas completas, academies, resets, ambos os lados e
`scoring,checkpoints`. O primeiro verifica os digests do próprio cuju; não
substitui a segunda comparação. Para nosso NumPy 2.2.6, o BatchEnvironment
precisa de `numpy_legacy=False` para a precisão correspondente do shaping.

Se a compilação causar trajetórias diferentes, investigar a divergência e medir
transferência para a arena; não anunciar equivalência demonstrada. A avaliação
de seleção/final e `arena.check` permanecem na imagem original. A submissão pode
conter apenas encoder e política, sem depender do cuju.

### Integração correta com PPO, currículo e checkpoints

As [receitas](https://github.com/AndreKoraleski/cuju/blob/a3a8ec3d111126ebbdc6e1048daabdba3c58a572/docs/recipes.md)
explicam dois pontos críticos: os tensores retornados são reutilizados e devem
ser copiados para o rollout; o reset acontece no mesmo passo final, com
`final_observation` separada. Nosso PPO usa atualmente a semântica NEXT_STEP.
Um adaptador precisa preservar a modelagem de terminação/truncamento e o
bootstrap correto, sem incluir transições fictícias ou a observação reiniciada
no alvo terminal. A convenção de fim de partida deve ser documentada e não
alterada silenciosamente durante a migração.

Lotes muito grandes também alteram o número de atualizações por quantidade de
experiência e a memória do rollout. Preservar um comparativo de algoritmo antes
de ampliar paralelismo. Lotes com cenários/jogadores diferentes exigem máscaras
de presença, inclusive nas médias e perdas.

O suporte a cenários mistos permite testar manutenção de exercícios fáceis
durante 5v5, mas não prova que esse currículo será melhor. Primeiro fazer o
diagnóstico cruzado dos checkpoints E3. Para cenários customizados, consultar
as [diferenças e restrições](https://github.com/AndreKoraleski/cuju/blob/a3a8ec3d111126ebbdc6e1048daabdba3c58a572/docs/differences-from-grf.md),
pois nem todo script GRF é aceito pelo construtor de bundles.

O [estado completo de uma partida](https://github.com/AndreKoraleski/cuju/blob/a3a8ec3d111126ebbdc6e1048daabdba3c58a572/docs/states.md)
pode ser salvo/restaurado. Isso permitiria ampliar nossos checkpoints, que hoje
reiniciam partidas na retomada, e guardar situações ofensivas para diagnóstico.
O estado não inclui o gerador das próximas seeds: retomada integral ainda exige
rede, Adam, RNGs, sequência de seeds, contadores e estado do rollout, além das
partidas. Há também uma ressalva documentada do carregador de estados do GRF;
testar ida/volta antes de prometer retomada exata entre motores.

## 3. Ordem sugerida de experimentos

| Ordem | Experimento | Evidência necessária |
|---|---|---|
| 1 | Avaliar checkpoints E3 nos mesmos três cenários e observar probabilidades de chute/passe | Distinguir perda da habilidade, transferência e efeito do argmax |
| 2 | Benchmark e comparação de cuju em ambiente isolado | Compatibilidade observada, passos/s com política, memória e custo total |
| 3 | PPO com observação ampliada versus controle desde o início | Ganho em saldo/vitória e comportamento no 5v5, com orçamento igual |
| 4 | Máscara conservadora versus o mesmo encoder sem máscara | Menos comandos sem efeito sem perda de jogadas úteis |
| 5 | Ablação de gamma maior | Ganho no placar sem instabilidade do crítico |
| 6 | Mistura de builtin e snapshots versus builtin apenas | Robustez no painel de adversários, inclusive versões antigas |
| 7 | Quatro jogadores com política compartilhada; MAPPO se justificado | Ganho de coordenação/resultado que compense custo e complexidade |

Não executar todas as alterações juntas. Para candidatos principais, usar três
seeds de treino quando o orçamento permitir, lados alternados e seeds pareadas
de avaliação. Selecionar checkpoints em um painel e reportar resultado final
em outro. Medir partidas completas, W/E/D, gols/saldo, incerteza, ações e eventos
validados, passos reais, amostras por jogador, tempo e memória. Preservar o
verificador da arena e os requisitos de checkpoints/pausa/retomada.
