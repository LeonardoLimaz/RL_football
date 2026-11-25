# Futebol RL — projeto da equipe

Base independente das atividades anteriores, clonada de
[BrunoBSM/t-zero-learning](https://github.com/BrunoBSM/t-zero-learning),
commit `6729aa1cf97aebd7be3b774b0462755210f247f3` em 23/10/2026.
As alterações locais completam o PPO discreto e acrescentam retomada e monitoramento.

## Evidência disponível

**O último E da série e agente escolhido para o torneio é o [E11](entrega/e11_final/).** A sequência após E9 inclui a [imitação no E10](docs/experimento-e10.md), a [liga de adversários da frente C](docs/relatorio-frente-c.md) e o [relatório do E11 com os resultados da integração e das investigações posteriores](docs/integracao-e-resultados-finais.md).

**Snapshot publicado em 31/10/2026:** veja o [guia de execução](docs/guia-execucao.md)
e o [estado consolidado](docs/estado-publicado.md). E9 concluiu os dois braços,
avaliações e verificadores. Ambos selecionaram `gs0` (modelo inicial E8);
não houve melhora demonstrada pelo critério de seleção. Os parágrafos abaixo
preservam o registro cronológico de início e evolução dos experimentos.

**D7 → E9, autorizado em 31/10/2026:** [diagnóstico e protocolo](docs/resultados-d7-e9.md).
Oito jogos pareados mostraram 421 oportunidades de chute sem uso por argmax;
amostragem emitiu passes, mas não alcançou a região de finalização. Quatro
intervenções apoiaram influência causal dos passes selecionados; não provaram
passes úteis. E9 compara duas continuações E8: controle vs potencial de ataque
e redução gradual da regularização de entropia, com população congelada comum.
Run `runs/experiments/e9_db5_seed97`; monitor 8773; 2.097.152 passos
adicionais por braço e comparação final independente. Nenhum E8 foi sobrescrito.
Iniciado em 31/10 às 06:12 (Brasília), após smoke completo dos dois braços,
retomada e verificador oficial PASS. Container `futebol-rl-e9-db5-seed97`;
fonte arquivada em `logs/source-e9-start-20261031.zip`; metadados em
`logs/active-training-e9.json`. Controle executa primeiro, ataque em seguida.

**E8 — mudança estrutural autorizada em 30/10/2026:** nova base compartilhada
para quatro jogadores, treino direto no 5×5, encoder/máscaras basic_5 do
DB-Football, LayerNorm, PopArt, gamma alto e população de adversários.
Ver [protocolo E8](docs/experimento-e8.md). E0–E7 permanecem preservados.
O conjunto será comparado primeiro; nenhuma melhora é presumida.
O preflight passou (6 testes, retomada 2048 → 8192 e arena.check PASS).
Execução principal iniciada às 16:46 (Brasília): `runs/e8_db5_seed83`,
container `futebol-rl-e8-db5-seed83`, monitor http://127.0.0.1:8772/.
Arquivo de fonte: `logs/source-e8-start-20261030.zip`; metadados e PID em
`logs/active-training-e8.json`. Meta: 5.242.880 transições reais; checkpoints
a cada 16.384, marcos permanentes/avaliação a cada 524.288. Pausa via STOP
e retomada estão documentadas no protocolo E8.
E8 concluiu em 30/10 às 20:13 (Brasília), incluindo arena.check PASS e 160
jogos finais: builtin 4V/15E/21D (30–58), random 23V/17E/0D (36–0), E6
4V/36E/0D (4–0), E2 7V/24E/9D (21–23). RIGHT correspondeu a 95,9% das
decisões finais. Esse comportamento motivou D7/E9, sem presumir aprendizado
de passes/finalizações a partir dos gols.

E0 concluiu treino e avaliação em 24/10/2026. Ver
[resultados e diagnóstico](docs/resultados-e0.md): 9V/11E/0D contra random e
0V/3E/17D contra builtin, 20 partidas por adversário. Submissão final validada,
vídeos e dados brutos preservados. Essa avaliação motivou D1, a comparação entre
argmax e amostragem com os mesmos pesos, antes de novo treino.

D1 foi concluído em 24/10/2026: [comparação pareada](docs/resultados-d1.md),
160 partidas, pesos idênticos e três repetições de amostragem. Amostrar produziu
passes, mas não gols contra builtin; manter argmax como controle. Isso motivou
E2 (recompensa de avanço), em uma ablação isolada.

E2 concluiu treino e [avaliação de 200 partidas](docs/resultados-e2.md) em
24/10/2026, com submissão PASS. Mesma configuração de E0 exceto
`scoring,checkpoints`, do zero: [protocolo](docs/experimento-e2.md).
No confronto direto, E2 fez 11V/29E/0D; contra builtin, 1V/7E/32D, com diferença
de saldo ainda inconclusiva. Não emitiu chute nem passe com posse nos 120 jogos
avaliados do candidato. Preservar E2 como candidato e E0 como controle; testar
currículo de finalização e repetir seeds antes de selecionar o agente definitivo.

E3 concluiu treino e 280 partidas em 25/10/2026. O currículo fez 3V/7E/30D contra
builtin; controle direto, 2V/8E/30D. Diferença de saldo +0,15 por jogo, com IC95%
exploratório [-0,375; +0,675]: vantagem inconclusiva. Ver
[protocolo](docs/experimento-e3.md) e `results/e3_curriculum_seed1/analysis/`.

D2 concluiu 300 episódios em 29/10/2026: [diagnóstico cruzado](docs/resultados-d2.md).
Nas mesmas 140 observações com posse do exercício fácil, a probabilidade média
de chute caiu de 47,14% na fase 1 para 0,14% na fase 3. As fases posteriores ainda
marcam no exercício fácil, mas não emitem chute com posse nele. Isso distingue
sucesso no cenário da preservação do comportamento pretendido.

A sequência seguinte foi autorizada: validar/medir cuju, testar observações,
máscaras, gamma e self-play, com mudanças isoladas. Ver
[análise dos repositórios](docs/analise-db-football-cuju.md) e
[protocolo E4](docs/experimento-e4.md). Estado do piloto cuju em
`results/cuju_pilot/status.json`; dados do E4 ficam separados dos testes curtos.

Cuju concluiu o [piloto local](docs/resultados-cuju-piloto.md): autotestes CPU/GPU
e cinco comparações diretas com GRF passaram. Coleta com inferência em CPU/4
ambientes foi 5,15× mais rápida que GRF/4; não inclui atualizações PPO.

E4 seed 1 iniciou em 29/10/2026 às 12:47 (Brasília), do zero, com `enhanced139`,
2.097.152 slots e controle E2 existente. Mantém GRF para isolar a observação.
Pipeline inclui exportação, verificador e 280 partidas após o treino.
Monitor: http://127.0.0.1:8768/. Estado em
`runs/experiments/e4_observation_seed1/experiment_status.json`.
Pausa/retomada foi validada no smoke: 2.048 → 4.096, seguida de arena.check PASS.

## Situação inicial

E7: [currículo de aproximação](docs/experimento-e7.md), comparação autorizada
em 30/10/2026. Duas cópias do E6-credit, com pesos/Adam transferidos e o mesmo
detector V2/recompensa. Controle continua nos exercícios antigos; currículo
mistura 25% antigos e 75% novos, com início perto, intermediário e meio-campo.
Meta de 393.216 interações adicionais por braço, avaliações automáticas e
checkpoints. Testes, pausa/retomada, exportação e verificador passaram no smoke.
Estado em `runs/experiments/e7_approach_seed73/experiment_status.json`;
painel http://127.0.0.1:8771/. E7 concluído e rejeitado como candidato: 0V/16E/24D
contra controle (0–337). [Diagnóstico E7/D6](docs/resultados-e7-d6.md): recuo em
97,41% dos comandos contra builtin, exemplo confirmado de gol contra e nenhum
ganho nos exercícios médio/distante. Exportação reproduz o modelo. Não iniciar
novo treino sem revisar progressão, retenção no 5×5 e seleção de ações.

E6: [piloto pareado de crédito por gol e assistência](docs/experimento-e6.md),
preparado e validado para produção em 30/10/2026. Controle scoring versus
scoring + crédito retrospectivo, mesmo currículo misto, meta de 262.144
interações reais por braço. Smoke, pausa/retomada e verificador passaram.
Estado de produção em `runs/experiments/e6_credit_seed1/experiment_status.json`;
monitor http://127.0.0.1:8770/. E6 concluído: 240 episódios de exercícios e 280
partidas; crédito fez 9V/30E/1D contra controle, mas 0V/5E/35D e nenhum gol
contra builtin. Resumo em `results/e6_credit_seed1/analysis/results.md`.

D5 concluiu o [diagnóstico dos chutes do E6](docs/resultados-d5.md): 12 partidas
reproduzidas, quatro replays, intervenções e gráfico. No crédito, 46/54 contatos
candidatos vieram do próprio campo, nenhum da região avançada central. Três de
quatro intervenções originais tiveram efeito; o caso nulo mostrou atribuição
incompleta do grupo de pedidos pelo filtro de proximidade. Detector e treino
permanecem inalterados. Corrigir/validar a atribuição antes de novo treino com
crédito e testar construção do ataque, em vez de apenas aumentar bônus de chute.

D4 concluiu a [validação inicial de eventos](docs/resultados-d4.md): 30 trajetórias,
três testes artificiais de assistência, 29 intervenções nos comandos e quatro
replays. Contatos são hipóteses sustentadas pelos casos inspecionados, não um log
oficial do motor. O teste programado gerou 833 recepções sem gol em seis partidas:
não usar bônus irrestrito de passe. Próxima etapa: crédito condicionado à jogada
de gol, com teste de ativação e integração ao PPO antes de treino longo.

D3 e E5 concluídos em 29/10: [D3](docs/resultados-d3.md), 160 jogos, amostragem
gerou poucos passes/chutes com posse sem melhora geral demonstrada;
[E5](docs/resultados-e5.md), 2.097.152 slots e 280 jogos, máscara conservadora
não resolveu esses comandos no argmax final. Submissão PASS e checkpoints
preservados. Não promover E5 como melhor agente. Próxima hipótese: atribuição
de crédito por eventos, depois de validar o detector.

Atualização de 29/10: E4 terminou sem melhora geral demonstrada e sem comandos
de chute/passe com posse no painel. A continuação autorizada é D3 (argmax versus
amostragem do E4, incluindo probabilidades condicionais) e E5 (máscara conservadora,
comparada com E4). Ver [protocolo e retomada](docs/experimento-e5.md). A numeração
abaixo era o plano inicial; os protocolos de execução têm precedência.

- Prazo informado: última semana de novembro de 2026; data exata ainda não informada.
- GPU local identificada: RTX 4060 Ti, 8 GB. O processo detecta 16 CPUs lógicas;
  modelo de CPU/RAM e limites do Docker ainda precisam ser confirmados.
- Uma RTX 4090 será disponibilizada depois; disponibilidade e CPU associada ainda desconhecidas.
- Configuração inicial: PPO, um jogador, MLP com duas camadas de 256 unidades
  em cada ramo (ator e crítico), `simple115v2`, 19 ações, `5_vs_5`, recompensa por gols.
- `ppo_football_smoke` testa a integração. `ppo_football_baseline` é um piloto de
  2.097.152 passos do loop. Esse orçamento NÃO é uma estimativa de convergência.
- Os testes rápidos de matemática/retomada usam CartPole e não demonstram desempenho no futebol.

## Executar, acompanhar e retomar

Leia [docs/treino-e-checkpoints.md](docs/treino-e-checkpoints.md).

O treino mantém `config.yml`, `initial_config.yml`, `metrics.jsonl`, `status.json`
e até cinco checkpoints recentes. Não há dependência de conta no W&B.
O monitor local apresenta curvas e checkpoints, e o exportador aceita checkpoints
intermediários para partidas e vídeos na arena.

## Plano até a entrega

| Período proposto | Trabalho | Evidência para avançar |
|---|---|---|
| 23–29/out | Instalação, teste de integração, exportação, benchmark CPU/GPU e baseline | Retomada funcionando; submissão PASS; passos/s medidos; primeiros resultados na arena |
| 30/out–5/nov | Baseline em múltiplas seeds; observações e recompensas | Replays que identifiquem falhas; comparação com o controle pelo mesmo orçamento |
| 6–12/nov | Currículo e início de self-play com snapshots | Ganho em partidas contra painel fixo; comparação com treino direto incluindo custo de pré-treino |
| 13–19/nov | Ampliar seeds; testar multiagente se houver tempo/recursos | MAPPO/política compartilhada só permanece se superar a referência em custo e desempenho |
| 20–22/nov | Congelar candidatos, avaliação final e empacotamento | Partidas novas, intervalos de confiança, verificador na imagem oficial |
| Última semana de novembro | Relatório, revisão da submissão, apresentação | PDF de até 6 páginas em duas colunas, artefatos reproduzíveis e demonstração |

As datas são um plano ajustável, não execuções agendadas.

## Experimentos e critérios

1. E0: PPO direto em `5_vs_5`, `scoring`, `simple115v2`, um jogador.
2. E1: observação ampliada com ações persistentes, placar e relógio, se as falhas
   observadas justificarem. Não chamar a observação reduzida de estado completo:
   o MDP do simulador e a informação acessível à política são diferentes.
3. E2: comparar `scoring` e `scoring,checkpoints`. Registrar recompensa sem shaping;
   o bônus de zonas só paga uma vez por episódio, não a cada ataque.
4. E3: currículo de finalização/passe seguido de `5_vs_5`, comparado com treino direto.
5. E4: mistura de adversários fixos e snapshots congelados; avaliar em painel separado.
6. E5: um versus vários jogadores. Para vários jogadores, política compartilhada e
   crítico centralizado são candidatos, não melhorias comprovadas.

Não executar todas as variantes combinadas de uma vez. Registrar antes de cada
mudança: observação que motivou a hipótese, run de referência, comparação e critério
de sucesso. Fazer ablações de componentes do candidato final quando o orçamento permitir.

Planejar três seeds de treino para comparações principais. Usar partidas completas,
lados alternados e adversários fixos (`random`, `builtin`, template e snapshots).
Separar seleção de checkpoints da avaliação final. Relatar W/D/L, gols, saldo,
intervalos de confiança, falhas e custo de inferência. Reward de treino é diagnóstico,
não medida suficiente da força do agente. Na arena, `random` controla apenas um
jogador; seus demais companheiros ainda usam a IA.

Comparar tanto interações reais quanto tempo de execução. `global_step` conta slots
do loop vetorizado; `env_steps` exclui chamadas ignoradas pelo autoreset. Preservar
os dois contadores ao relatar orçamentos. No self-play, documentar separadamente
transições de ambiente e amostras de jogadores.

## Dimensionamento do hardware

Antes de reservar dias de treino, comparar o MESMO piloto curto com CPU/GPU e
2/4/8 ambientes, sem vídeo. Medir passos/s, tempo por atualização, RAM e memória
GPU. Uma rede pequena pode não aproveitar a GPU; aumentar ambientes depende da CPU
e deve ser decidido pelo benchmark, não apenas pelo modelo da placa.

Na 4090, copiar o código e a pasta completa do run após uma pausa confirmada.
Manter arquitetura, representação, número de ambientes e tamanho de rollout ao
retomar. Mudanças de configuração para explorar mais capacidade devem criar outro
experimento com procedência registrada. A retomada reinicia partidas e não é
reprodução bit a bit entre máquinas.

## Relatório e apresentação

Distribuição indicativa das seis páginas: 1 modelagem, 1 pipeline, 3 experimentos,
1 discussão e referências. Ajustar ao conteúdo sem ultrapassar o limite total.
Guardar dados brutos por run e registrar resultados negativos. Não preencher
tabelas/curvas com números previstos ou simulados como se fossem resultados.

## Referências de trabalho

- [Enunciado e interface](https://github.com/BrunoBSM/t-zero-learning/blob/main/assignments/gfootball.md)
- [Referência do ambiente](https://github.com/BrunoBSM/t-zero-learning/blob/main/docs/gfootball-environment.md)
- [Arena](https://github.com/BrunoBSM/t-zero-learning/blob/main/docs/arena.md)
- [Google Research Football](https://arxiv.org/abs/1907.11180)
- [PPO multiagente](https://arxiv.org/abs/2103.01955)
