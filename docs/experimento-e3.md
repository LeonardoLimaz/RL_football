# E3 — currículo de finalização versus continuação direta

**Execução iniciada em 25/10/2026 às 14:53 (Brasília)**, no contêiner
`futebol-rl-e3-seed1`, GPU RTX 4060 Ti. A primeira fase concluiu 262.144 slots
(247.279 transições reais). Na avaliação de 20 episódios do exercício simples,
marcou em 20/20, com 140 pedidos de chute com posse e nenhum passe com posse.
Pedidos repetidos não equivalem a finalizações distintas. A fase 2 começou às
15:05; estes resultados parciais não demonstram transferência ao 5_vs_5.

Inicialização verificada: pesos e Adam idênticos ao E2 e pesos finitos
(`logs/e3-start-validation.json`). Painel HTTP validado na fase 2, com checkpoints
nos passos 100.352 e 200.704. Estado e PID em `logs/active-training-e3.json`.

Protocolo definido antes do treino completo, em 25/10/2026. Motivação: na
[avaliação E2](resultados-e2.md), a política argmax não pediu chute nem passe com
posse nos seus 120 jogos. O bônus melhorou alguns resultados, mas não resolveu a
finalização. Hipótese: exercícios com oportunidades frequentes de gol ajudam a
aprender uma habilidade que se transfere ao 5_vs_5.

## Comparação

Duas continuações independentes do mesmo checkpoint E2, preservado sem alterações:

`runs/ppo_football_shaping/GFootball-5_vs_5-v0__fcaacbd5b02534fd__1__20261024_192021/checkpoint_gs2097152.pt`

SHA-256: `acd62fe0282d326ede228f2bd50b62844987f4c610f29ca86ff542f867967e6a`.

| Fase | Currículo | Controle direto | Passos adicionais em cada variante |
|---|---|---|---:|
| 1 | `academy_empty_goal_close`: atacante perto do gol | `5_vs_5` | 262.144 |
| 2 | `academy_run_to_score_with_keeper`: condução, defensores e goleiro | `5_vs_5` | 524.288 |
| 3 | `5_vs_5` | `5_vs_5` | 1.310.720 |
| Total | Três fases | Três fases | **2.097.152** |

As fases têm orçamento fixo; não há promoção antecipada por taxa de acerto neste
primeiro piloto. As avaliações ao final de cada fase são diagnósticas. Isso evita
alterar o plano depois de observar resultados e permite aplicar as mesmas
fronteiras de fase ao controle. As durações são escolhas de orçamento, não valores
já demonstrados como ótimos.

O currículo executa primeiro, seguido pelo controle, na mesma máquina, com quatro
ambientes CUDA em cada execução. Cada candidato terá 4.194.304 passos de loop em
sua linhagem, contando E2. O custo total novo das duas variantes é 4.194.304 slots.
`global_step` inclui os slots ignorados no autoreset; `env_steps` registra
interações reais. Exercícios curtos reiniciam mais vezes, então o número de
transições válidas pode diferir. Relatar ambos: não chamar slots iguais de número
exatamente igual de transições reais. Avaliação e verificadores têm custo adicional
e não alimentam o PPO.

## O que permanece igual

- Configuração base `configs/ppo_football_shaping.yml`: PPO, simple115v2, 19 ações,
  um jogador, MLP Tanh com duas camadas de 256 por ramo, quatro ambientes,
  rollouts de 256, quatro épocas e quatro minibatches, gamma 0,99, GAE 0,95,
  clip 0,2, entropia 0,01, coeficiente do crítico 0,5, gradiente máximo 0,5,
  target KL 0,03. A coleta continua usando amostragem; avaliação usa argmax.
- `scoring,checkpoints` em todas as fases e variantes. Não existe bônus novo por
  apertar chute ou passe. Nos exercícios, os episódios terminam mais cedo e o
  bônus se reinicia a cada episódio; essa diferença é parte do tratamento de
  currículo, não uma demonstração isolada do efeito de posição inicial.
- Ator, crítico e estado do Adam são copiados de E2 para ambas as variantes e
  carregados entre fases. Os contadores e históricos de cada fase começam em zero.
- Uma única programação linear de taxa por variante: de 0,00025 até próximo de
  zero ao longo dos 2.097.152 novos slots. O calendário reinicia depois de E2,
  mas **não** em cada fase. O controle recebe o mesmo calendário.
- Seeds de fase 1, 101 e 201, iguais entre variantes. As fases reiniciam os
  ambientes e geradores; numa retomada da mesma fase, restauramos o RNG salvo.
  As partidas em andamento reiniciam porque o simulador não é serializado.

Os cenários instalados foram inspecionados no código da imagem. Ambos os
exercícios têm horizonte 400 e terminam em gol, bola fora ou perda de posse.
simple115v2 mantém 115 entradas, preenchendo os jogadores ausentes; o cenário
5_vs_5 usa 3.000 passos e o runner registra 3.001 chamadas completas.

## Avaliações e critério de conclusão

Ao final de cada fase: 20 episódios argmax, recompensa `scoring`, com seeds
`2026102700 + 100*índice_da_fase + índice_do_episódio`. Medir placar e comandos de
chute/passe com posse. Nos exercícios, saldo positivo indica sucesso do exercício;
no 5_vs_5, indica vitória. Não comparar diretamente essas taxas entre cenários.

Depois das seis fases, o processo exporta as duas submissões, executa `arena.check`
e realiza **280 partidas** com seeds 2026103000–2026103019, ambos os lados:

- 40 jogos de cada candidato contra cada âncora (`random`, `builtin`): 160.
- 40 confrontos currículo × controle direto.
- 40 jogos de cada candidato contra o E2 original: 80.

Todos usam argmax. O runner salva agenda/hashes antes de jogar, resultados por
partida e retoma apenas jogos pendentes. A análise calcula diferenças pareadas
por seed, intervalos bootstrap exploratórios, gols, pontos, ações com posse e
resultados por lado. O controle direto é a comparação principal; E2 permite medir
o efeito de simplesmente acrescentar treino.

A hipótese será apoiada por melhora na arena contra o controle de mesmo
orçamento, especialmente builtin, acompanhada de comportamento ofensivo útil.
Mais gols no exercício ou mais comandos de chute, sozinhos, não bastam.
Há apenas uma linhagem de treino: replicações ainda serão necessárias antes de
escolher o agente definitivo. Nenhum checkpoint é escolhido retrospectivamente
pelos resultados desta avaliação: usamos o último de cada fase.

## Executar, pausar e retomar

Raiz: `runs/experiments/e3_curriculum_seed1`. Ela contém `plan.json` com hashes e
orçamentos, `state.json` com os runs de todas as fases e `experiment_status.json`
com a fase atual. Cada run mantém configuração, métricas e checkpoints próprios.
O painel acompanha automaticamente a troca de fase: <http://127.0.0.1:8767>.

Imagem: `t-zero-gfootball:gpu-e3`, derivada da imagem CUDA anterior, acrescentando
Matplotlib 3.10.3 para a análise. Construção:

```powershell
docker build -f docker/Dockerfile.gfootball-e3 -t t-zero-gfootball:gpu-e3 .
```

Iniciar (somente se ainda não houver processo deste experimento em execução):

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml -f docker-compose.e3.yml run -d --name futebol-rl-e3-seed1 -T gfootball python -u scripts/run_curriculum_experiment.py --root runs/experiments/e3_curriculum_seed1
```

Pausar o experimento inteiro:

```powershell
New-Item -ItemType File -Path runs/experiments/e3_curriculum_seed1/STOP -Force
```

Aguardar `state: paused` em `experiment_status.json`. Durante treino, salva ao
fim da atualização PPO; em avaliação de fase, termina o episódio corrente; na
arena, conclui os jogos já em execução e não inicia outros. Retomar com:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml -f docker-compose.e3.yml run -d -T gfootball python -u scripts/run_curriculum_experiment.py --root runs/experiments/e3_curriculum_seed1
```

Usar o runner do experimento para retomar todas as fases, em vez de chamar
`train.py --resume` isoladamente. Uma trava impede dois runners simultâneos na
mesma raiz. Não é necessário apagar arquivos de trava após um encerramento.

Os checkpoints são atômicos, a cada 100.000 slots ou 300 segundos ao fim da
atualização, conservando cinco por fase. Cada nova fase começa com um checkpoint
no passo zero, já contendo os pesos transferidos. Os checkpoints finais das
fases anteriores permanecem preservados. Desligamento abrupto retoma do último
checkpoint; métricas posteriores podem ser refeitas e o monitor elimina duplicatas.

## Validação e artefatos

- 42 testes passaram: PPO, checkpoint, transferência de pesos/Adam, programação
  contínua da taxa, agenda pareada, monitor e referência de configuração.
  Log: `logs/e3-tests.log`.
- Smoke inicial: seis fases de 4.096 slots, mais avaliações de dois episódios,
  concluídas; `runs/experiments/e3_smoke`.
- Smoke de retomada: pausa confirmada na fase 1, continuação pelo mesmo checkpoint
  e conclusão das seis fases;
  logs `e3-resume-smoke.log` e `e3-resume-smoke-continued.log`, sob `logs/`.
- O analisador generalizado reproduziu exatamente as tabelas e diferenças de E2
  em uma pasta separada (`logs/e3-analyzer-regression`), sem alterar seus resultados.
- Código anterior ao treino completo: `logs/source-e3-start-20261025.zip`.
- Saídas finais previstas: `submissions/e3_curriculum_seed1_direct` e
  `submissions/e3_curriculum_seed1_curriculum`; arena em
  `results/e3_curriculum_seed1`, com tabelas, figuras e `analysis/results.md`.

Os smokes são validações técnicas, excluídas dos resultados científicos de E3.
O início do processo não representa conclusão nem evidência de melhora do agente.

## Recuperação de falha de I/O — 25/10/2026

Às 16:34 (Brasília), o processo encerrou com `PermissionError` ao substituir
`experiment_status.json.tmp` por `experiment_status.json`, após a atualização
do passo 236.544 de `direct_1`. Não houve OOM. As três fases do currículo já
estavam completas, com checkpoints e avaliações preservados. O erro isolado de
substituição é compatível com bloqueio temporário de arquivo no volume
Windows/Docker; não foi identificado qual processo mantinha o arquivo aberto.

A correção acrescenta até 24 tentativas, com espera crescente limitada a 250 ms
(até cerca de 5 segundos no total), apenas para `PermissionError` na substituição
atômica de JSONs, modelos e checkpoints. O arquivo anterior não é removido e
erros persistentes continuam sendo reportados. Não altera PPO, recompensa,
cenários, pesos ou hiperparâmetros. 23 testes passaram, incluindo bloqueio
temporário, falha persistente e restauração de estado; log
`logs/e3-recovery-tests.log`. Código em `logs/source-e3-iofix-20261025.zip`.

Retomada realizada a partir de `checkpoint_gs200704.pt`, validado com pesos
finitos e Adam presente. Os 35.840 slots posteriores ao checkpoint precisam ser
refeitos. O simulador reinicia os episódios, então essa continuação não é
reprodução bit a bit do trecho interrompido. Registrar esse custo extra na
comparação; os contadores restaurados não incluem o trabalho descartado. Os logs
brutos anteriores permanecem preservados. Evidências em
`logs/e3-failure-20261025.log` e `logs/e3-recovery-20261025.json`.

Às 18:00, o controle voltou a atingir 250.880 slots, ultrapassando o ponto da
falha com métricas e status em atualização. O endpoint `/data` do painel na
porta 8767 também foi verificado após a retomada. A execução continua pelo
runner original, que ainda fará as fases restantes do controle e a arena.
