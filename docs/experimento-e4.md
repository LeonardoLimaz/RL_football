# E4 — observação ampliada

Protocolo de 29/10/2026, antes do treino de produção. Derivado da análise de
DB-Football e do D2; ver `analise-db-football-cuju.md` e `resultados-d2.md`.

## Hipótese e comparação

Hipótese: explicitar o estado de comandos persistentes, contexto da partida e
relações espaciais pode melhorar decisões do PPO. O D2 mostrou queda da
probabilidade de chute nas mesmas observações; isso justifica acompanhar esse
comportamento, mas não prova que falta de observação tenha causado a queda.

Comparar `simple115v2` com `enhanced139`: base de 115 números mais 24 features.
As novas entradas são 10 ações persistentes, posse do jogador ativo, bola livre,
tempo restante, saldo, cansaço do jogador ativo, vetor relativo da bola, vetor e
distância ao gol, vetor/distância do adversário ativo mais próximo e distância
do companheiro ativo mais próximo. Escalas são fixas; não se estimam estatísticas
com os episódios de avaliação. Dados vêm da observação raw disponível na arena.
O encoder exato é `core/football_features.py`, copiado para a submissão.

Mesmo algoritmo, 19 ações, um jogador, MLP 2×256 Tanh, recompensa
`scoring,checkpoints`, gamma 0,99, builtin e 2.097.152 slots por braço. A largura
da rede fica igual, mas a camada de entrada tem mais parâmetros por receber mais
features. Esta ablação avalia o pacote de observações, não cada campo isolado.
Começar do zero: nenhum peso/Adam de E2/E3 é transferido ao novo modelo.

Primeiro piloto com seed 1, reutilizando como controle o E2 seed 1 já concluído
sob a configuração base e mesmo orçamento. O runner permite novas seeds com
treino dos dois braços; planejar essas réplicas após inspecionar o piloto.
O E3 direto, que recebeu mais treino, será referência adicional de força e não
controle de orçamento. Não combinar máscara, outro gamma ou self-play neste run.

## Execução e validação

Runner: `scripts/run_observation_experiment.py --root runs/experiments/e4_observation_seed1`.
Treino no GRF original para manter a comparação com E2; validação do cuju é um
piloto separado, sem migração silenciosa de semântica de reset, seeds ou PPO.
Após o treino: exportação, `arena.check`, 280 partidas contra random, builtin,
controle e E3 direto, ambos os lados, 20 seeds de ambiente por grupo. Seeds de
desenvolvimento começam em 2026110700 para a seed 1. Seleção do checkpoint final
por orçamento fixo; esse painel não é a avaliação final de entrega.

Critério principal: saldo/vitórias na arena, com IC pareado exploratório e
confronto direto. Critérios secundários: probabilidade e pedidos de chute/passe
com posse, custo de inferência e estabilidade do treino. Uma seed isolada ou
mais comandos sem ganho de jogo não demonstram melhora geral.

Checkpoints no início, a cada aproximadamente 100 mil slots ou cinco minutos e
ao terminar/pausar, mantendo os cinco últimos de cada run. `STOP` na raiz do
experimento pausa em uma fronteira de atualização ou partida; repetir o mesmo
comando retoma. Modelo, Adam, RNGs, contadores e histórico são restaurados; as
partidas reiniciam. O plano registra hashes e recusa configuração/código
incompatíveis. Resultados de smoke ficam separados e não entram no relatório
de desempenho. O monitor segue a raiz do experimento.

## Registro de início

Produção iniciada em 29/10/2026 às 12:47 (Brasília), container
`futebol-rl-e4-observation-seed1`. Run:
`runs/e4_observation_seed1_features/GFootball-5_vs_5-v0__e7bf34bfe341c199__1__20261029_154732`.
Fonte congelada em `logs/source-e4-start-20261029.zip` (162 arquivos).
Monitor http://127.0.0.1:8768/; ponteiro e PID em `logs/active-training-e4.json`.

Validação prévia: 15 testes unitários/regressões passaram; smoke completo de
ambos os braços passou na arena; enhanced139 reproduziu 600/600 ações e teve
inferência média de 0,27 ms. Smoke de retomada pausou em 2.048, restaurou e
terminou em 4.096, com novo arena.check PASS. Smoke mede integração, não força.

Pausar criando o arquivo `runs/experiments/e4_observation_seed1/STOP` e aguardar
estado `paused`. Após o container encerrar, `docker start futebol-rl-e4-observation-seed1`
repete o comando de produção e retoma o experimento. Não iniciar uma segunda
cópia sobre a mesma pasta. Pausa reinicia partidas ao retomar.

## Sequência restante autorizada

Resultado em 29/10: treino e 280 partidas concluídos. E4 contra builtin:
1V/7E/32D, 17–95 gols; controle E2: 0V/9E/31D, 19–79. Diferença de saldo
−0,45/jogo, IC95% exploratório [−1,075; +0,150]. Não há melhora geral demonstrada.
Contra o controle: 3V/37E/0D, 5–0. Continuaram zerados os pedidos de chute e passe
com posse do jogador controlado. Dados em `results/e4_observation_seed1/analysis/`.
Próximos testes D3 e E5 estão descritos em `experimento-e5.md`.

Após resultados e inspeção do E4: máscara conservadora com o mesmo encoder;
ablação de gamma; mistura de builtin e snapshots. Adaptar a escolha da referência
aos dados de cada etapa, preservando controles e uma mudança por vez. Cuju só
entra no treino após validação do adaptador e de retomada, além dos testes do
motor. Não assumir que uma velocidade de simulação seja a velocidade do PPO.
