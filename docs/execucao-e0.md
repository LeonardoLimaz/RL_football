# Execução E0 — 24/10/2026

Treino piloto iniciado às 06:32 (America/Sao_Paulo), em segundo plano no Docker.
Não é ainda o agente final do projeto. Esta execução estabelece o baseline PPO
com recompensa apenas por gols, para comparações posteriores orientadas por dados.

- Configuração: `configs/ppo_football_baseline.yml`, seed 1.
- Cenário: `5_vs_5`, um jogador controlado, adversário `builtin`.
- GPU: NVIDIA GeForce RTX 4060 Ti; CUDA verificada dentro do contêiner.
- Quatro ambientes; orçamento de 2.097.152 passos do loop.
- Run: `runs/ppo_football_baseline/GFootball-5_vs_5-v0__a1ff80e299ee70c4__1__20261024_093226`.
- Contêiner: `futebol-rl-e0-seed1`.
- Painel local: <http://127.0.0.1:8765>.
- Checkpoints: a cada 100.000 passos ou 300 segundos, ao terminar a atualização;
  conserva os cinco mais recentes, incluindo pesos, Adam, contadores e RNGs.

## Validação anterior ao início

O run de infraestrutura
`ppo_football_smoke/GFootball-academy_empty_goal_close-v0__f538fd2f8ba9befd__1__20261024_092948`
completou 4.096 passos em CUDA e gravou quatro checkpoints. O checkpoint
`checkpoint_gs3072.pt` foi exportado para `submissions/smoke_20261024`.

O verificador oficial `arena.check` retornou **PASS**: 600/600 ações do probe
reproduzidas, carregamento em 1,95 s, inferência média de 0,13 ms. Executou partidas
completas: 0–0 contra random e 0–2 contra builtin. Registrou aviso de repetição da
ação 7 em 100% das ações. Estes dados validam a integração; o agente de teste não
é competitivo e duas partidas não estimam força. O verificador registrou 3.001
chamadas de passo por partida; nenhum corte manual de duração foi usado.

Evidências: `logs/smoke-football.log`, `logs/export-smoke.log`,
`logs/check-smoke.log` e `results/smoke_20261024/check.json`.

Após iniciar E0, também foi verificada a retomada real do run de teste: carregou
`checkpoint_gs4096.pt`, continuou a partir do passo 4.096 e terminou em 8.192,
com novo checkpoint e avaliação final. Log: `logs/resume-smoke.log`. A ampliação
do orçamento foi apenas uma validação de infraestrutura, não um experimento de
qualidade; recalculou a agenda de learning rate. A rotação posterior removeu o
checkpoint de teste 3.072, cuja política exportada e hash continuam preservados.

## Pausa e retomada

Na raiz do projeto, solicite pausa:

```powershell
$run = 'runs/ppo_football_baseline/GFootball-5_vs_5-v0__a1ff80e299ee70c4__1__20261024_093226'
New-Item -ItemType File -Path "$run/STOP" -Force
Get-Content "$run/status.json"
```

Aguarde `state: paused` antes de desligar. Para retomar, depois de confirmar que
o processo anterior encerrou:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run -d -T gfootball python -u train.py --resume $run
```

Este comando cria outro contêiner. Não o execute enquanto o anterior ainda estiver
treinando. Os estados das partidas não são salvos; novos episódios começam após a
restauração do modelo e do otimizador.

O treino continua sem esta conversa aberta, mas depende do computador acordado e
do Docker em execução. O painel é um processo separado e não controla o treino.
Após reiniciar o computador, inicie o Docker, retome o run e abra o monitor com
`python scripts/monitor_training.py $run`.

## Reprodutibilidade

- Base do código: `6729aa1cf97aebd7be3b774b0462755210f247f3` com alterações locais
  preservadas em `logs/source-e0-20261023.zip`, incluindo hashes por arquivo.
- Imagem: `t-zero-gfootball:gpu`, ID
  `sha256:07cab4ead957d5836cc518eec984c3574a1076daf2429f3c357c031c9fcc377b`.
- Motor Football: commit `3d9e754720a95621bba6475c4d3b0d56fe919014`.
- Python 3.10.12 e PyTorch 2.9.1+cu128 dentro do contêiner.
- Versões completas: `logs/runtime-gpu.txt`; configuração efetiva e inicial no run.
- Os checkpoints ficam no volume compartilhado do projeto, fora da camada
  descartável do contêiner.

O primeiro checkpoint automático de E0, `checkpoint_gs100352.pt`, foi lido e
validado no Docker enquanto o treino continuava: 12 tensores de modelo finitos,
12 entradas de estado do Adam e RNGs de Python, NumPy, PyTorch CPU e CUDA.
Evidência: `logs/checkpoint-e0-validation.log`. A rotação poderá removê-lo depois
que checkpoints mais recentes forem salvos.

Ao terminar o orçamento, avaliar o checkpoint final contra random, builtin e
versões anteriores com sementes registradas. Não inferir taxa de vitória a partir
da curva de recompensa de treinamento.
