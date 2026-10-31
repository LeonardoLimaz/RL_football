# Guia de execução

Comandos na raiz do clone, em PowerShell. No Linux, use seu editor para criar
`.env` com as mesmas linhas. Treino e arena usam Docker Linux; ferramentas de
arquivos e monitor precisam de Python 3.10+.

## 1. Preparar o ambiente

Instale Git e Docker/Compose v2; no Windows, Docker Desktop/WSL2. Para CUDA,
use GPU NVIDIA com driver compatível e suporte GPU no Docker. A referência foi
RTX 4060 Ti 8 GB, quatro workers, Python 3.10 e Torch 2.9.1 dentro do contêiner.
Mais GPU não elimina o custo da simulação em CPU. Reserve vários GB para imagem,
compilação e artefatos, além do clone.

Crie `.env` apenas se não existir, com `MUJOCO_GL=egl` e `WANDB_MODE=disabled`.
Não é necessário W&B nem qualquer chave. CPU e teste mínimo estão no README.
Para E8/E9 com GPU, construa **as duas imagens nesta ordem**:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml build gfootball
docker compose -f docker-compose.yml -f docker-compose.gpu.yml -f docker-compose.e3.yml build gfootball
$dc = @('-f', 'docker-compose.yml', '-f', 'docker-compose.gpu.yml', '-f', 'docker-compose.e3.yml')
docker compose @dc run --rm gfootball python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Só inicie treino GPU após aparecer `True` e o dispositivo esperado. `e3` é o nome
histórico da camada com Matplotlib, usada também por E8/E9. Os Dockerfiles baixam
algumas dependências não fixadas, inclusive GRF `master`: reconstruir futuramente
não garante o mesmo motor. Veja o inventário em `reports/environment/` e os
arquivos históricos de fonte na release.

## 2. Restaurar modelos e experimentos

Abra a [release snapshot-2026-10-31](https://github.com/LeonardoLimaz/RL_football/releases/tag/snapshot-2026-10-31)
autenticado no GitHub. Baixe **manifest.json e todos os ZIPs** para uma única pasta,
por exemplo `downloads/snapshot-2026-10-31`. Não confunda os pacotes dos experimentos
com o botão automático “Source code”. Alternativamente, com GitHub CLI autenticado:

```powershell
gh release download snapshot-2026-10-31 --repo LeonardoLimaz/RL_football --dir downloads/snapshot-2026-10-31
python scripts/restore_artifacts.py downloads/snapshot-2026-10-31
```

O restaurador verifica SHA-256 antes de extrair. Mantém arquivos locais idênticos
e recusa sobrescrever divergências. Em máquina com treinos novos, use outro clone.
Os pacotes preservam `runs/`, `results/`, `submissions/`, `videos/` e logs históricos.
Caches, temporários, locks, STOP e metadados de processos locais são excluídos.

## 3. Jogar e verificar a submissão

A referência E8 está em `runs/e8_db5_seed83/snapshots/gs5242880`, uma pasta completa
de submissão com quatro jogadores. Checkpoint `.pt` isolado não é submissão.
Os snapshots selecionados de E9 são cópias iniciais do E8.

```powershell
$agent = 'runs/e8_db5_seed83/snapshots/gs5242880'
docker compose @dc run --rm gfootball python -m arena.check $agent
docker compose @dc run --rm gfootball python -m arena.match $agent builtin -n 10
docker compose @dc run --rm gfootball python -m arena.match $agent random -n 10 --video videos/local-check
```

O verificador deve informar PASS. As partidas completas alternam os lados;
`arena.match` sorteia seeds, logo esse comando não reproduz exatamente as tabelas.
Os avaliadores dos experimentos fixam seeds e salvam cada partida. Consulte
[avaliação reproduzível](avaliacao-reproducivel.md). Vídeos são mais lentos.
O exportador genérico `export_submission.py` atende aos agentes antigos de um
jogador; use os snapshots próprios para E8/E9.

## 4. Treinar

Baseline, sem depender dos artefatos históricos:

```powershell
docker compose @dc run --rm gfootball python train.py --config ppo_football_baseline
```

E8/E9 dependem dos adversários e checkpoints restaurados. Use **pastas novas**:

```powershell
docker compose @dc run --rm gfootball python -m scripts.train_db5 --run runs/e8_repro_seed83
docker compose @dc run --rm gfootball python -m scripts.run_db5_attack_experiment --root runs/experiments/e9_repro_seed97
```

E8 usa 5.242.880 transições e quatro workers; veja o [protocolo](experimento-e8.md).
E9 usa 2.097.152 passos por braço, controle seguido de ataque, partindo do **E8
histórico** `runs/e8_db5_seed83`. Não escolhe automaticamente o E8 recém-treinado.
Para uma verificação curta, com pasta nova:

```powershell
docker compose @dc run --rm gfootball python -m scripts.run_db5_attack_experiment --root runs/experiments/e9_smoke_novo --smoke
```

Smoke usa 8.192 passos por braço e avaliação pequena; não demonstra desempenho.
Alterar código/configuração durante um run pode ser recusado pelos hashes. Use
novo run para mudar o experimento. `repair_e9_export_state.py` foi uma migração
pontual auditada: **não faz parte da instalação ou retomada normal**.

`.gitattributes` preserva os bytes dos arquivos Python/YAML entre sistemas,
pois os hashes de proveniência incluem terminações de linha. Não aplique
formatadores ou conversões automáticas ao tentar retomar um run existente.

## 5. Monitorar, pausar e retomar

Em outro terminal, com Python nativo, para um E9 novo:

```powershell
$run = 'runs/experiments/e9_repro_seed97'
python scripts/monitor_training.py $run --port 8773
```

Abra http://127.0.0.1:8773. O painel é de leitura e aceita também pastas E8/PPO.
Um run restaurado é histórico, não um processo ativo. Passo parado pode indicar
avaliação; veja estado, timestamp e saída do contêiner. Status antigo não prova vida.

Pausa E9:

```powershell
New-Item -ItemType File -Path "$run/STOP" -Force
```

Aguarde `paused` e encerramento do processo. O runner encaminha STOP ao braço
ativo. Para retomar pausa manual, remova STOP da raiz e do braço afetado, se
existirem, e repita **o comando original**, mesma pasta e argumentos. Leia o
conteúdo de STOP antes: uma regressão também pode pedir parada e merece análise.

E8 usa STOP diretamente em sua pasta e retoma repetindo `scripts.train_db5`
com os argumentos originais. PPO antigo usa `python train.py --resume CAMINHO`;
veja [treino-e-checkpoints.md](treino-e-checkpoints.md).

E8/E9 salvam a cada 16.384 transições por padrão e nos marcos de avaliação:
rede, Adam, PopArt, contadores e RNGs. Quedas podem perder o intervalo desde o
último checkpoint. O estado interno do simulador e episódios em andamento não
são serializados; a retomada é próxima ao ponto salvo, sem garantia de trajetória
idêntica. Prefira STOP a `docker kill` para pausa planejada.

## 6. Testar

```powershell
docker compose @dc run --rm -T gfootball python -m pytest -m 'not slow' -q --ignore=tests/test_a2c.py --ignore=tests/test_dqn.py --ignore=tests/test_sac.py --basetemp=/tmp/rl_football_tests
```

A2C/DQN/SAC são exercícios incompletos da base. Rodar toda a suíte inclui suas
falhas `NotImplementedError`. Testes D4/D5 são pulados sem os corpora da release.
A CI sem GRF pula testes dependentes do motor. Antes da entrega, rode o
verificador oficial no Docker. Não são necessárias credenciais para esses testes.
