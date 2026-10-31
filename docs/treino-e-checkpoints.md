# Treino, monitoramento, pausa e retomada

Execute os comandos na raiz de `futebol-rl`. O futebol requer o ambiente Linux
da imagem Docker da disciplina. O Python Windows/.venv serve para testes rápidos
e para o monitor; não instala o motor de futebol.

## Preparação

Inicie o Docker Desktop com motor Linux. Na primeira configuração em outra máquina,
crie `.env` com `MUJOCO_GL=egl` e `WANDB_MODE=disabled`; não é necessário inserir chaves.

Imagem CPU oficial:

```powershell
docker compose build gfootball
docker compose run --rm gfootball python train.py --config ppo_football_smoke
```

Imagem de treino com GPU (download substancial na primeira construção):

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml build gfootball
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm gfootball python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm gfootball python train.py --config ppo_football_baseline
```

O teste de CUDA deve mostrar `True` e o nome da GPU antes de declarar um run como
treino em GPU. A configuração de baseline pede CUDA, mas o framework usa CPU se
ela estiver indisponível. Registre o dispositivo efetivamente usado.

## O que é salvo

| Arquivo | Uso |
|---|---|
| `config.yml` | Configuração efetiva para a próxima retomada |
| `initial_config.yml` | Configuração original do run |
| `checkpoint_gsNNNN.pt` | Modelo, otimizador Adam, contadores, histórico recente, RNGs e progresso do agendamento |
| `metrics.jsonl` | Uma linha por atualização: retorno, comprimento, entropia, perdas, KL, velocidade e tempo |
| `status.json` | Estado registrado, progresso, horário e último checkpoint |
| `model.pt` | Política final, escrita ao completar o orçamento |
| `final_evaluation.json` | Retornos da avaliação final no ambiente configurado; não substitui o torneio |

No baseline, salva ao atingir **100.000 passos do loop ou 5 minutos**, o que
acontecer primeiro, sempre ao final de uma atualização PPO. A margem de atraso é
uma coleta de rollout + atualização. Conserva os **cinco últimos checkpoints**,
inclusive após concluir. Copie checkpoints históricos importantes para uma pasta
separada antes da rotação, ou exporte versões imutáveis da submissão.

A escrita usa arquivo temporário e substituição atômica. Isso evita apresentar
um arquivo parcialmente escrito como checkpoint válido. Encerramento forçado,
queda de energia ou disco cheio podem perder o trabalho desde o último checkpoint;
não há garantia de recuperar o instante exato de uma falha.

## Ver as curvas durante o treino

Abra outro terminal PowerShell na raiz do projeto. Substitua o caminho abaixo
pelo run mostrado pelo treinamento:

```powershell
$run = 'runs/ppo_football_baseline/NOME_DO_RUN'
python scripts/monitor_training.py $run
```

Abra <http://127.0.0.1:8765>. O painel atualiza a cada cinco segundos e mostra
recompensa, velocidade, entropia, perda do crítico, KL e checkpoints.
Ctrl+C neste terminal encerra só o monitor.

Recompensa não é taxa de vitória. Os gráficos não demonstram melhora no torneio.
Se o processo morrer à força, `status.json` pode mostrar o último estado `running`;
verifique também o horário e o terminal. O painel descarta duplicatas por passo
após retomadas, mantendo a última medição; o JSONL preserva os dados originais.

## Pausar com segurança

A forma recomendada, especialmente com Docker/Windows, é criar o pedido na pasta
compartilhada do run, em outro terminal:

```powershell
New-Item -ItemType File -Path "$run/STOP" -Force
```

O treino termina a atualização atual, grava um checkpoint, remove `STOP` e registra
`paused`. Aguarde a mensagem `Paused safely` antes de desligar ou copiar o run.
O processo principal também trata SIGINT/Ctrl+C e SIGTERM como pedido de pausa;
dependendo do terminal e do Docker, sinais podem atingir subprocessos também,
por isso prefira o arquivo `STOP`. Não use `docker kill` para uma pausa planejada.

## Retomar

Com GPU:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm gfootball python train.py --resume $run
```

Com CPU:

```powershell
docker compose run --rm gfootball python train.py --resume $run --override cuda=false
```

O comando usa o checkpoint de maior passo. Modelo, otimizador e progresso são
restaurados. As partidas são reiniciadas: o simulador e os rollouts em andamento
não são serializados. Não se promete a mesma sequência de partidas após retomar.

Preserve `num_envs` e `ppo.num_steps` na retomada: alterá-los mudaria o significado
dos contadores de iteração, e o código recusa essa mudança. Preserve também a
modelagem para continuar o mesmo experimento. Para apenas ampliar um run concluído:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm gfootball python train.py --resume $run --override total_timesteps=4194304
```

Esse total é o orçamento acumulado, não passos adicionais. Ao ampliá-lo, a agenda
linear de learning rate é recalculada com o novo horizonte; registre essa decisão.
Use orçamento múltiplo de `num_envs * ppo.num_steps`: o PPO só executa rollouts completos.

## Ver o agente jogar antes do fim

Exportar um checkpoint cria uma cópia congelada; o treinamento pode continuar.
Use nome novo a cada avaliação para preservar a identidade dos resultados:

```powershell
docker compose run --rm gfootball python scripts/export_submission.py $run --checkpoint latest --out submissions/piloto_v001 --team piloto-v001
docker compose run --rm gfootball python -m arena.check submissions/piloto_v001
docker compose run --rm gfootball python -m arena.match submissions/piloto_v001 builtin -n 2 --video videos/piloto_v001
docker compose run --rm gfootball python -m arena.tournament submissions/piloto_v001 --out results/piloto_v001 -n 20 --workers 2
```

Também é possível selecionar `--checkpoint checkpoint_gs100352.pt`, desde que
exista. `weights/source.json` registra nome, passo e hash do checkpoint exportado.
O exportador funciona com `simple115v2`, um jogador e o pré-processamento padrão.
Representações/multiagente futuros precisarão de exportação correspondente.

Vídeos usam renderização lenta; grave poucas partidas para diagnóstico. Use
partidas completas e mais jogos, sem vídeo, para medir desempenho. Duas ou vinte
partidas não bastam para sustentar diferenças pequenas entre agentes.

## Migrar para a 4090

1. Solicite pausa e aguarde a confirmação de checkpoint.
2. Copie o projeto (incluindo alterações locais) e a pasta completa do run.
3. Construa/verifique a imagem com GPU no novo computador.
4. Retome com o mesmo comando e confira os contadores.
5. Registre troca de máquina, versões e horário nos registros do experimento.

Não rode dois processos de treino escrevendo no mesmo run. Monitor e avaliação
podem ler o run, mas devem escrever resultados em suas próprias pastas.
