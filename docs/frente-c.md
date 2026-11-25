# Frente C: executar, avaliar e integrar a liga

O [relatório da frente C](relatorio-frente-c.md) reúne o que foi implementado, os resultados das três seeds e a decisão sobre a liga que a equipe levou para a integração.

A partir de um clone da branch da Frente C (ou de main após o merge), abra a raiz do repositório e inicie o Docker Linux. O build instala dependências públicas, compila o commit fixado do GRF e usa a CPU ou a GPU disponível. O modelo de partida é gerado do zero. As submissões, adversários históricos e checkpoints E0–E9 não são entradas do procedimento.

```powershell
git clone --branch codex/frente-c-selfplay https://github.com/LeonardoLimaz/RL_football.git
cd RL_football
docker compose -f compose.frente-c.yml build gpu
docker compose -f compose.frente-c.yml run --rm gpu
```

Em máquina sem NVIDIA substitua as duas ocorrências de `gpu` por `cpu`. Use o mesmo dispositivo para retomar um run. O arquivo Compose da frente dispensa `.env`. Reserve espaço para o Docker e os checkpoints. O mesmo clone/configuração permite repetir o procedimento e os confrontos pareados; hardware, bibliotecas e interrupções podem alterar a trajetória.

Em 10/11/2026 conferimos o caminho GPU em outro clone baixado do GitHub no commit `ae6ebc7`, com uma RTX 4060 Ti. Após o build, o comando abaixo treinou dois blocos de 4.096 passos a partir do zero. Os dois checkpoints foram gravados, as políticas exportadas foram distintas e cada exportação reproduziu 2.400 de 2.400 ações no probe. Esta verificação usa uma pasta separada da série científica.

```powershell
docker compose -f compose.frente-c.yml run --rm gpu python -m scripts.front_c_bootstrap --root runs/front_c_verification/smoke --steps 8192 --device cuda
```

## Contrato da comparação

A configuração versionada é `configs/frente_c.json`. B0 usa seed 83 e dois blocos de 262.144 transições contra builtin. O segundo bloco parte dos pesos, Adam e PopArt do primeiro. Os dois snapshots são os adversários históricos e o checkpoint do segundo inicia as continuações. Cada bloco começa com novos simuladores e sementes derivadas da seed de treino e do índice do bloco. Todos os braços seguem a mesma política de reinício na fronteira de blocos, assim como o reinício aproximado após uma pausa. O engine descarta o restante da partida parcial nesses pontos.

C0 enfrenta builtin, B0 intermediário e B0 final com probabilidades 0,50/0,25/0,25. Em C1, para o score `s_i` de cada oponente e seu peso fixo `b_i`, calcular `u_i=b_i*(0,05+(1-s_i)^2)` e `p_i=0,5*b_i+0,5*u_i/soma(u)`. Depois da primeira rodada usar a média das duas últimas avaliações de adaptação. C2 reserva 20% para até dois snapshots próprios recentes com verificação oficial, divididos igualmente, e distribui os outros 80% como C1. Enquanto não houver snapshot elegível, usar C1. Cada sorteio ocorre no início da partida. O registro por episódio e o manifesto de cada bloco preservam o adversário, o hash e a versão da população.

O piloto (seed 71) executa 32.768 passos por braço C0/C1. A série usa três seeds pareadas (97, 113, 167), quatro blocos de 65.536 transições, em C0/C1/C2. Todos os braços começam com um bloco idêntico calculado uma vez por seed. Cada braço recebe crédito pelo mesmo orçamento de 262.144 transições. A adaptação e expansão têm três oportunidades de alterar os confrontos subsequentes. O plano inicial de 2 milhões por braço era uma estimativa; esta série reserva tempo de CPU para partidas completas e inclui três repetições. É uma comparação de continuações de um B0 específico.

O banco de adaptação tem duas seeds por oponente e rodada; o de validação tem quatro; o teste tem doze. Cada seed de jogo é disputada dos dois lados. Em todos os braços, em validação, escolhemos entre B0, marco intermediário e último pelo score médio dos três adversários com pesos iguais, depois saldo e depois marco mais cedo. O teste contém também random e o `arena/template` reservado, com políticas exportadas em modo determinístico para os candidatos da frente. O teste avalia tanto selecionados como últimos. Comandos de passe/chute com posse, oportunidades e placares são registrados segundo o contador da main.

Quando os nove arquivos `study/seed*/C*/selection.json` já existem, uma máquina com CPUs livres pode antecipar dois painéis em paralelo ao processo principal. Use a mesma imagem do treino. Por exemplo, com o serviço GPU, rode em outro terminal `docker compose -f compose.frente-c.yml run --rm gpu python -m scripts.parallel_front_c_test --panels 2`. Cada painel usa quatro workers e as mesmas políticas, seeds e lados do teste sequencial. O processo principal também pode concluir sozinho.

O relatório calcula diferenças C1−C0 e C2−C1 por seed e intervalo bootstrap descritivo de 95% (10.000 reamostragens de pares de seeds). O critério estabelecido é ganho médio de pelo menos 0,05, limite inferior positivo e queda média de no máximo 0,05 contra builtin e B0 final. Três seeds dão pouca precisão. O relatório mostra todos os valores individuais, inclusive se nenhum método atingir o critério. A submissão representativa usa somente a classificação de validação.

## Acompanhamento e retomada

Desde o início de B0, em outro terminal execute:

```powershell
python scripts/monitor_training.py runs/front_c --port 8774
```

O painel segue o bloco ativo de B0 e depois o do experimento. `metrics.jsonl`, `episodes.jsonl` e `status.json` ficam por bloco. As configurações são verificadas antes de retomar.

A execução de referência fez um teste de pausa no passo 8.192 de B0. Para repetir essa sequência em um clone novo, execute primeiro `docker compose -f compose.frente-c.yml run --rm gpu python -m scripts.front_c_bootstrap --root runs/front_c --steps 524288 --device cuda --pause-at 8192` e depois o comando normal da série. O teste por `--pause-at` grava o checkpoint e termina, dispensando remover um arquivo STOP.

```powershell
New-Item -ItemType File -Path runs/front_c/STOP -Force
# Aguarde paused e o encerramento do processo. Depois:
Remove-Item -LiteralPath runs/front_c/STOP
docker compose -f compose.frente-c.yml run --rm gpu
```

O runner salva checkpoints a cada 8.192 transições e ao terminar cada bloco. A retomada restaura modelo, otimizador, PopArt e RNGs; as probabilidades, manifestos e atualizações concluídas são reconstituídos por checkpoints e agendas imutáveis. Uma avaliação interrompida aproveita os JSONs completos e validados. Uma mudança de código/configuração/artefato pede nova pasta com `--root`.

## Usar o avaliador em outra frente

```powershell
docker compose -f compose.frente-c.yml run --rm cpu python -m scripts.evaluate_population --candidate arena/template --schedule configs/frente_c_check.json --out results/template-check
```

A agenda fornecida é uma checagem de dois lados contra builtin e random. Substitua `--candidate` pela submissão das frentes A/B, e defina uma agenda com as listas JSON `opponents` e `seeds` para o painel comum. Exporte os adversários como pastas compatíveis com a arena. Para os confrontos de treino da frente use `core.population.distribution(base, scores, recent)` na fronteira entre episódios. Registre as porcentagens sorteadas e preserve a lista de hashes como em `scripts/run_front_c.py`. O amostrador depende apenas dos scores por adversário, também utilizável com outro crítico.

O protocolo integrado usa versões congeladas de A e B, conjunto novo de seeds final e o mesmo orçamento nos treinos A+B com e sem C. Registrar a versão dos especialistas antes do primeiro confronto. A disponibilidade dessas políticas depende das outras duas pessoas.

## Resultados

Depois do término, `runs/front_c/report/README.md` contém a decisão e as duas figuras. A matriz por seed e adversário está em `matrix.csv`, os eventos por jogo em `games.jsonl.gz`, e o histórico do sorteio em `populations.json`. A pasta do agente escolhido está em `selected.json` e seu verificador em `final_check.json`. Para preparar um diretório novo para o relatório ou a entrega:

```powershell
docker compose -f compose.frente-c.yml run --rm cpu python -m scripts.report_front_c --root runs/front_c --package reports/frente-c-execucao
docker compose -f compose.frente-c.yml run --rm cpu python -m arena.check reports/frente-c-execucao/agent
```

A pasta de pacote inclui pesos de inferência, probe, dados, figuras e checksums. Para repetir o aprendizado em outro clone basta o primeiro comando de execução. Os arquivos de retomada ficam nos diretórios de blocos de `runs/front_c`.

O pacote de referência da equipe fica em `reports/frente-c-20261110`. Ele inclui os checkpoints completos `checkpoints/b0.pt` e `checkpoints/selected.pt`, os registros de treino em `training/` e as políticas congeladas que efetivamente entraram no sorteio em `league/`. O arquivo `league.json` associa os identificadores da execução às pastas portáteis. Um colega pode conferir o agente e repetir as 120 partidas do teste da política selecionada diretamente na raiz de um clone da branch:

```powershell
docker compose -f compose.frente-c.yml build cpu
docker compose -f compose.frente-c.yml run --rm cpu python -m arena.check reports/frente-c-20261110/agent
docker compose -f compose.frente-c.yml run --rm cpu python -m scripts.evaluate_population --candidate reports/frente-c-20261110/agent --schedule reports/frente-c-20261110/test-schedule.json --out results/frente-c-replay
```

A mesma agenda aceita outra pasta de submissão no argumento `--candidate`. Para um novo teste confirmatório com A/B, copie a agenda e substitua as seeds por um banco inédito antes da primeira partida.
