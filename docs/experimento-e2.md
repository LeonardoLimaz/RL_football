# E2 — bônus de avanço com posse

**Concluído em 24/10/2026:** treino finalizado às 17:51 (Brasília), checkpoint
`checkpoint_gs2097152.pt` preservado, submissão PASS e 200 partidas de comparação
sem forfeit. Ver [resultados, gráficos e limitações](resultados-e2.md).

Execução iniciada em 24/10/2026 às 16:20 (Brasília), em CUDA, no contêiner
`futebol-rl-e2-seed1`. Run:
`runs/ppo_football_shaping/GFootball-5_vs_5-v0__fcaacbd5b02534fd__1__20261024_192021`.
Painel: <http://127.0.0.1:8766>. Código de início preservado em
`logs/source-e2-start-20261024.zip`. Primeiro checkpoint validado no passo 100.352,
incluindo pesos finitos, estado do Adam e métricas de recompensa persistidas.

Antes do início, 35 testes passaram. Um smoke real em 5_vs_5 concluiu 8.192 passos
e confirmou `retorno = saldo + bônus`, com exclusão das chamadas de autoreset.
Log: `logs/e2-metrics-smoke.log`. Esse smoke não entra nos resultados de E2.

## Hipótese e motivo observado

E0 e suas variantes de seleção não marcaram contra builtin na comparação D1
(20 jogos argmax e 60 com amostragem). Alterar a seleção introduziu comandos de
passe, mas não resolveu o ataque. E2 testa se o feedback intermediário de avanço
facilita aprender a criar oportunidades antes de conseguir marcar gols.

Essa é uma hipótese: D1 não provou que a recompensa seja a causa do problema.

## Comparação controlada

- Referência: `configs/ppo_football_baseline.yml`, E0, seed 1.
- Variante: `configs/ppo_football_shaping.yml`, E2, seed 1.
- Única mudança nos parâmetros de treino: `env_kwargs.rewards`, de `scoring`
  para `scoring,checkpoints`. A igualdade das demais chaves YAML foi verificada.
- Treino iniciado do zero, sem `--resume` e sem carregar pesos E0.
- Mesmo cenário 5_vs_5, builtin, um jogador, simple115v2, MLP 256, PPO e orçamento
  de 2.097.152 passos, quatro ambientes na RTX 4060 Ti.
- Checkpoints a cada 100.000 passos ou 300 segundos, ao fim da atualização;
  conserva cinco. Mesma pausa por arquivo STOP e retomada por `--resume`.

O bônus padrão paga +0,1 por nova faixa de aproximação ao gol com posse do jogador
controlado. São dez faixas, uma coleta por episódio; marcar o primeiro gol paga
também as faixas faltantes. Não há novo bônus após esgotá-las, e não é uma
recompensa direta por passes para companheiros controlados pela IA.

## Métricas, sem mudar a otimização

Além das métricas existentes, o PPO agora lê `info.score_reward` e registra:

- `football/scoring_mean_last100`: média do saldo de gols dos últimos até 100
  episódios completos, sem bônus.
- `football/bonus_mean_last100`: média do bônus dos mesmos episódios.
- `football/scoring_total`, `football/bonus_total`: componentes cumulativas das
  transições observadas, incluindo episódios ainda em andamento.
- `football/measured_steps`: transições com informação de recompensa disponível.

O registro ocorre antes do bootstrap de limites de tempo e não modifica a
recompensa enviada ao PPO. Ações, atualização, sementes e hiperparâmetros permanecem
iguais. Testes verificam decomposição, máscara de autoreset e persistência. Na
retomada, históricos completos e totais são restaurados, mas acumuladores de
episódios parciais são descartados porque as partidas reiniciam. Os totais podem
incluir trechos de partidas interrompidas; não interpretá-los como média de jogos.

O painel E2 usa a porta 8766 e apresenta recompensa total, saldo e bônus em
gráficos separados. A avaliação automática ao fim do treino usa a configuração
de treino e, portanto, retorna recompensa com bônus; ela não substitui a arena.

## Critério de avaliação

Ao terminar: congelar checkpoint final, exportar com argmax, executar `arena.check`
e comparar com E0 usando agenda comum de seeds, dois lados e random/builtin.
Medir gols, W/D/L e saldo; usar vídeos e comandos com posse como diagnóstico.
Não selecionar a variante por retorno com bônus, que não é comparável ao retorno
scoring de E0. Confirmar qualquer ganho com seeds novas e múltiplas seeds de treino.
Este primeiro E2 é um piloto, não evidência suficiente para escolher o agente final.

## Reproduzir

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run -d --name futebol-rl-e2-seed1 -T gfootball python -u train.py --config ppo_football_shaping
```

O comando acima cria um treino novo. Para continuar um já iniciado, use seu run:

```powershell
$run = 'runs/ppo_football_shaping/GFootball-5_vs_5-v0__fcaacbd5b02534fd__1__20261024_192021'
New-Item -ItemType File -Path "$run/STOP" -Force
```

Aguarde `paused` no status. Depois:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run -d -T gfootball python -u train.py --resume $run
```

Não rode dois processos no mesmo run. O identificador real da execução e o PID
do painel são registrados em `logs/active-training-e2.json`.
