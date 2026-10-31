# Validação inicial — 23/10/2026

## Ambiente observado

- Windows; Python 3.13, PyTorch `2.11.0+cu128` no ambiente local de testes.
- CUDA disponível; GPU identificada como NVIDIA GeForce RTX 4060 Ti (8 GB).
- Docker Desktop iniciado com motor Linux; 16 CPUs lógicas e aproximadamente
  15,6 GiB de RAM disponíveis ao motor.
- A imagem `t-zero-gfootball` ainda não estava instalada na verificação inicial.
- `.venv` usa os pacotes do Python local, com Gymnasium 1.2.0 e python-dotenv 1.1.1
  instalados dentro dela. Não é o ambiente oficial da correção: a imagem da
  disciplina fixa outras versões, incluindo PyTorch 2.9.1.

## Verificações concluídas

**64 testes passaram**, em 12,72 segundos no último conjunto executado:

```powershell
.venv\Scripts\python -m pytest tests/test_ppo.py tests/test_checkpoint.py tests/test_football_training.py tests/test_config_roundtrip.py tests/test_configs_load.py tests/test_config_reference.py 'tests/test_train_smoke.py::test_train_smoke[ppo]' 'tests/test_resume_smoke.py::test_resume_continues_training[ppo]' -q
```

A execução usou uma pasta temporária própria dentro de `.pytest_cache`, pois a
pasta temporária padrão do pytest nesta máquina apresentava erro de acesso.

Cobertura relevante:

- GAE, objetivo recortado do PPO, gradientes e diagnósticos de KL.
- Tratamento distinto de término real e limite de tempo.
- Checkpoints: leitura, rotação, restauração de RNG e resistência a falha de escrita.
- Pausa por `STOP`, restauração exata dos pesos e estado do Adam, continuidade dos
  contadores e histórico, conclusão preservando checkpoints.
- Salvamento por tempo mesmo com agendamento por passos desativado.
- Treino/retomada com os subprocessos reais de `AsyncVectorEnv`, em CartPole.
- Exportação da política determinística para TorchScript com equivalência de ações
  em lote de observações numéricas de 115 dimensões; isto NÃO é um teste na arena.
- Leitura de métricas pelo monitor: registros parciais, duplicatas e retomada.
- Configurações YAML e referência de configuração atualizada.

O PyTorch local emitiu três avisos de descontinuação de APIs de TorchScript; a
exportação mantém o formato exigido pelo exportador da base da disciplina.

Também passaram: validação dos dois arquivos Compose (CPU e sobreposição GPU),
checagem de sintaxe JavaScript do monitor e `git diff --check`.

O monitor respondeu HTTP 200 e foi aberto no navegador com dados do teste de
retomada: status concluído, 48 passos, três registros de métricas e três
checkpoints. Curvas e lista de checkpoints foram conferidas visualmente.

## O que estes testes não demonstram

Não houve treino de futebol, medição de força do agente nem `PASS` do verificador
oficial nesta etapa. Os testes de treinamento usam CartPole para verificar o
mecanismo de otimização e retomada. Não interpretar suas recompensas como
resultados do projeto.

Próxima validação no ambiente oficial: construir a imagem, rodar
`ppo_football_smoke`, exportar um checkpoint intermediário, executar `arena.check`
e uma partida completa. Só então medir velocidade do simulador e iniciar o piloto
`ppo_football_baseline`.
