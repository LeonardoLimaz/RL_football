# Validação da publicação — 31/10/2026

- `pytest-football.xml`: 273 testes rápidos aprovados no Docker GRF, 14 lentos
  não selecionados. Foram excluídos os arquivos dos exercícios A2C/DQN/SAC.
- `pytest-ppo-smoke.xml`: 6 testes de treino curto/retomada PPO aprovados no Docker.
- `pytest-artifacts.xml`: 7 testes do restaurador aprovados no Windows: repetição,
  preservação de arquivos locais, rejeição de caminhos inválidos e corrupção.
- Restauração real dos quatro pacotes em pasta separada: 5.587 arquivos,
  verificados por SHA-256 antes da extração.
- `arena-restored.json`: verificador oficial PASS no código do commit exportado
  com os artefatos restaurados: 2.400/2.400 ações do probe reproduzidas e partidas
  completas contra random/builtin. O aviso de concentração em uma ação permanece;
  PASS certifica compatibilidade, não desempenho competitivo.

Comando Docker da suíte rápida: `python -m pytest -m 'not slow' -q
--ignore=tests/test_a2c.py --ignore=tests/test_dqn.py --ignore=tests/test_sac.py`.
Smoke: `python -m pytest -m slow -k ppo -q`.
Os testes do restaurador foram adicionados após a suíte rápida e executados
separadamente; não some as contagens como evidência de uma única execução.

A tentativa inicial da suíte ampla encontrou exercícios incompletos da base
(`NotImplementedError` em A2C/DQN/SAC e cadastro smoke DQN ausente). Não foram
implementados algoritmos fora do escopo para ocultar essas falhas. A referência
de configuração estava desatualizada e foi regenerada. A CI verifica os testes
rápidos aplicáveis e os smoke PPO; sem o motor GRF, alguns testes são pulados.
Relatórios anteriores de `arena.check` estão em `reports/snapshot`.
