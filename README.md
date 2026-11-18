# RL_football

Projeto de aprendizado por reforço para **Google Research Football**, com treino,
checkpoints, diagnóstico de comportamento e submissões para o torneio **5 × 5**.
Estado publicado: **31/10/2026, E0–E9**.

## Comece aqui

- [Integração A+B+C e piloto na RTX 4090](docs/integracao-frentes.md)

- [Frente C: reproduzir a liga do zero, avaliar e retomar](docs/frente-c.md)

- [Instalação, execução, pausa, retomada e avaliação](docs/guia-execucao.md)
- [Estado atual e resultados E8/E9](docs/estado-publicado.md)
- [Histórico do projeto e índice dos experimentos](PROJETO.md)
- [Modelos e dados para download](https://github.com/LeonardoLimaz/RL_football/releases/tag/snapshot-2026-10-31)
- [README da base e documentação original](README.upstream.md)

O Git contém código, configurações, testes, documentação e resumos de resultados.
A release contém **checkpoints, métricas, jogos, diagnósticos, submissões e vídeos**.
Restaure esses artefatos para reproduzir E8/E9 ou usar os agentes treinados.

## Instalação e primeiro teste

Use Git e Docker Desktop com contêineres Linux (WSL2 no Windows). Execute na raiz
do clone. O motor GRF roda no Linux; Python nativo serve para ferramentas e monitor.

```powershell
git clone https://github.com/LeonardoLimaz/RL_football.git
cd RL_football
# Só na primeira instalação; preserve seu .env caso já exista.
"MUJOCO_GL=egl`nWANDB_MODE=disabled" | Set-Content .env
docker compose build gfootball
docker compose run --rm gfootball python train.py --config ppo_football_smoke
```

Esse teste usa CPU, gol vazio e 4.096 passos. Confirma a instalação; não é
evidência de desempenho. Para GPU, agentes treinados e continuação dos experimentos,
siga o [guia completo](docs/guia-execucao.md). Não são necessárias chaves de serviços.

## Como funciona

E0–E7 exploraram PPO com um jogador, recompensas, currículo, observação e máscaras.
E8 passou para **IPPO com rede compartilhada por quatro jogadores de linha**,
mantendo o goleiro com a IA do jogo. Cada jogador recebe 114 features e uma máscara
de 19 ações do encoder `basic_5`, adaptado do DB-Football. A rede usa LayerNorm,
MLPs de 256/128/64 unidades e PopArt no valor; o treino combina builtin, E6 e
snapshots próprios. Não há crítico centralizado nem rede recorrente.

E9 continuou o E8 em dois braços: controle e potencial ofensivo com redução
gradual da entropia. Ambos concluíram 2.097.152 passos adicionais. **A seleção
manteve o checkpoint inicial nos dois braços: a melhora pretendida não foi
demonstrada.** Gols no placar não comprovam comandos de chute ou passes úteis.
Veja os dados e limites no [resumo publicado](docs/estado-publicado.md).

## Organização

| Caminho | Conteúdo |
|---|---|
| `algorithms/`, `networks/`, `core/` | PPO, redes, encoder, recompensas, eventos e checkpoints |
| `scripts/train_db5.py`, `scripts/train_db5_attack.py` | Treinos E8 e E9 |
| `scripts/run_db5_attack_experiment.py` | Comparação E9, avaliação e retomada |
| `scripts/monitor_training.py` | Painel local de progresso |
| `configs/` | Configurações YAML de PPO e atividades da base |
| `arena/` | Interface e verificador oficial da submissão |
| `docs/`, `reports/` | Protocolos, análises, resumos JSON e proveniência |
| `runs/`, `results/`, `submissions/`, `videos/` | Artefatos da release, ignorados pelo Git |

A2C, DQN e SAC preservados da base incluem exercícios incompletos e não fazem
parte do agente de futebol. A CI exclui esses três exercícios. Testes com GRF
precisam de Docker; CI comum não substitui `arena.check`. O relatório final de
seis páginas e os slides ainda não foram produzidos.

## Créditos e licenças

Base: [BrunoBSM/t-zero-learning](https://github.com/BrunoBSM/t-zero-learning),
commit `6729aa1cf97aebd7be3b774b0462755210f247f3`; histórico e
[README original](README.upstream.md) preservados. Licença da base: [MIT](LICENSE).

Encoder adaptado de [DB-Football](https://github.com/Shanghai-Digital-Brain-Laboratory/DB-Football),
revisão `a89b2c230e68e37752be6bb912c39d87796039da`, com
[licença Apache 2.0 e atribuição](core/DB_FOOTBALL_LICENSE.md).
Também analisamos [cuju](https://github.com/AndreKoraleski/cuju):
[comparação e limites de adaptação](docs/analise-db-football-cuju.md).
O motor [Google Research Football](https://github.com/google-research/football)
é uma dependência externa compilada pela imagem Docker.
