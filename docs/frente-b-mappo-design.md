# Frente B — MAPPO × IPPO: decisões de arquitetura

2026-11-12 · livia

Branch sugerida: `codex/frente-b-mappo` · Referência: Yu et al., *The Surprising Effectiveness of PPO in Cooperative, Multi-Agent Games* (arXiv:2103.01955)

## Objetivo e hipótese

A Frente B compara o IPPO compartilhado do E8 com MAPPO, trocando o crítico local de cada jogador por um crítico centralizado que vê o estado conjunto da equipe durante o treino.

Hipótese: contexto de equipe no crítico reduz a variância da vantagem e torna o aprendizado mais estável. Superioridade não é presumida — resultado negativo também é entregável.

Responsável: integrante 2. Pré-requisito dos treinos comparativos: issue #1 (protocolo e orçamento comuns); a implementação pode avançar em paralelo.

## Princípio CTDE — o que muda e o que não muda

MAPPO segue o padrão CTDE (treino centralizado, execução decentralizada): **só o crítico muda**. O ator continua decidindo com a própria observação e a exportação do E8 fica idêntica — o checkpoint da arena carrega apenas o ator.

| Componente | IPPO (E8, atual) | MAPPO (Frente B) |
|---|---|---|
| Ator (política) | Rede compartilhada, 114 features + máscara de 19 ações por jogador | **Idêntico** — não muda |
| Encoder / máscara | basic_5 (DB-Football) | **Idêntico** |
| Inferência / exportação | Decentralizada, por jogador | **Idêntica** — o crítico centralizado não acompanha a inferência |
| Entrada do crítico | Observação local do jogador (114) | Estado global: observações conjuntas dos 4 jogadores |
| Crítico | V(s) por jogador | V centralizado, só existe durante o treino |
| LayerNorm / PopArt | Por jogador | Mantido, consistente com a escolha do crítico (ver decisões) |

## Decisões de design

Seis decisões fecham o escopo do primeiro comparativo. Em cada ponto, a escolha é a opção mais simples, para isolar a mudança do crítico.

1. **Crítico: V único.** Rede separada do ator (MLP 256/128/64 + LayerNorm, como no E8); entrada = estado global, saída = um V compartilhado pelos 4. V por jogador fica para variante posterior.
2. **Estado global: concatenação crua (4 × 114).** Observações dos 4 jogadores no instante t, sem enxugar — o crítico é descartado na exportação, então sua entrada não afeta o agente final. Nada de informação posterior à ação.
3. **Goleiro: incluído se o encoder expuser com facilidade.** Contexto de equipe legítimo, como flag; ele segue com a IA do jogo e não é agente.
4. **GAE e terminais.** Vantagem com o V global, amostras agrupadas por (partida, jogador); `done` não propaga entre episódios. Vigiar o eixo "jogador" em reshapes — principal fonte de bug.
5. **PopArt: estatística única.** Consistente com o V único; salva no checkpoint para retomada fiel.
6. **Config seletor `ippo | mappo`.** Um campo no YAML; ator, encoder, máscara e exportação comuns aos dois — só o crítico e o cálculo da vantagem divergem.

## Testes e validação

Validar localmente contra o GRF em Docker — CI comum não cobre.

- [x] Shapes multiagente: dimensão (partida, jogador) correta em ator, crítico e vantagem; nenhum reshape silencioso trocando eixos.
- [x] Retornos / terminais: GAE não vaza entre episódios; `done` zera o bootstrap no limite da partida.
- [x] PopArt: a desnormalização recupera a escala original; estatística consistente com V único ou por jogador.
- [x] Retomada: pausar e retomar reproduz o estado (política, crítico, PopArt, otimizador) — smoke 2048 → 8192.
- [x] Equivalência treino × exportação: a política exportada (com máscaras, 4 jogadores) produz as mesmas ações do treino; o crítico centralizado não precisa acompanhar.
- [x] `arena.check` PASS na imagem oficial.

## Protocolo de comparação MAPPO × IPPO

A comparação só vale com tudo igual exceto o crítico: currículo, recompensa, adversários, orçamento e seeds idênticos nos dois braços.

- Orçamento igual; preservar os dois contadores (`global_step` e `env_steps`).
- Seeds: 1 para desenvolver, 3 por braço para o resultado final (pesado na RTX 4060 Ti, provável na 4090; depende da issue #1).
- Avaliação: separar a seleção de checkpoint da avaliação final, em partidas novas; lados alternados, adversários fixos (random, builtin, template, snapshots).
- Métricas: W/D/L, gols, saldo, IC95%, estabilidade, custo de tempo e memória.
- Reward de treino é diagnóstico; gols no placar não comprovam passes ou finalizações úteis.
- Registrar resultado negativo.

## Integração

O treinador expõe pontos de integração para as outras frentes, sem nunca combinar pesos incompatíveis:

- Frente A (currículo / cenários): o treinador MAPPO recebe os cenários pela mesma interface do IPPO.
- Frente C (adversários): a seleção de população de adversários vem da frente C.
- Mudanças incompatíveis entre frentes exigem plano explícito de transferência ou novo treino — nunca combinação direta de pesos.

## Implementação (12/11/2026)

O MAPPO entrou no mesmo treinador do E8 (`scripts/train_db5.py`), escolhido pelo campo `critic: ippo | mappo`. Ator, encoder, máscara, recompensa, adversários, avaliação e exportação são o mesmo código nos dois braços.

| Arquivo | Papel |
|---|---|
| `networks/db5_mappo.py` | `DB5MAPPOPolicy`: ator do E8 + crítico centralizado (LayerNorm → 256/128/64 → V); `global_state`; `export_module()` exporta só o ator (`DB5Actor`) |
| `networks/db5_ippo.py` | Refatoração sem efeito numérico: `mlp(..., inputs)`, `masked_logits`, `critic_input`, `export_module` |
| `scripts/db5_runtime.py` | `encode_team(raw, goalkeeper)`: linha opcional do goleiro (IA) só para o crítico |
| `scripts/train_db5.py` | `--critic`, `--critic-goalkeeper`, `--config <yaml>`; `update(..., critic_inputs)`; métricas `losses/explained_variance` e `db5/advantage_std` nos dois braços |
| `configs/frente_b/{ippo,mappo}.yml` | Braços pareados; diferem só em `critic` / `critic_goalkeeper` |
| `tests/test_db5_mappo.py`, `tests/test_db5_mappo_trainer.py` | Testes unitários e treinador ponta a ponta com worker falso (sem GRF) |

Como cada decisão aparece no código:

1. **V único.** O crítico recebe o estado global e devolve um escalar por instante. Esse V é **replicado no eixo jogador** (`[T, E, 4]`, mesmo valor). Assim `gae()`, os minibatches do PPO (mesmos índices, épocas e parada por KL) e a perda do crítico (média ponderada igual por estado) seguem o código do E8 sem alteração. A vantagem é idêntica para os 4 jogadores, como em um V único calculado em `[T, E]` (há teste comparando as duas formas).
2. **Estado global** = concatenação crua, por ordem de jogador, das 114 features físicas (sem as 19 disponibilidades) no mesmo instante t: 4 × 114 = 456 ou 5 × 114 = 570 com goleiro.
3. **Goleiro incluído por padrão no MAPPO** (`critic_goalkeeper: true`). O encoder expõe o goleiro sem esforço: a mesma observação crua codificada com `active` = jogador de papel 0. `sticky_actions` pertence ao jogador controlado, então é zerado na linha do goleiro. A linha nunca chega ao ator.
4. **Terminais.** O `done` zera bootstrap e traço de GAE, como no E8. Os eixos `[tempo, ambiente, jogador]` são verificados em `update()`, que recusa entradas com eixos iniciais divergentes.
5. **PopArt único.** A estatística é escalar e fica nos buffers do modelo e no checkpoint. Como recebe os retornos replicados nos 4 jogadores, o decaimento por transição (`beta^4`) é igual ao do E8. Assim, a velocidade de adaptação do PopArt não vira uma segunda diferença entre os braços.
6. **Seletor.** `config.yml` do run grava `critic`, `critic_goalkeeper` e `critic_state`. A retomada recusa trocar o braço num run existente, e pesos de um braço não carregam no outro.

O braço IPPO continua numericamente idêntico ao E8: uma verificação contra o `HEAD` deu pesos e métricas bit a bit iguais após um update. O hash de fonte muda, então runs E8/E9 antigos não são retomados com este código; eles já estão concluídos.

### Estado da validação

Feito localmente (Windows, PyTorch 2.9.1 CPU):

- Shapes (tempo, ambiente, jogador) do estado global, crítico, vantagem e update; recusa de eixos trocados.
- GAE com V global sem vazar entre partidas; equivalência com o V calculado em `[T, E]`.
- PopArt único: preserva valores ao atualizar e recupera a escala original na desnormalização.
- Checkpoint restaura crítico, PopArt e Adam exatamente.
- A exportação contém só parâmetros `actor.*`; política exportada e `agent.py` gerado dão as mesmas ações do ator de treino com máscara.
- Treinador ponta a ponta com worker falso: pausa após 2 updates, retomada até 4, métricas sem duplicação, troca de braço recusada. Cobre os dois braços.

Feito no Docker com GRF em 13/11/2026: imagem CPU `t-zero-gfootball:latest`, o serviço `gfootball` da disciplina. A GPU desta máquina é uma GTX 1650 e falta espaço em disco para a imagem CUDA. Adversários restaurados da release `snapshot-2026-10-31`, com SHA-256 verificado.

```powershell
docker compose run --rm -T gfootball python -m pytest -q tests/test_db5_mappo.py tests/test_db5_mappo_trainer.py tests/test_db5_ippo.py tests/test_db5_export_io.py
docker compose run --rm -T gfootball python -u -m scripts.train_db5 --config configs/frente_b/mappo.yml --run runs/frente_b/mappo_smoke1 --device cpu --steps 8192 --eval-every 4096 --eval-seeds 1 --final-eval-seeds 1 --checkpoint-every 2048 --pause-after-updates 2
docker compose run --rm -T gfootball python -u -m scripts.train_db5 --config configs/frente_b/mappo.yml --run runs/frente_b/mappo_smoke1 --device cpu --steps 8192 --eval-every 4096 --eval-seeds 1 --final-eval-seeds 1 --checkpoint-every 2048
docker compose run --rm -T gfootball python -m scripts.validate_db5_worker runs/frente_b/mappo_smoke1/snapshots/gs0 --goalkeeper --out results/frente_b/worker_goalkeeper.json
```

| Validação | Resultado |
|---|---|
| Testes na imagem (Linux) | 23 passaram |
| Smoke, fase 1 | Pausa em 2048 (2 updates). O checkpoint guarda crítico 570 → 256, ator 114 → 256, PopArt (média −0,125, desvio 1,063), Adam e o RNG dos 4 workers |
| Smoke, fase 2 | Retomada 2048 → 8192 sem passos duplicados ou perdidos (`metrics.jsonl`: 1024 … 8192). Marcos gs0/gs4096/gs8192, `status: completed` |
| Export | Só parâmetros `actor.*`, 2,8 MB (E8: 3,1 MB). Probe 2400/2400 ações reproduzidas nos três snapshots |
| `arena.check` final (gs4096, selecionado) | **PASS**: manifest, tamanho, carga 1,35 s, probe 100%, partidas completas contra random e builtin, `act()` média 0,69 ms |
| Worker real com goleiro | **PASS**: partida de 3001 passos, linha 5 com papel 0 e drible/sprint zerados, 4 controlados sem papel 0, recompensa = 5 × saldo, reset automático |

Logs em `logs/frente_b/`; run em `runs/frente_b/mappo_smoke1` (fora do git). Placares de 8192 transições validam a plumbing, não a qualidade do futebol. A comparação na GPU (4060 Ti/4090) precisa repetir pelo menos o smoke com `--device cuda`. Seeds e orçamento finais dependem da issue #1.

### Pendências da issue #3 fora deste escopo

- **Transferência da política:** os dois braços começam do zero, sem pesos do E8. Se a equipe quiser partir do ator do E8, isso pede um plano explícito: o crítico centralizado não tem pesos de origem.
- **Integração A/C:** cenário (`5_vs_5`) e população de adversários continuam fixos no código do E8. Os dois braços compartilham esses pontos, mas eles ainda não estão expostos como configuração para as frentes A e C.
