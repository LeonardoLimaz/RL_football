# Frente C — self-play a partir da main

Base de código verificada em 10/11/2026: [main no commit 03bfc8f](https://github.com/LeonardoLimaz/RL_football/tree/03bfc8faeb142a4a3113eaffcbb04e5848dd1283). A equipe compartilha esse ponto de partida. Este plano adota a interpretação estrita de “somente a main”: uma pessoa com um clone limpo e o ambiente Docker deve conseguir reproduzir o experimento. Os pesos e adversários usados aqui serão gerados pelo próprio procedimento. As decisões abaixo são propostas da frente C para revisão da equipe.

**Pergunta da [issue #4](https://github.com/LeonardoLimaz/RL_football/issues/4):** treinar mais contra os adversários em que a política tem dificuldade melhora o desempenho no 5×5 contra um painel comum?

## 1. Criar a frente e verificar a instalação

Em um **clone novo** (nesse caso, `origin` aponta para o repositório da equipe):

```powershell
git clone https://github.com/LeonardoLimaz/RL_football.git
cd RL_football
git rev-parse HEAD
git switch -c codex/frente-c-selfplay 03bfc8faeb142a4a3113eaffcbb04e5848dd1283
```

No checkout atual da máquina de Leonardo, a equipe está no remoto `github`; `origin` é o repositório da disciplina. Usar o hash acima evita confundir as duas bases. Seguir as etapas de instalação CPU/GPU do [guia da main](guia-execucao.md), criar o `.env` local e executar o smoke CPU `docker compose run --rm gfootball python train.py --config ppo_football_smoke`. Esse smoke confirma o motor e o PPO de um jogador. O smoke multiagente da frente vem na etapa 4.

| Disponível na main | Uso na frente C |
|---|---|
| `networks/db5_ippo.py` e `scripts/train_db5.py` | Política IPPO de quatro jogadores, atualização PPO, checkpoint e exportação. O treinador histórico cita E6 no controle e E2 na avaliação final, caminhos ausentes no clone. |
| `envs/custom_envs/gfootball.py` e `scripts/db5_runtime.py` | Ambiente com `builtin`, `random` e submissões próprias; sorteio e troca de adversário no início de uma partida. |
| `scripts/db5_attack_runtime.py::evaluate_match` | Partida com seed e lado explícitos, gols e contadores de posse/oportunidades/comandos. |
| `arena.check`, monitor e resumos em `reports/` | Verificação da submissão, monitoramento e contexto histórico. Os resumos publicados permitem consultar resultados; os checkpoints históricos são anexos de release. |

**Primeiro trabalho de código:** criar na sua branch um ponto de entrada, por exemplo `scripts/train_population.py`, que aproveite o treino IPPO da main e leia por configuração a inicialização, a população e os alvos de avaliação, inclusive os da avaliação final. O nome é proposto. Os comandos E8/E9 do guia dependem de arquivos externos ao clone. Validar os caminhos no início e emitir erro identificando o adversário que falta. A mesma configuração deve funcionar numa pasta onde nunca existiram `runs/`, `results/` ou `submissions/`.

## 2. Construir uma referência reproduzível (B0)

- [ ] Rodar **uma preparação compartilhada** do IPPO de quatro jogadores inicializado do zero no 5×5. Proposta inicial: seed 83, adversário `builtin`, recompensa `5 * scoring`, configuração de rede e PPO da main. Usar `builtin` e `random` para verificar a avaliação desde o primeiro marco.
- [ ] Proposta para orçar a preparação: piloto de 524.288 transições, com checkpoint e exportações nos marcos 262.144 e 524.288. Guardar passos, pesos, Adam, PopArt, hashes e configuração. A última versão é a referência **B0**. Os dois snapshots exportados, identificados por hash, são candidatos a adversários históricos. Verificar `arena.check`, identidade distinta e comportamento no painel. Se ambos tiverem praticamente o mesmo comportamento, registrar a limitação e ampliar a preparação antes de congelar o protocolo.
- [ ] Criar manifesto com IDs, origem, passo, versão do motor e hashes dos pesos/código de inferência. Fixar B0 e os oponentes para todos os braços e todas as seeds. Compartilhar o procedimento com A/B. Se os três decidirem usar B0 também como referência comum, compartilhar o mesmo artefato verificado ou o procedimento para sua reprodução.
- [ ] Iniciar cada continuação com os mesmos pesos/Adam/PopArt de B0. Atribuir seeds próprias aos workers e à nova continuação, pareadas entre variantes. Guardar B0 separadamente para medição no passo zero.

**Ponto de decisão sobre a release:** se a equipe esclarecer que “main” restringe o **código**, mas permite os [artefatos publicados com esse commit](https://github.com/LeonardoLimaz/RL_football/releases/tag/snapshot-2026-10-31), a preparação B0 pode ser substituída pelo E8 restaurado e pela população congelada do controle E9. Registrar essa escolha em todos os braços. Esta alternativa não exige código de outra branch. Uma mudança de população/inicialização exige nova série experimental.

## 3. Entregar o avaliador e fechar a comparação

- [ ] Criar uma entrada comum para qualquer pasta de submissão, agenda de jogos e pasta de resultados. Reutilizar `evaluate_match`. Registrar candidato, adversário, hashes, seed, lado, modo de ação, placar da perspectiva do candidato, duração e erros. Reaproveitar jogos já completos somente quando a identidade inteira da avaliação coincidir.
- [ ] Montar ida e volta para cada seed de jogo, com partidas completas de 5×5. Separar os bancos usados para atualizar os pesos do sorteio, selecionar checkpoints e executar o teste final. Compartilhar agenda e métrica com os outros integrantes. Reservar um adversário adicional para o teste final se houver um agente elegível que ficou fora de treino e seleção; indicar o alcance dos resultados quando houver apenas seeds inéditas.
- [ ] Congelar painel e métrica antes de treinar. Exemplo de painel primário para o caminho estrito: `builtin` e os dois snapshots verificados de B0, pesos iguais por adversário. `random` serve como diagnóstico adicional. Métrica por adversário: `(vitórias + 0,5 × empates) / jogos`. Relatar também V/E/D, gols e pior adversário.
- [ ] Escolher antes dos runs as seeds, o orçamento, os marcos de seleção e a margem mínima de ganho que justificaria adoção. Proposta: um par piloto e, conforme o custo medido, três a cinco pares de seeds de treino com resultados individuais. Uma única seed fornece uma evidência exploratória. O número escolhido é uma decisão da equipe; a main não impõe cinco seeds nem traz o agregador da outra branch. Calcular primeiro a média do painel para cada seed de treino e depois a diferença C1−C0 dentro do par. Se reportar intervalo por reamostragem, reamostrar pares de seeds de treino, explicitar a amostra pequena e mostrar as diferenças individuais.
- [ ] Pedir a um colega para avaliar uma submissão e reconstruir uma tabela dos JSONs. Para usar o avaliador como base compartilhada, abrir uma PR pequena para a main com o avaliador e o protocolo. Enquanto a PR aguarda revisão, a frente C já consegue avançar na própria branch.

## 4. Implementar e testar os três braços

| Braço | Implementação proposta | Comparação |
|---|---|---|
| **C0 — fixo** | 50% `builtin`, 25% snapshot intermediário e 25% snapshot final de B0. Sortear apenas no início da partida. | Controle treinado pelo mesmo orçamento adicional. |
| **C1 — adaptativo** | Mesmos adversários, hashes e pesos iniciais de C0. Ajustar apenas a probabilidade. | C1 contra C0 mede o efeito da frequência. |
| **C2 — self-play com entrada de snapshots** | Após medir C0/C1, abrir vagas para versões próprias recentes e congeladas. | C2 contra C1 mede o valor adicional da expansão da população. |

**Regra proposta para C1.** Em intervalos fixos (por exemplo, 262.144 transições), medir o candidato contra cada membro em seeds exclusivas do amostrador, com os dois lados. Executar o mesmo diagnóstico em C0. Se a rodada estiver completa, usar o score por oponente `s_i` e peso fixo `b_i`: calcular `u_i = b_i × (0,05 + (1 − s_i)²)` e `p_i = 0,5 × b_i + 0,5 × u_i / soma(u)`. A combinação preserva exposição a todos os adversários e aumenta a frequência dos mais difíceis. Manter os pesos anteriores durante rodadas incompletas. Gravar resultados, probabilidades e versão realmente sorteada por episódio.

**Regra proposta para C2.** Avaliar entrada a cada 524.288 transições; exigir exportação completa, identidade nova e `arena.check` aprovado. Reservar 20% da distribuição para até dois snapshots recentes, mantendo a mistura C1 nos 80% restantes. Antes da primeira entrada válida, usar C1 integralmente. Ao substituir uma vaga, arquivar o snapshot e manter o manifesto. Só incorporar agentes A/B em fase posterior identificada.

**Pausa e retomada.** Persistir população, pesos do sorteio, histórico, RNGs, rodada pendente e próxima atualização junto ao checkpoint do agente. Testar em smoke de 8.192 passos por braço, encurtando os intervalos do amostrador para exercitar o código. Pedir pausa via `STOP`, retomar, conferir hashes e completar a rodada. Verificar que troca de distribuição durante uma partida só muda o adversário do próximo episódio. Testar placar do candidato à direita e equivalência de C0 com a configuração fixa prevista.

## 5. Rodar, decidir e entregar

1. **Pilotar.** Um par C0/C1 com orçamento igual, por exemplo 524.288 transições por braço. Medir transições/s, partidas completas/hora, tempo de avaliação e espaço em disco. Confirmar que C1 alterou probabilidades e que os oponentes sorteados refletem a mudança. Fechar o orçamento da série antes de ver o teste final.
2. **Repetir.** Fixar mesmos workers, rede, recompensa, currículo, modo de ação, marcos e orçamento em todos os braços. Exemplo: 2.097.152 transições adicionais por braço custam 12.582.912 transições para três pares C0/C1 ou 20.971.520 para cinco, além do treino de B0, C2 e das avaliações. Com uma GPU, colocar os pares na fila; avaliar o ganho da 4090 usando também o custo de simulação em CPU.
3. **Selecionar e testar.** Escolher checkpoint pela média do painel de validação, com desempate pré-fixado, e guardar tanto o escolhido como o último. Exemplo de orçamento a pactuar: validação com 20 seeds × dois lados por adversário e teste final com 50 × dois. Publicar matriz candidato × adversário, diferenças pareadas, gols, dispersão entre seeds, tempo e duas curvas: probabilidades ao longo do treino e desempenho por adversário. Comparar também com o passo zero de B0.
4. **Integrar.** Entregar manifesto, amostrador independente e avaliador por PR. Testar a melhor combinação das frentes A/B com e sem o amostrador C, mantendo fixos ponto de partida, seeds e orçamento adicional. Registrar quais capacidades melhoraram e se houve perda contra alguma referência.
5. **Fechar a issue.** Anexar PR, protocolo, IDs dos runs, configs, hashes, checkpoints, log de pausa/retomada, matriz, dados por jogo e JSON de `arena.check`. Um segundo integrante deve conseguir restaurar o candidato e executá-lo. Concluir se vale adotar o amostrador, se a mistura fixa foi melhor ou se os dados ficaram inconclusivos.

**Primeira entrega prática:** em um clone limpo, rodar um smoke IPPO de quatro jogadores contra `builtin`, exportar um snapshot novo e avaliá-lo em duas partidas com a mesma seed, uma de cada lado. Isso prova que a Frente C já consegue gerar e avaliar seus próprios adversários usando a base acordada.
