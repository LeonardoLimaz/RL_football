# E5 — máscara conservadora de ações

Protocolo registrado em 29/10/2026, antes do treino de produção.

## Motivação e hipótese

E4 concluiu 2.097.152 slots e 280 partidas: contra builtin, E4 fez 1V/7E/32D,
17–95 gols; E2 fez 0V/9E/31D, 19–79. Diferença de saldo E4−E2 = −0,45/jogo,
IC95% exploratório [−1,075; +0,150], sem melhora geral demonstrada. Ambos não
pediram chute ou passe com posse nas partidas registradas. Comandos não são
eventos efetivamente realizados; outros jogadores usam a IA do jogo.

O D2 já havia encontrado redução de probabilidade de chute nas mesmas observações
após o currículo. O DB-Football usa máscaras condicionais; isso motiva a hipótese
de que reduzir ações sem efeito pode melhorar a exploração. Não demonstra que
essa seja a causa da falta de passes/chutes. Este experimento não força chutes.

## Diagnóstico prévio D3

`scripts/run_e4_diagnostic.py` exporta o mesmo ator E4 para argmax e amostragem
com temperatura 1. Verifica hash idêntico, reprodução de 600 observações e
`arena.check` de ambos. São 160 jogos: 10 seeds de ambiente a partir de
2026110800, dois lados, random/builtin e três seeds de ações para amostragem.
O controle argmax aparece uma vez por seed/lado/adversário. Intervalos usam
blocos de seed de ambiente; repetições não são novos treinos independentes.

Registra probabilidades médias condicionais à posse, proximidade da bola
(distância euclidiana <= 0,05) e posse na região x>=0,64, |y|<=0,27. As médias
usam estados visitados por cada política e não são uma comparação nos mesmos
estados. Frames correlacionados não são réplicas. A instrumentação acrescenta
custo e não deve ser usada como benchmark de inferência. Não altera pesos.

Resultados: `results/d3_e4_selection/`. Cada partida é persistida. Um arquivo
`STOP` nessa pasta impede novos jogos; os jogos em andamento terminam antes da
pausa. Repetir o comando retoma. Submissões em `submissions/d3_e4_selection/`.

## Intervenção E5

`conservative_v1` em `core/football_features.py`:

- Bloqueia soltar direção/sprint/drible quando o respectivo comando não está ativo.
- Em jogo normal, sem posse do jogador controlado e com bola a mais de 0,05,
  bloqueia passes, chute e drible. É uma heurística, não uma regra de legalidade
  do motor: comandos antecipados distantes podem ter utilidade.
- Mantém passes/chutes de primeiro toque com bola próxima, mesmo livre ou com o
  adversário. Mantém essas ações em todas as bolas paradas.
- Bloqueia carrinho quando o jogador controlado possui a bola.
- Esperar e movimentar permanecem disponíveis. Não restringe região de chute.

A observação transporta 139 features + 19 flags, mas ator e crítico recebem
somente as 139 features. Os flags mascaram logits, são guardados no rollout e
usados também no cálculo dos log-probs de PPO. Mesma MLP 2×256, número de
parâmetros e inicialização de E4. Exportação copia o encoder e incorpora a máscara
no TorchScript. Não há correção de ações depois da distribuição.

Treino do zero, seed 1, mesmo GRF, quatro ambientes, 2.097.152 slots,
`scoring,checkpoints`, gamma 0,99 e todos os demais hiperparâmetros de E4.
Sem transferência de pesos/Adam e sem mudança de taxa de aprendizado, adversário
ou recompensa. O E4 concluído é reutilizado como controle de mesmo orçamento.
A entropia bruta pode diminuir simplesmente porque menos ações estão disponíveis;
essa queda isolada não demonstra perda de exploração.

## Avaliação e execução

Runner: `scripts/run_action_mask_experiment.py --root runs/experiments/e5_mask_seed1`.
Smoke: mesmo runner com outra raiz e `--smoke`, orçamento 4.096; somente integração.
O controle reutilizado no smoke tem orçamento maior e não participa de inferência
sobre desempenho.

Após o treino: exportar checkpoint final por orçamento fixo, executar
`arena.check`, depois 280 partidas: candidato/E4 contra random, builtin e E2,
mais candidato contra E4; 20 seeds a partir de 2026110900, ambos os lados.
Critério principal: saldo, vitórias e confronto direto. Comandos de chute/passe
com posse são secundários; mais comandos não bastam para aprovar uma mudança.
Uma seed de treino é um piloto; confirmar melhorias em novas seeds antes de
selecionar o agente final. Dados brutos em `results/e5_mask_seed1/`.

Checkpoints no início, aproximadamente a cada 100 mil slots ou cinco minutos,
e ao pausar/terminar; mantém cinco recentes. `STOP` na raiz do experimento pede
pausa segura. Modelo, Adam, RNGs, contadores e histórico são restaurados; partidas
reiniciam. Hashes de código/configuração recusam retomada incompatível. Exportação
usa pasta temporária para permitir recuperação de interrupção antes de concluir.

Não iniciar automaticamente recompensa por assistência, máscara tática, gamma,
cuju ou self-play dentro deste run. Cada mudança exige novo protocolo e resultados.

## Validação antes da produção

19 testes passaram: máscara/primeiro toque/bolas paradas, igualdade dos pesos
iniciais e valor do crítico, log-probs do PPO, gradientes finitos, TorchScript,
regressões de features, checkpoints, limites de tempo e retomada.
O primeiro smoke completou 4.096 slots e `arena.check` PASS, com 600/600 ações
reproduzidas e inferência média de 0,30 ms. No segundo smoke, houve pausa real em
2.048, restauração do checkpoint e término em 4.096, novamente com PASS.
Esses testes validam integração, não desempenho competitivo.

O diagnóstico D3 continua em paralelo ao início do E5. Essa sobreposição pode
afetar o tempo de parede; comparar força pelo orçamento de interações e não
interpretar a velocidade desse trecho como benchmark isolado de hardware.

## Início de produção

E5 iniciado às 16:03 de 29/10/2026 (Brasília), container
`futebol-rl-e5-mask-seed1`. Run:
`runs/e5_mask_seed1_masked/GFootball-5_vs_5-v0__2cb4d1ab22a12977__1__20261029_190308`.
Fonte congelada em `logs/source-e5-start-20261029.zip`, 166 arquivos.
Monitor http://127.0.0.1:8769/; ponteiro em `logs/active-training-e5.json`.

Pausar criando `runs/experiments/e5_mask_seed1/STOP` e aguardar `paused`.
Depois de o container encerrar, retomar com
`docker start futebol-rl-e5-mask-seed1`. Não iniciar outra cópia na mesma pasta.
O teste de retomada preservou o contador de atualizações/Adam de 32 para 64,
em vez de reiniciar o otimizador. As partidas recomeçam ao retomar.

## Encerramento

Treino e avaliação concluídos em 29/10, às 17:36 e 17:57 (Brasília), respectivamente.
Ver `resultados-e5.md` e `resultados-d3.md`. E5 não demonstrou melhora geral e
continuou sem pedidos de passe/chute com posse no argmax. Monitor restaurado
após falha de inicialização; nenhum treinamento permaneceu pendente nesse run.
