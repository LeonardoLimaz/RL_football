# E7 — aproximação antes de finalizar

Protocolo de 30/10/2026, registrado antes da produção. D5 encontrou 46/54
contatos candidatos do E6-credit no próprio campo e nenhum na região avançada
central. Hipótese: exercícios com início progressivamente mais distante podem
ensinar condução/aproximação, preservando a finalização. Não é uma garantia.

## Comparação e orçamento

Ambos os braços copiam ator, crítico e estado Adam do checkpoint final
`runs/e6_credit_seed1/credit/checkpoint_gs262279.pt`, SHA256
`3b93eb7092c445c850c842a9ebd21bbbc51373441ebbd1ef8c7ccdf4e3525457`.
Novos contadores e RNG seed 73; modelo e otimizador não são reiniciados.
LR volta a 0,00025 nos dois braços e decai linearmente ao longo do novo orçamento.
Demais parâmetros PPO, MLP 2×256 Tanh, enhanced139, 19 ações, um jogador,
gamma 0,99, GAE 0,95, quatro épocas/quatro minibatches permanecem os do E6.

| Braço | Distribuição de episódios |
|---|---|
| control | Um dos três exercícios antigos, com probabilidade uniforme |
| curriculum | 25% exercícios antigos; 75% exercício de aproximação da fase |

Os antigos são `academy_empty_goal_close`, `d4_pass_empty` e
`academy_pass_and_shoot_with_keeper`. A escolha é reproduzível pela seed do
episódio. Percentuais são probabilidades por episódio, não por passo; registrar
os totais reais por cenário. Não há replay de episódios de políticas anteriores.

Meta **393.216 interações reais adicionais por braço**, 786.432 no total.
Fases do currículo determinadas pelo orçamento, sem seleção adaptativa:

| Intervalo de passos no começo do lote | Cenário | x inicial do atacante |
|---|---|---|
| 0–131.071 | e7_near | 0,72 ± 0,04 |
| 131.072–262.143 | e7_mid | 0,40 ± 0,04 |
| 262.144 em diante | e7_far | 0,02 ± 0,04 |

Em todos: y uniforme entre -0,25 e +0,25, bola 0,02 à frente, goleiro adversário
ativo no gol, nenhum defensor de linha. Duração máxima 400 passos; terminar em
gol, bola fora ou mudança de posse. Coordenadas normalizadas. O goleiro impede
que o exercício dependa apenas de chutar de qualquer distância em um gol vazio.
A regra de geração usa a seed do motor, não o contador de resets do worker.

Coleta de episódios completos, quatro workers, pelo menos 256 passos por worker,
política congelada durante cada lote, GAE por episódio. Limiares de fase e meta
final podem ultrapassar o alvo em até 2.628 interações por limite de lote.
Não confundir esse orçamento com o total acumulado desde o E6.

Este piloto altera o conjunto/distribuição de cenários como um todo. Não permite
atribuir um eventual ganho isoladamente à distância, à variação lateral ou ao
goleiro. Defesa de linha e treino específico de passe ficam para outra ablação.

## Recompensa e atribuição

Ambos usam scoring e o mesmo crédito limitado: +0,2 para chute associado ao gol,
+0,2 para assistência direta, divididos pelo grupo de pedidos; máximo +0,4 por gol.
Não há bônus por condução, proximidade, chute sem gol ou passe sem gol.
Métricas de avanço são somente diagnósticas.

Detector V1 permanece intacto para reproduzir E6/D4/D5. V2 inclui pedidos
imediatamente anteriores do mesmo jogador/ação, dentro da janela de 12 passos,
quando o detector já identificou um contato. Não aumenta a distância de contato
nem cria contatos novos por pedidos remotos. Se a sequência continua antes da
janela, marca o contato como ambíguo e não atribui crédito por ele.

A extensão corrige a exclusão do pedido 127 no caso D5. Validação inicial em 38
intervenções sustentou 37; o caso restante mostrou uma sequência truncada pela
janela. Após a regra conservadora, os mesmos 38 casos foram preservados: 37
elegíveis/sustentados, um ambíguo/sem efeito. Essa segunda análise já é adaptação
ao conjunto de validação, não teste independente. Novas seeds 2026111303/4,
ambos os braços/lados, são coletadas em `results/e7_preflight/holdout/`, com o
primeiro candidato elegível por partida selecionado antes de testar a intervenção.
Os testes não demonstram precisão/recall global nem o instante exato da ação.

## Viabilidade dos exercícios

Probe programado, 10 seeds distintas por cenário (701–710), não desempenho do
agente: chutar sempre versus aproximar-se de x>0,8 e |y|<0,12 antes de chutar.

| Cenário | Gol com chute imediato | Gol com aproximação programada |
|---|---:|---:|
| near | 3/10 | 1/10 |
| mid | 0/10 | 3/10 |
| far | 0/10 | 2/10 |

Os cenários médio/distante oferecem um caminho para marcar, mas continuam
difíceis. Não assumir que aproximar sempre é melhor: no cenário próximo, essa
heurística simples teve resultado inferior. O piloto deve registrar falhas e
eventual ausência de aprendizado, sem alterar o currículo silenciosamente.

## Avaliação e critérios

Antes do treino: E6 congelado nos seis exercícios (três antigos + três novos).
Depois: checkpoints finais dos dois braços na mesma grade, argmax e amostragem,
20 seeds 900000–900019 por cenário/modo: **720 episódios no total** incluindo E6.
Seeds de treino começam em 700073 e avançam pelo ID do episódio. Salvar gols,
avanço máximo com posse, deslocamento positivo com posse, recuperação adversária,
contatos e posição dos contatos. Deslocamento acumulado pode incluir movimentos
repetidos e não é recompensa nem prova isolada de bom ataque.

Arena: 280 partidas completas, 20 seeds 902000–902019, ambos os lados, random,
builtin, E6 congelado e confronto direto. Exportar ambos e executar arena.check.
Diagnóstico adicional: 12 partidas 5v5 contra builtin, seeds 901000–901002,
ambos os braços/lados, observações brutas e detector V2 para medir aproximação,
recuperação da posse e localização dos contatos em partidas completas.

Critério principal: melhorar gols nos cenários médio/distante frente ao controle
e ao E6 inicial, acompanhado de avanço com posse, sem perder o exercício próximo.
Transferência para 5v5 é exploratória. Mais deslocamento/bônus/comandos, sem gols
ou melhores resultados, não sustenta seleção do agente final. Uma seed de treino;
replicar antes de recomendar a mudança. Nenhum checkpoint é escolhido pelo
melhor resultado no painel: usar o final do orçamento.

## Operação

`python scripts/run_approach_experiment.py --root runs/experiments/e7_approach_seed73`.
Teste curto usa raiz própria `e7_approach_smoke` e `--smoke` (8.192 passos por
braço, 36 episódios de exercícios e verificadores, sem arena completa).
Checkpoints no início, a cada aproximadamente 16.384 passos ou cinco minutos,
ao pausar e ao concluir; cinco recentes. Contêm modelo, Adam, RNG, próximos IDs,
contadores e diagnósticos. A fase é derivada do contador restaurado.

Criar `STOP` na raiz do experimento pausa após o lote atual; o runner remove o
pedido quando a pausa é confirmada. Retomar com o mesmo comando/container.
Interrupção abrupta perde apenas trabalho após o checkpoint. Hashes do código,
configuração e fonte impedem retomada incompatível. Usar o runner E7, não train.py.
Painel previsto: http://127.0.0.1:8771/.

## Verificações concluídas antes da produção

Os 19 testes de eventos/crédito passaram. As oito intervenções selecionadas
nas novas partidas de seeds 2026111303/4 tiveram efeito; esse conjunto foi
coletado após congelar a regra conservadora V2. O runner exige esse resultado e
o hash do detector correspondente antes de iniciar.

Teste integrado concluído: 36 episódios de avaliação, exportação e arena.check
PASS nos dois braços. A pausa ocorreu em 1.755 passos, com retomada do mesmo
run. Verificação por tensores confirmou que pesos e estado Adam iniciais de ambos
os braços são exatamente os do E6. Os dados por episódio confirmam execução dos
três exercícios nas respectivas fases. Evidências em
`results/e7_preflight/resume_smoke.json` e `results/e7_approach_smoke/`.
Após o smoke, apenas o runner recebeu exigência explícita do teste independente
e ajuste do contador exibido durante exportação; coletor, treino e detector
continuam os mesmos testados. Fonte do smoke em
`logs/source-e7-smoke-20261030.zip`.
