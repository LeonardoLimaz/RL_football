# D7: verificação curta do E8 e decisão para o E9

Data: 31/10/2026. Fonte congelada: E8 seed83, marco 5.242.880.
Dados: `results/d7_db5_attack/`; plano e hash em `plan.json`.
Dois seeds novos (3198300/3198301), ambos os lados, builtin, 3001 passos.
São 4 jogos por modo; o tamanho serve a diagnóstico, não a uma conclusão
estatística de qual modo é superior. Ações e estados com posse foram gravados.

| Medida | Argmax | Amostragem |
|---|---:|---:|
| Gols a favor / contra | 3 / 4 | 0 / 1 |
| Decisões com posse individual controlada | 2241 | 1760 |
| Passe disponível nessas decisões | 2241 | 1760 |
| Chute disponível nessas decisões | 421 | 0 |
| Comandos de passe com posse | 0 | 60 |
| Comandos de chute com posse | 0 | 0 |
| RIGHT com posse | 2241 (100%) | 212 (12,0%) |
| Posse em x≥0,64 e abs(y)≤0,27 | 421 | 0 |

Nas 421 oportunidades de chute do argmax, a probabilidade média de chute
mascarada foi 8,20%; ele escolheu RIGHT em todas. A probabilidade conjunta
de passe nas decisões com posse foi 3,09% (argmax) e 3,44% (amostragem).
Essas médias são calculadas sobre trajetórias diferentes; não estimam o
efeito de escolher outro modo no mesmo estado. Em cada estado registrado
há as probabilidades completas, antes e depois da máscara.

O E8 não está simplesmente impedido de chutar pela máscara. Também não basta
amostrar: isso produz diversidade, mas os quatro jogos amostrados não levaram
a posse à região de finalização. Os três gols do argmax ocorreram sem emitir
comando de chute; o placar sozinho não identifica como foram marcados.

## Checagem causal limitada dos passes

Selecionado o primeiro comando de passe com posse depois do passo 100 e
distância bola-jogador ≤0,03 em cada jogo amostrado. Repetimos as ações do
jogo e removemos o grupo contíguo daquele comando para aquele jogador.

- 4/4 grupos produziram diferença na trajetória da bola em até 12 passos.
- Replays de referência reproduziram exatamente as posições da bola e a
  posse nos estados com posse registrados (erro máximo 0).
- Em duas jogadas houve recepção por outro jogador do time dentro dos 25
  estados pós-comando observados; ambas para trás (x 0,091→−0,026 e
  −0,368→−0,434). Nas outras duas não houve outro dono nessa janela.
- Isso apoia influência causal local dos quatro comandos. Não certifica
  um detector geral de passes úteis nem o destino eventual dos dois passes
  ainda sem recepção. Não transformar contagem de comandos em recompensa.

Dados completos: `pass_interventions.json`, arquivos `*_owned.jsonl`,
`*_actions.npy` e metadados de cada jogo. Nenhum peso foi alterado em D7.

## Decisão E9

Preservar arquitetura, quatro jogadores, máscaras, PopArt, gamma e cenário.
Comparar duas continuações do MESMO checkpoint E8, copiando também Adam e
PopArt, com novos RNGs seed97 iguais entre braços e orçamento de 2.097.152
interações adicionais por braço (8.388.608 decisões de jogador).

| Componente | Controle | Ataque |
|---|---|---|
| Recompensa | 5 × scoring | 5 × scoring + potencial de ataque |
| Coeficiente de entropia | 0,01 constante | 0,01→0,001 na primeira metade; depois 0,001 |
| Máscaras/representação/rede | Mesmas do E8 | Mesmas do E8 |
| Passes/chutes solicitados | Sem bônus | Sem bônus |

O candidato testa um pacote de recompensa + exploração. Uma diferença não
isola o efeito de cada componente. O diagnóstico motivou ambos: progresso
escasso nas trajetórias amostradas e distribuição difusa, apesar de argmax
quase sempre escolher RIGHT. Reduzir a regularização de entropia não garante
menor entropia observada nem força argmax durante o treino; ambos continuam
coletando ações amostradas e são avaliados por argmax.

Potencial Phi: zero se o time não tem posse ou há cobrança. Em jogo normal
com posse, `(0,25 + 0,75 * clip((x+1)/2)) * (0,8 + 0,2 * clip(1-|y|/0,42))`.
Phi fica entre 0 e 1. Bônus por transição: `2 * (0,9995 * Phi_depois - Phi_antes)`;
Phi final = 0 ao terminar a partida. Assim há sinal local de progresso/posse,
mas o retorno descontado do bônus se cancela até o potencial inicial: ir e
voltar, trocar posse repetidamente ou só ficar com a bola no fim não cria
retorno extra. Os testes verificam essa identidade. Gols continuam sendo a
recompensa do objetivo. Não há bônus separado por passe supostamente útil.

Para separar o efeito do pacote de mudanças na população, AMBOS os braços
usam a mesma população congelada: 50% builtin, 25% E6-credit e 25% divididos
entre quatro snapshots E8 (3.670.016; 4.194.304; 4.718.592; 5.242.880).
Essa população é compartilhada entre os braços, mas difere de continuar
atualizando a população dinâmica do E8. Cada partida recebe seu adversário
no reset. O controle tem o mesmo objetivo/rede/otimizador do E8.

## Pipeline e critérios

Run: `runs/experiments/e9_db5_seed97/{control,attack}`. Execução sequencial,
controle seguido de ataque. 4 workers e rollout256; demais hiperparâmetros E8.
Checkpoints atômicos a cada 16.384 passos, 5 recentes, marcos permanentes a
cada 262.144. Retomada preserva pesos, Adam, PopArt, RNGs, orçamento e agenda;
partidas físicas parciais reiniciam, como em E8.

Avaliação inicial e em cada marco: 2 seeds novos, ambos os lados, contra
builtin/random/E8 e melhor anterior quando diferente. Além de placar e
histograma, registra posse avançada, oportunidades e comandos com posse.
Seleção provisória: vitórias contra builtin, depois saldo; apenas quatro jogos
por adversário, portanto não é evidência final. Pausa por duas regressões
graves seguidas conforme o E8; não há promoção automática ao agente oficial.

Ao fim de cada braço: 40 partidas por adversário em seeds independentes
(builtin/random/E8/E2/E6 e último checkpoint se diferente do selecionado),
verificador oficial completo. Depois: 40 jogos diretos ataque vs controle.
Seeds: validação 4983000+, final 5983000+, confronto direto 6983000+.
Analisar vitórias/saldo junto de posse avançada e comportamento; comandos
continuam distintos de passes completados/chutes efetivos. Se houver sinal
de ganho, ampliar seeds de treino e separar os dois componentes em ablações.

## Operação

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml -f docker-compose.e3.yml run -d --name futebol-rl-e9-db5-seed97 -T gfootball python -u -m scripts.run_db5_attack_experiment --root runs/experiments/e9_db5_seed97
```

Monitor: http://127.0.0.1:8773/. Para pausar, criar
`runs/experiments/e9_db5_seed97/STOP`; o orquestrador encaminha a solicitação
ao braço ativo e salva no próximo update. Depois de `paused`, remover esse
STOP e o STOP do braço ativo, e executar `docker start futebol-rl-e9-db5-seed97`.
Não remover STOP de regressão sem revisar a causa. O mesmo comando retoma
e reaproveita avaliações salvas. Os arquivos E8 ficam intactos.

## Validação antes do treino principal

Concluída em 31/10 às 06:11 (Brasília): 9 testes unitários; smoke de 8192
passos por braço, com pausa/retomada do controle em 2048; verificador oficial
PASS nos dois selecionados, 2400/2400 ações reproduzidas por submissão;
confronto direto do smoke executado. O smoke valida a infraestrutura, não
a qualidade: os melhores selecionados nesse orçamento curto foram os iniciais.

Pesos, PopArt e todos os estados Adam iniciais de AMBOS os braços são
exatamente iguais aos do E8; os hashes dos arquivos de treino E8 continuam
iguais aos registrados no run. Evidência em `results/e9_preflight/inheritance.json`.
Uma partida de 3100 transições comparou os dois coletores a um terceiro
ambiente de referência: trajetórias iguais, recompensas corretas, 715
transições com componente potencial não nulo, correção terminal e reset
corretos. Dados em `results/e9_preflight/paired_worker.json`.

## Recuperação operacional em 31/10

Às 06:28 o orquestrador encerrou com FileNotFoundError ao ler o status do
controle no diretório compartilhado Docker/Windows. Último passo registrado:
363.520; checkpoint íntegro: 360.448. Não foi erro numérico do PPO.
A leitura agora tenta novamente e mantém o último registro válido em falhas
transitórias; a escrita de telemetria também não encerra o processo de treino
em caso de OSError. Três testes de regressão passaram: arquivo ausente/bloqueado,
falha persistente e JSON parcial/schema inválido. O monitor avisa após dois
minutos sem atualização de progresso, sem afirmar que o processo está ativo.

Retomada em torno de 07:38, a partir de 360.448, refazendo 3.072 passos não
confirmados em checkpoint e reiniciando partidas parciais. Pesos/Adam/PopArt,
configuração, recompensa e código de aprendizagem foram preservados. O plano
anterior, estados e métricas antes da recuperação foram copiados para
`runs/experiments/e9_db5_seed97/recovery_status_io_20261031/`; `repair.json`
registra hashes antigos/novos do orquestrador e hash do checkpoint. Apenas o
hash operacional do orquestrador no plano principal foi atualizado após
conferir os demais hashes. A fonte original continua no arquivo ZIP inicial.

### Segunda recuperação: publicação da exportação

Às 08:28, o controle salvou o marco 1.572.864 e falhou com PermissionError
ao renomear a pasta `gs1572864.writing` no volume Docker/Windows. Desta vez
não houve perda de updates: o checkpoint corresponde ao último passo.

A exportação E9 agora é preparada no disco temporário Linux e publicada
arquivo a arquivo com substituição e tentativas adicionais. Um marcador final
com hashes indica que a pasta está completa. Publicações interrompidas podem
ser reconstruídas na retomada; exportações completas são verificadas e
reutilizadas. Não há mais renomeação de diretório no volume compartilhado.
O exportador original E8 permanece intacto. Seis testes passaram, cobrindo
bloqueio transitório, interrupção, retomada, integridade, equivalência da rede
exportada e as regressões anteriores de leitura do status.

Em 31/10 às 10:55, a proveniência do controle foi migrada de forma explícita:
somente `algorithm.config.source_sha256` no checkpoint foi atualizado para
registrar o novo caminho de exportação e seu código. Pesos, Adam, PopArt,
RNGs, contadores e todo o restante do checkpoint foram comparados e mantidos
exatamente iguais. O checkpoint original, configuração e plano foram copiados
para `recovery_export_io_20261031/`, com hashes em `repair.json`. O marco
permanente e a pasta `.writing` da tentativa anterior foram preservados.
O plano principal registra o novo hash do arquivo de treino; suas únicas
alterações são importação/chamada do exportador e lista de hashes de fonte.

### Encerramento e seleção

E9 concluiu em 31/10/2026 às 13:32 (Brasília), com 2.097.152 passos por braço,
avaliações finais e arena.check PASS. Os dois braços selecionaram `gs0`, isto é,
o modelo inicial E8; não houve melhora demonstrada pelo critério de seleção.
O confronto dos selecionados teve 3 vitórias por lado, 34 empates e gols 17–17.
Como são cópias iniciais, esse confronto não compara os efeitos dos dois treinos.
Veja [tabelas, fontes e limitações](estado-publicado.md).
