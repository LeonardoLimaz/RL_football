# E6 — crédito por participação em gols, piloto pareado

Protocolo de 29/10/2026, registrado antes da produção. Motivação: D4 identificou
passes/chutes com atraso e primeiro toque, e o teste programado fez 833 passes
completos sem gol. Assim, evitar bônus por todo passe. Os jogos do E4 coletados
não tiveram contribuição controlada rastreável até o gol; testar primeiro em
exercícios onde o evento pode aparecer, antes de outro treino longo 5v5.

## Hipótese e braços

Comparar `control` (somente scoring) com `credit` (mesmo scoring mais crédito).
Em ambos: PPO, MLP ator/crítico 2×256 Tanh, enhanced139, 19 ações, sem máscara,
um jogador controlado, início do zero seed 1. Sem transferir E4/E5. Mesmos
hiperparâmetros: gamma 0,99, GAE 0,95, lr 0,00025 com decaimento linear, quatro
épocas, quatro minibatches, clip 0,2, entropia 0,01, vf 0,5, grad 0,5, KL 0,03.

Currículo misto fixo por episódio: gol vazio próximo; dois atacantes e gol vazio
(`d4_pass_empty`); passe e chute com goleiro. Cada fluxo de episódios percorre os
três cenários em ciclo. Os cenários de comprimentos diferentes não recebem a
mesma proporção de interações: registrar contagem por cenário. O cenário artificial
do D4 passa a ser usado explicitamente para treino neste piloto; seus resultados
anteriores não são evidência de generalização. Avaliação usa novas seeds, com o
5v5 como teste exploratório de transferência, e não como fase de treino.

Meta de 262.144 interações reais por braço (524.288 no total), sem passos fictícios
de autoreset. Uma única seed é um piloto. Terminar episódios e o lote final pode
ultrapassar a meta em até 4×(256+401)=2.628 interações; relatar os totais reais.
Não comparar causalmente E6 com E4: mudam currículo/coleta/recompensa base. A
comparação causal pretendida é `credit` versus `control` dentro deste protocolo.

## Crédito

Quando o detector associa o gol a um chute controlado sem ambiguidade: +0,2,
distribuído igualmente entre os pedidos daquele grupo. Se também identifica um
passe direto para o finalizador, sem interrupção da cadeia: +0,2 ao grupo do
passador. Máximo +0,4 por gol; repetir comandos não multiplica o valor.
Nenhum bônus por passes sem gol, chutes sem gol ou gols sem atribuição confiável.
Casos sem confiança ficam sem bônus; a validação D4 não cobre todo contato real.

`core/football_credit.py` exige que índice, jogador e comando coincidam com os
registros do episódio. Rejeita créditos duplicados e referências a outro episódio.
Os grupos podem conter vários pedidos: a intervenção D4 confirmou a influência
do grupo, não o instante exato do comando que iniciou a animação.

## Coleta e atualização

`scripts/train_episode_credit.py`: quatro processos coletam episódios completos
com a mesma política congelada. Cada processo coleta ao menos 256 interações e
termina o último episódio antes de devolver o lote. Portanto, tamanho de lote é
variável; essa adaptação é idêntica nos dois braços. Não se reutilizam episódios
coletados por versões anteriores da política.

Aplicar crédito retrospectivo antes de calcular GAE, separadamente por episódio.
Somente limites de tempo recebem bootstrap; terminações reais não. Concatenar
episódios apenas após calcular vantagens/retornos, evitando propagação entre
partidas. Isso elimina a perda de crédito em fronteiras artificiais de rollout
sem manter transições antigas depois de uma atualização da política.

Workers usam seeds derivadas do ID do episódio. Checkpoints são feitos apenas
após atualizações completas e contêm modelo, Adam, RNGs do processo principal,
próximos IDs de episódio de cada fluxo, contadores, histórico e estatísticas por
cenário. Ao retomar, não há episódio parcialmente coletado a restaurar no
checkpoint; uma interrupção abrupta perde apenas trabalho posterior ao último.
Não usar `train.py --resume` nestes checkpoints: usar o runner E6.

Os arquivos `config.yml` descrevem modelo/PPO e o primeiro cenário; a mistura e
semântica de coleta estão em `collector.json` e neste protocolo. A exportação
continua usando a mesma interface oficial de observação e ação.

## Dados e avaliação

Registrar separadamente gols, bônus pago e eventos elegíveis. O controle calcula
o bônus potencial para diagnóstico, mas não o aplica. Guardar alocações por
episódio em `batches/`, médias/curvas em `metrics.jsonl` e distribuição por cenário
em `scenario_totals.json`. Mais bônus não constitui evidência de melhor futebol.

Após os treinos: exportação e `arena.check` dos dois braços; 240 episódios de
exercícios (20 seeds × 3 cenários × argmax/amostragem × 2 braços); 280 jogos de
arena (20 seeds, dois lados, random/builtin/E4 e confronto direto). Seleção fixa
do checkpoint final, sem escolher o melhor no próprio painel. Seeds de exercícios
2026111200–2026111219; arena 2026111300–2026111319.

Critério primário do piloto: sinal de crédito ativo, gols e preservação de chutes/
assistências nos exercícios. Saldo/vitórias 5v5 medem transferência exploratória.
Se o sinal não ativar, registrar resultado nulo e investigar exploração/detecção;
não interpretar igualdade dos braços como prova de inutilidade do crédito.
Replicar seeds antes de recomendar a mudança para o agente final.

## Execução, checkpoints e retomada

Runner: `python scripts/run_credit_experiment.py --root runs/experiments/e6_credit_seed1`.
Smoke usa outra raiz e `--smoke` (4.096 interações por braço, mínimo 32 por worker,
sem painel completo de arena; verifica exportação e avaliação curta dos cenários).

Checkpoints iniciais, a cada aproximadamente 16.384 interações ou cinco minutos,
ao terminar/pausar; mantém cinco recentes. Arquivo `STOP` na raiz solicita pausa
após o lote/atualização em andamento ou episódios de avaliação em andamento.
Retomar repetindo o mesmo comando ou iniciando novamente o container. Hashes do
plano impedem retomar com fonte/configuração alterada.

Nenhuma migração para cuju, máscara, self-play ou treino multiagente faz parte
deste piloto. O treino termina automaticamente, seguido das avaliações.

## Validação antes da produção

Smoke concluído em 29/10 e conferido em 30/10/2026. Os 13 testes de eventos,
crédito e GAE passaram. Pesos iniciais dos dois braços são idênticos. Controle
pausou em 1.662 passos (Adam: 32 atualizações) e retomou até 4.425 (Adam: 96),
com progressão dos IDs de episódios; crédito terminou em 4.399 passos.
Isso valida a retomada operacional, sem demonstrar equivalência bit a bit com
uma execução ininterrupta. Ambos passaram no arena.check, reproduzindo 600/600
ações, e concluíram os 12 episódios de avaliação curta.

O controle identificou um gol elegível, mas pagou zero bônus; o tratamento
identificou um e pagou +0,2. Não houve assistência elegível nesses treinos curtos;
o caminho de assistência foi coberto pelo teste da trajetória artificial D4.
O verificador apontou ação constante no controle: aprovação de interface não
significa bom desempenho. Esses números são validação técnica, não comparação
de qualidade. Dados em `runs/e6_credit_smoke/` e `results/e6_credit_smoke/`.

Produção: `e6_credit_seed1`, monitor previsto em http://127.0.0.1:8770/.
