# MAPPO com orientação de pressão e cobertura

O [diagnóstico anterior](diagnostico-cobertura-template.md) identificou repetidas entradas do adversário com os quatro jogadores de linha atrás da jogada. Este experimento testa se é possível ensinar dois papéis defensivos durante o treino e preservar os gols marcados.

## Comparação

O controle é a continuação já concluída em `runs/opponent-study/seed167/mixed`. O tratamento usa o mesmo checkpoint MAPPO do passo 131.072, estado de Adam, semente 167, adversários (50% builtin, 25% template, 25% BC), 393.216 transições e calendário de validação. O executável compara os parâmetros, pesos de origem e adversários do controle antes de começar. O orçamento e os resultados de um controle reaproveitado contam uma única vez.

Durante uma posse adversária em jogo aberto que se segue a uma posse própria, o jogador de linha mais próximo recebe como alvo uma direção de pressão até a bola. Outro jogador, escolhido por proximidade ao ponto entre a bola e o próprio gol, deve cobrir esse ponto. A distância até esse ponto é o menor valor entre 0,25 e 65% da distância da bola ao gol, nas coordenadas do jogo. Quando já está a 0,035 do ponto, o jogador de cobertura pode soltar a direção ou permanecer parado. Perto da bola (até 0,015), o pressionador deixa de receber orientação. Os papéis são recalculados a cada passo. A bola solta suspende a orientação, a recuperação da posse ou uma bola parada encerra a sequência.

Na atualização do ator, a perda do MAPPO recebe um termo de entropia cruzada com peso 0,05, calculado somente nos jogadores com alvo disponível. Esse peso e as distâncias são escolhas do piloto. A política continua a sortear as próprias ações no treino. O crítico, a recompensa por saldo e o agente exportado usam as mesmas regras do controle. A orientação só existe no treino.

## Medição

O treinador registra quantas decisões receberam um alvo válido em `metrics.jsonl`, campo `defense/labeled_player_steps`. A seleção continua usando o painel de validação original e o passo zero é elegível. O candidato escolhido passa pelo verificador da arena e pela avaliação com os sete adversários do controle.

Uma bateria adicional enfrenta o template em 12 sementes inéditas (16.200.000 a 16.200.011), em ida e volta. Ela compara o MAPPO original, o último checkpoint de cada continuação e os selecionados. Um candidato que representa o mesmo caminho é avaliado uma única vez. O avaliador registra todas as entradas adversárias com posse em x ≤ −0,50 e quantas ocorreram sem nenhum jogador de linha do MAPPO entre a bola e seu gol no eixo longitudinal. Usa as mesmas definições do diagnóstico anterior.

Em 24 partidas idênticas por candidato, o critério pré-definido para ganho é reduzir o número de entradas sem cobertura e os gols sofridos, mantendo ou aumentando o número de gols marcados. A comparação de último contra último mede a intervenção. A comparação do candidato selecionado contra o original informa a escolha da submissão. Resultados com uma semente de treino são exploratórios.

## Execução

Partindo do [piloto ABC](integracao-frentes.md) e do [controle da semente 167](continuacao-mappo-adversarios.md) concluídos, execute na raiz do clone em um ambiente Linux com CUDA:

```bash
python -u -m scripts.run_cover_study
```

O diretório é `runs/cover-study/seed167`. A pasta `guided` contém status, métricas, checkpoints a cada 8.192 passos e a submissão selecionada. Para pausar durante o treino ou sua avaliação interna, crie `guided/STOP`, aguarde `paused` e remova o marcador antes de reiniciar. A bateria adicional guarda partidas individuais em `fresh-test` para retomada. Ao encerrar, `comparison.json` reúne placares, entradas, gols e o resultado dos critérios. No PC local, é possível acompanhar em Docker Desktop → Containers → `futebol-mappo-cobertura-167` → Logs.
