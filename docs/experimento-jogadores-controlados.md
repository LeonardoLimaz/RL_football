# Quantos jogadores a política de ataque deve controlar?

No [estudo de seleção por posse](experimento-hibrido-posse.md), a política de ataque isolada obteve o melhor score médio (42,4%). Ela havia sido treinada com quatro jogadores de linha. Este teste mantém os pesos, a máscara de ações, o codificador e a escolha da ação mais provável. A única alteração entre as três exportações é quantos jogadores recebem comandos do agente. O motor controla os demais, inclusive os goleiros. O MAPPO do passo 131.072 joga a mesma bateria como referência adicional.

## Protocolo

Cada agente disputa 72 partidas completas em 5×5. São 12 sementes novas de jogo (17.400.000 a 17.400.011), em ambos os lados, contra a IA do jogo, o template da arena e o agente de regras v2. O score dá um ponto por vitória e meio por empate. A média dá o mesmo peso aos três adversários. Os intervalos de 95% das diferenças usam 20.000 reamostragens das 12 sementes, preservando juntos os lados, os adversários e os agentes.

Para avançar ao treino, uma versão de um ou dois jogadores deve superar a de quatro na média e em pelo menos dois dos três estilos. Se ambas passarem, segue a de maior média, com preferência por um jogador em caso de empate. É uma triagem exploratória. Uma única rede congelada não permite concluir como cada configuração se sairia se fosse treinada para ela. A eventual continuação deve parear as sementes de treino, o orçamento de passos do simulador e os adversários, e usar novas sementes de avaliação.

## Reprodução e retomada

Após reproduzir o [estudo de troca defensiva](experimento-troca-defensiva.md), execute o comando a partir da raiz, no ambiente do Google Research Football.

```bash
python -m scripts.study_player_count --workers 9
```

As três pastas de agente em `runs/player-count` usam o mesmo arquivo de pesos. Cada exportação passa pelo verificador oficial, incluindo partidas contra random e builtin e a reprodução das ações de uma referência que processa um jogador por vez. Essas partidas de verificação ficam fora do painel. Cada partida experimental concluída é salva em `runs/player-count/matches`. Repetir o comando recupera as partidas já salvas após validar a agenda e os arquivos dos agentes. Os resultados, as agendas e os comprovantes do verificador ficam em `reports/jogadores-controlados`.

## Resultados

As 288 partidas terminaram sem desistência. A política de ataque veio do checkpoint da época 16 do ajuste com a regra anterior (semente de treino 167). As três cópias do ator têm SHA-256 `f67d2ec30bfc5a8f116174df818974bec5a8a2f1e52da8b8defc2bf317496afb`. O MAPPO veio da semente 113 do piloto ABC. O verificador oficial aprovou as três exportações e reproduziu 100% das ações nas sondas.

| Agente | Builtin | Template | Regras v2 | Média | Vitórias–empates–derrotas | Gols pró–contra |
|---|---:|---:|---:|---:|---:|---:|
| Ataque, 1 jogador | 72,9% | 10,4% | 14,6% | 32,6% | 17–13–42 | 129–217 |
| Ataque, 2 jogadores | 70,8% | 12,5% | 18,8% | 34,0% | 19–11–42 | 155–225 |
| Ataque, 4 jogadores | 54,2% | 29,2% | 33,3% | 38,9% | 18–20–34 | 110–166 |
| MAPPO de referência, 4 jogadores | 72,9% | 14,6% | 41,7% | 43,1% | 25–12–35 | 173–225 |

Passar de quatro para um jogador alterou o score médio em −6,25 pontos percentuais (IC pareado de 95% de −17,36 a +4,17). Passar de quatro para dois alterou o score em −4,86 pontos (IC de −18,06 a +9,72). As duas configurações menores marcaram mais gols, mas também sofreram mais e só superaram a configuração de quatro contra o builtin. Nenhuma atingiu o critério para iniciar a continuação. Os dados favorecem manter quatro jogadores para esta política. A comparação não avalia políticas treinadas desde o início com um ou dois jogadores.

O MAPPO ficou 4,17 pontos acima da política de ataque com quatro jogadores neste painel (IC de −3,47 a +11,81). A ordem desses dois agentes se inverteu em relação ao teste anterior. O MAPPO continua como referência do torneio.

Nas 72 partidas com quatro jogadores, houve 77.501 decisões em que o jogador controlado estava com a bola e a máscara permitia pelo menos um tipo de passe. A política de ataque escolheu um passe zero vezes nessas decisões. O contador mede decisões sucessivas do portador, e a disponibilidade do comando não garante que havia um companheiro livre. Isso motiva verificar as decisões sob pressão, identificando linhas de passe aproveitáveis e medindo retenção da posse e progressão nas próximas jogadas.

[Placares das 288 partidas](../reports/jogadores-controlados/games.csv) · [Resultados e intervalos pareados](../reports/jogadores-controlados/comparison.json) · [Gráfico de desempenho](../reports/jogadores-controlados/score.png)
