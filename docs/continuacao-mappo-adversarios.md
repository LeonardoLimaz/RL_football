# Continuação do MAPPO com adversários diferentes

O MAPPO escolhido no piloto ABC venceu os dois B0 em 48 de 48 jogos e perdeu 18 de 24 contra o agente de regras da arena. O experimento verifica se uma mudança na distribuição dos adversários melhora o desempenho do mesmo agente em 5×5.

| Continuação | Adversários sorteados a cada episódio |
|---|---|
| Controle | 50% builtin, 25% B0 intermediário, 25% B0 final |
| Mistura nova | 50% builtin, 25% arena/template, 25% BC congelado |

O ponto de partida de ambas é o checkpoint completo do passo 131.072 de `runs/abc/seed113/mappo`. Ambas restauram ator, crítico centralizado, normalização de valor e estado do Adam. As partidas e as sequências aleatórias recomeçam com a mesma semente de continuação (167). O contador local começa em zero. O ator já passou pelo aquecimento no treino original e aprende desde a primeira atualização. Cada continuação recebe 393.216 transições adicionais, com checkpoints a cada 8.192. A recompensa, a rede e as taxas de aprendizado seguem o piloto.

## Seleção e teste

A validação no início e a cada 131.072 passos usa o mesmo painel (builtin, template e BC), quatro sementes a partir de 15.000.000, ida e volta. O critério é a média do score entre adversários (vitória vale 1 e empate vale 0,5), seguida do saldo de gols. O primeiro marco prevalece em empate. A validação pode selecionar o estado inicial.

O teste usa 12 sementes distintas a partir de 15.100.000, dos dois lados. São 168 partidas por candidato contra sete adversários: os três da validação, os dois B0, random e o professor de regras v2 do E10. O v2 é reservado para avaliar transferência neste experimento. A equipe já conhecia seu estilo de estudos anteriores. O processo avalia os selecionados, o MAPPO original e o BC nas mesmas condições. O arquivo `runs/opponent-study/seed167/comparison.json` reúne os placares e os contadores por adversário. Os resultados de uma semente têm caráter exploratório.

## Executar e retomar

A partir da raiz do projeto, use um ambiente de treino com CUDA. Se estiver começando de um clone sem os pesos locais, execute antes o [piloto ABC](integracao-frentes.md) com a semente padrão 113 para gerar o marco do MAPPO e o BC. O protocolo usa sempre o marco 131.072. Para iniciar a série em segundo plano com a imagem GPU do projeto:

```bash
docker compose -f compose.frente-c.yml run -d --name futebol-mappo-adversarios-167 gpu python -u -m scripts.run_opponent_study --seed 167
```

No Docker Desktop, abra o contêiner e selecione **Logs**. O estado do modelo em execução aparece em `runs/opponent-study/seed167/control/status.json` ou `mixed/status.json`, inclusive durante as partidas de validação. Para solicitar pausa ao treinador, crie um arquivo vazio `STOP` na pasta da continuação ativa. Aguarde o estado `paused`, remova o marcador e reinicie o contêiner com `docker start futebol-mappo-adversarios-167`. As partidas parciais de treino recomeçam ao retomar. Os resultados de avaliação já gravados são reutilizados. Conserve o código, as submissões e as pastas de execução para retomar com a mesma configuração.
