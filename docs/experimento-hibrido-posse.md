# Duas políticas congeladas com seleção por posse

No [ajuste de preservação das decisões com posse](experimento-preservacao-posse.md), o agente recuperou parte do ataque e voltou a sofrer mais gols. Este experimento combina duas políticas exportadas sem alterar seus pesos. O agente da regra antiga assume quando o time controla a bola. O agente que aprendeu a troca defensiva assume quando o adversário controla a bola. A decisão é compartilhada pelos quatro jogadores de linha.

Durante bola solta vale a última posse confirmada. Antes da primeira posse da partida o padrão é defesa. O híbrido usa o indicador de posse da observação do próprio time, inclusive quando joga à direita. A memória é reiniciada a cada partida. Os goleiros continuam sob controle do motor.

## Avaliação

O híbrido e as duas políticas isoladas são comparados com o MAPPO do passo 131.072 do piloto ABC, candidato vigente. Os três estilos são a IA do jogo (builtin), o template da arena e o agente de regras v2, que passa sob pressão. Para cada combinação foram reservadas 12 sementes novas (17.300.000 a 17.300.011) com ida e volta em 5×5, 24 partidas por estilo e 72 por agente. A métrica principal é o score, calculado como (vitórias + 0,5 × empates) / jogos. A média do painel dá o mesmo peso a cada adversário. Um ganho médio sobre o MAPPO que também apareça contra pelo menos dois estilos justifica testar a candidatura em um painel maior. O diagnóstico secundário considera gols e entradas no setor defensivo seguidas de chute.

O teste registra ainda as perdas confirmadas de posse e os gols sofridos até 50 passos depois, na mesma posse adversária. Bola solta preserva a sequência. Uma recuperação, um gol ou um novo lance de bola parada encerra a contagem. As finalizações são contatos prováveis detectados pelo rastreador do projeto. A IA builtin não expõe comandos de chute do seu time; as contagens que exigem esses comandos ficam ausentes. Os gols vêm do placar do motor.

O verificador oficial reproduziu as ações individuais de uma sonda de 600 quadros, com cobertura de bola solta após posse de ambos os times. A pasta exportada é independente do restante do projeto e contém as duas redes e o codificador. O manifesto ainda é experimental e tem a lista de integrantes vazia.

## Reprodução

Use a pasta do projeto após gerar o piloto ABC, o professor v2 e os dois agentes do [estudo de troca defensiva](experimento-troca-defensiva.md). Todos os passos da avaliação funcionam em CPU.

```bash
python -m scripts.build_possession_hybrid
python -m scripts.evaluate_possession_hybrid --workers 9
python -m scripts.analyze_possession_hybrid
```

A submissão está em `runs/possession-hybrid/submission`. O avaliador guarda a agenda com os hashes em `runs/possession-hybrid/matches/schedule.json` e grava cada jogo assim que ele termina. Para retomar uma avaliação interrompida, repita o comando do avaliador no mesmo diretório. O resumo e os dados tabulares do estudo ficam em `reports/hibrido-posse`.

## Resultados

| Agente | Builtin | Template | Regras v2 | Média |
|---|---:|---:|---:|---:|
| Híbrido | 56,3% | 16,7% | 29,2% | 34,0% |
| Ataque isolado | 56,3% | 27,1% | 43,8% | 42,4% |
| Defesa isolada | 64,6% | 8,3% | 50,0% | 41,0% |
| MAPPO do passo 131.072 | 47,9% | 12,5% | 39,6% | 33,3% |

Foram 288 partidas. O híbrido terminou com 16 vitórias, 17 empates e 39 derrotas, frente a 18 vitórias, 12 empates e 42 derrotas do MAPPO. A diferença de score foi de +0,69 ponto percentual na média dos três estilos (intervalo bootstrap pareado de 95%: −13,89 a +13,19 pontos percentuais). O híbrido passou à frente do MAPPO em dois estilos e ficou abaixo das duas redes isoladas na média. A política de ataque isolada teve o maior score médio nesta bateria. As 12 sementes variam apenas os jogos, não os pesos treinados.

Contra o template, o híbrido sofreu 87 gols, frente a 115 da política de ataque, mas também marcou 31, frente a 72. Os chutes próprios detectados caíram de 142 para 96. O híbrido sofreu 17 gols até 50 passos após 555 perdas de posse, frente a 5 após 439 perdas da política de ataque. Contra o v2, o híbrido marcou 20 gols e sofreu 44. Esses resultados são compatíveis com uma mudança nas situações que cada rede recebe. Eles não identificam causalmente quais posições ou trocas explicam o custo ofensivo.

O híbrido fica como variante experimental. Uma avaliação maior para escolher a submissão deve incluir também as duas redes isoladas. [Partidas](../reports/hibrido-posse/games.csv) · [Diferenças pareadas](../reports/hibrido-posse/paired.csv) · [Gráfico](../reports/hibrido-posse/score.png) · [Verificador oficial](../reports/hibrido-posse/check_full.json)
