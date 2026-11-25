# Treino integrado de futebol 5×5

O piloto comparou o efeito de um crítico centralizado sobre uma política que já aprendeu a chutar, com quatro jogadores controlados e adversários fixos. O commit `e60f0d2` reúne A (`281b916`), B (`1303a82`), C (`095fbb1`) e monitoramento estatístico (`285637c`). Os dois braços concluíram 393.216 transições. O MAPPO do passo 131.072 foi publicado como **E11**, o agente final. [Resultados do piloto e das continuações](integracao-e-resultados-finais.md)

| Origem | Evidência disponível | Como entra no piloto |
|---|---|---|
| A | No E10, BC obteve 4,5 contatos de chute por partida contra builtin e o E8 obteve zero. O currículo com PPO teve diferença média de −0,005 em score argmax. A equipe registrou zero passes completos dos agentes imitados. | Gerar o ator por clonagem de comportamento (BC) do professor v1. Usar os exercícios na coleta das demonstrações. Fazer o ajuste por reforço no jogo completo. [Experimento E10](experimento-e10.md) |
| B | O treino curto validou retomada e exportação com crítico centralizado. A branch trouxe a implementação e os testes. O efeito do crítico no desempenho continua em aberto. | Comparar IPPO com MAPPO. O MAPPO observa as quatro linhas dos jogadores e o goleiro no crítico. Ambos começam com o mesmo ator, críticos novos e Adam novo. [Desenho do MAPPO](frente-b-mappo-design.md) |
| C | A amostragem adaptativa ganhou 0,002 sobre a fixa e adicionar adversários próprios ganhou 0,025 sobre a adaptativa, abaixo da margem de 0,05 nas três seeds. | Sortear por episódio 50% builtin, 25% B0 intermediário e 25% B0 final, usando os pesos congelados incluídos no clone. [Estudo da liga](../reports/frente-c-20261110/README.md) |

## Protocolo

Para o experimento posterior ao piloto, veja o [protocolo das continuações do MAPPO](continuacao-mappo-adversarios.md).

1. Gerar um único BC com seed 97, 200 episódios por exercício, 16 jogos completos e 30 épocas. A coleta e o ajuste supervisionado usam CPU. Exportar e verificar esse agente, que também serve de referência sem ajuste por reforço.
2. Rodar IPPO e MAPPO sequencialmente com a mesma seed de treino (113 por padrão), orçamento de 393.216 transições por braço, quatro ambientes e recompensa compartilhada `5 × saldo`. Nas primeiras 40 atualizações só o crítico aprende. Depois, a taxa do ator é 0,00005, a do crítico é 0,0005 e o coeficiente de entropia é 0,001. Esses valores retomam o piloto conservador de A. O orçamento é uma escolha para o primeiro comparativo integrado.
3. Avaliar no passo zero e a cada 131.072 passos contra os três adversários de treino. Cada adversário recebe quatro seeds de validação em ida e volta. Selecionar por média de score, depois saldo, preservando o marco mais cedo em empate. O passo zero permite que a política inicial seja selecionada se o PPO piorar.
4. Testar BC e os candidatos selecionados dos dois braços nas mesmas 12 seeds inéditas, dos dois lados, contra os três adversários, random, o agente de regras da arena e o agente selecionado de C. São 144 partidas por candidato. Os dois últimos adversários ficam fora da seleção deste piloto. Ambos já foram conhecidos em estudos anteriores. Confirmar cada exportação selecionada com o verificador oficial.

## Reprodução do piloto em Linux

Para reproduzir o código do piloto original, use o commit abaixo com Docker Compose e uma GPU NVIDIA exposta ao Docker. A construção baixa as dependências públicas. As políticas do B0 vêm do clone. O pré-treino BC gera o checkpoint de A na própria máquina.

```bash
git clone https://github.com/LeonardoLimaz/RL_football.git
cd RL_football
git switch --detach e60f0d2
docker compose -f compose.frente-c.yml build gpu
docker compose -f compose.frente-c.yml run --rm gpu python -m scripts.run_abc
```

O último comando confere os hashes dos adversários e mostra a GPU visível. Para repetir o treino, execute na raiz do mesmo clone:

```bash
docker compose -f compose.frente-c.yml run --rm gpu python -u -m scripts.run_abc --train
```

O diretório `runs/abc` persiste no host. O treino supervisionado concluído é reutilizado. Uma interrupção antes de concluir o BC exige repetir essa fase. O treino por reforço salva a cada 8.192 transições e em cada marco de avaliação. O monitor aceita a pasta do braço ativo, por exemplo `python scripts/monitor_training.py runs/abc/seed113/mappo --port 8774`. Para ver o painel pelo SSH, encaminhe a porta 8774 do servidor para sua máquina.

Para pausar o braço ativo, crie `runs/abc/seed113/ippo/STOP` ou `runs/abc/seed113/mappo/STOP` com `touch`. Aguarde `paused` em `status.json`, remova o marcador e repita o comando de treino. A retomada restaura o checkpoint e reinicia partidas parciais. Jogos de avaliação já gravados são reutilizados. Mantenha o mesmo commit durante o run.

## Leitura dos resultados

`runs/abc/seed113/comparison.json` aponta para as três submissões e seus resultados. Cada braço guarda `metrics.jsonl`, `episodes.jsonl`, os checkpoints em `milestones/`, o candidato em `best.json`, os placares e contadores por partida em `evaluations/` e o parecer da arena em `final_check.json`. O score conta vitória como 1 e empate como 0,5. Os contadores do avaliador registram **comandos** de passe ou chute com posse. Para medir passes completos e contatos de chute, usar o detector de eventos do E10.

O teste do painel da liga deu 85,42% de score ao MAPPO e 84,72% ao BC e ao IPPO selecionado. A integração usou uma seed de treino e a opção `--seed` permite replicar o ajuste por reforço mantendo o BC fixo. Os [dados do E11](../reports/e11-final/) contêm os jogos individuais e o checkpoint selecionado.
