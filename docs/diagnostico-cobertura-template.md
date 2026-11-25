# Cobertura defensiva contra o agente de regras da arena

Estudo local da continuação MAPPO, semente de treino 167. O agente de referência é a política do passo 131.072 do piloto ABC, exportada no passo zero da continuação. O segundo agente é o último checkpoint da mistura nova (393.216 passos adicionais). Foram reproduzidas as mesmas quatro sementes de validação (15.000.000 a 15.000.003), em ida e volta, para cada modelo. Nos 16 jogos, os gols por equipe, o número de passos e as contagens de cada ação das duas equipes coincidiram com o registro original.

| Medida contra o template | MAPPO original | Após a nova mistura |
|---|---:|---:|
| Placar agregado em oito jogos (marcados–sofridos) | 19–31 | 18–39 |
| Gols sofridos com entrada adversária identificada no setor defensivo | 28 | 39 |
| Desses, sem jogador de linha entre bola e gol na entrada | 25 | 35 |
| Desses, com dois ou mais jogadores de linha indo para a bola na entrada | 27 | 37 |
| Desses, com dois ou mais indo para a bola e outro atacante livre à frente | 2 | 0 |
| Gols até 50 passos após recuperação adversária no campo do MAPPO, após perda nesse mesmo campo | 5 | 3 |
| Desses, com opção de passe livre no último quadro com posse | 0 | 0 |
| Gols / ataques com entrada e no máximo um jogador de linha em cobertura | 25/69 | 35/75 |
| Gols / ataques com entrada e pelo menos dois em cobertura | 3/12 | 4/12 |

O padrão recorrente foi o portador avançar com o caminho para o gol descoberto. Houve pouca evidência específica de um segundo atacante livre à frente no instante da entrada. O cenário mais frequente também foi observado em ataques sem gol. A comparação identifica uma fragilidade e uma hipótese de treino, sem estabelecer causalidade.

## Critérios de medição

- As coordenadas estão na perspectiva do MAPPO, que defende o lado negativo de x. A entrada é a primeira posse controlada do adversário em x ≤ −0,50 naquela sequência. A troca de posse, um novo lance de bola parada ou um gol encerra a sequência. Os quadros de bola solta preservam a sequência. Três gols do MAPPO original ficam fora das estatísticas de entrada.
- Cobertura é a contagem de jogadores de linha do MAPPO do lado do próprio gol em relação à bola no eixo x. O goleiro fica fora dessa contagem. O critério mede profundidade longitudinal, independentemente do deslocamento lateral.
- Um defensor converge quando está a até 0,30 da bola e sua velocidade tem cosseno ≥ 0,65 com a direção até ela. O segundo atacante livre está adiante ou na mesma linha do portador e a pelo menos 0,10 do jogador de linha do MAPPO mais próximo. Essas distâncias usam as coordenadas do simulador.
- Para a saída de bola, tanto o último domínio próprio quanto o primeiro domínio adversário devem estar no campo defensivo. O limite de 50 passos começa no domínio adversário. Uma opção livre é um companheiro de linha a pelo menos 0,10 de todos os rivais, com corredor de passe desobstruído por pelo menos 0,05. O critério também aceita passe lateral ou para trás.

## Reprodução e exemplo

Após executar a continuação na pasta padrão, rode os comandos a partir da raiz do projeto. O primeiro exige o ambiente de futebol. Os seguintes leem os arquivos de posições já salvos.

```bash
python -m scripts.replay_template_goals --workers 4
python -m scripts.analyze_template_goals
python -m scripts.plot_template_goal
```

Os resultados ficam em `runs/opponent-study/seed167/template-diagnosis/`. O arquivo `goals.csv` registra cada gol e `attacks.csv` registra também as sequências adversárias que não terminaram em gol. Na semente 15.000.000, com o MAPPO inicial à esquerda, o template recupera a bola no passo 594, entra no setor defensivo no passo 724 sem nenhum jogador de linha entre a bola e o gol e marca no passo 763. O arquivo `gol-exemplo.png` mostra as posições reais.

O próximo experimento proposto é ensinar cobertura após perda de posse: o jogador mais próximo pressiona, enquanto um segundo recupera posição entre o portador e o gol. A comparação deve usar uma continuação de controle do mesmo MAPPO inicial e avaliar a frequência de entradas sem cobertura, os gols sofridos e o desempenho ofensivo em jogos completos.
