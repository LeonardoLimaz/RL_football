# Registro de assistência de IA para o anexo do grupo

**Ferramenta utilizada nestes materiais:** Codex, da OpenAI. Em 25/11/2026 o assistente organizou os dois históricos técnicos publicados e reuniu as evidências de seleção do E11. Em 29/11/2026 revisou esses documentos segundo os quatro tópicos do enunciado, organizou comparações por run, extraiu tabelas dos registros e preparou as quatro figuras e suas legendas de referência. Os placares vêm das partidas registradas e os hiperparâmetros vêm das configurações do treino.

**Como completar o anexo:** ao finalizar o PDF, indiquem quais seções, figuras, tabelas ou trechos do grupo usaram esse apoio, com a numeração efetiva do relatório. Acrescentem as outras ferramentas e os prompts que cada integrante tiver usado no relatório. A seleção do material e a redação acadêmica final ficam com o grupo. Abaixo estão os dois pedidos relacionados diretamente a estes documentos de apoio, transcritos com a grafia da conversa.

## Pedido de documentação e consolidação de 25/11/2026

```text
Certifique de deixar o melhor modelo encontrado como sendo o ultimo E obtido e deixe isso claro na main. Alem disso, crie um documento na branch da minha frente (frente-C) explicando tudo que foi feito nela, e os resultados obtidos. E na main tambem crie um documento explicando como foi feita a juncao e os resultados obtidos e tambem fale sobre todos os novos testes e investigacoes que foram realizados e que mesmo assim nao melhoraram o modelo, apresentando seus resultados tambem
```

## Pedido de adequação dos documentos e organização dos resultados de 29/11/2026

```text
A entrega final pede o seguinte:
Um relatório em PDF com no **MÁXIMO 6 páginas, modelo coluna dupla** e as seções abaixo.\
\
1\. Modelagem do MDP. Estados (qual representação de observação e por quê), ações, recompensa, fim de episódio, fator de desconto. Quantos jogadores vocês controlam e por quê. Caso vocês apresentem comparações de modelagens diferentes, apresente aqui também quais são as modelagens testadas.\
2\. Pipeline de treino do agente final. Como o agente submetido foi treinado, com detalhe suficiente para que outra pessoa consiga reproduzi-lo: o algoritmo, a arquitetura da rede e a sequência de fases do treino (cenários, adversários, recompensas, quanto tempo cada fase durou e o que determinou a passagem para a seguinte). Os hiperparâmetros podem ir em uma tabela, sem necessariamente justificar cada valor.\
3\. Experimentos e resultados. As modificações que vocês testaram ao longo do projeto (recompensas, currículo, self-play, adversários, número de jogadores, representação, arquitetura), inclusive as que não entraram no agente final. A seção deve explicar o que levou a cada mudança, contra o que ela foi comparada e o que os dados mostraram (essencialmente, por que não simplesmente usar um treino padrão do PPO?), e termina com o desempenho do agente final contra baselines de dificuldade e versões anteriores dele mesmo.\
4\. Discussão. A interpretação do conjunto: o que funcionou, o que não funcionou e por quê, as limitações do agente final e o que vocês testariam em seguida.\
 \
Regras:\
\
\- Todo resultado precisa de dados: tabelas e gráficos (curvas de treino, placares, taxas de vitória contra `random`, `builtin` e versões anteriores do próprio agente, etc.), com os runs identificados.\
\- Toda decisão precisa de motivo observado. Quando mudaram algo (uma recompensa, uma fase do currículo, a arquitetura), mostrem qual comportamento motivou a mudança, com o dado ou gráfico correspondente, e o que aconteceu depois dela. "Achamos que ficaria melhor" não é motivo; "o agente ficava   parado com a bola, veja a figura X" é.\
\- O uso de inteligência artificial generativa deve ser declarado. Diga em quais partes do relatório utilizou, qual a IA utilizada e o prompt na forma de anexo ao relatório. &#x20;

Nao quero que vc gere o relatorio, isso a gente mesmo ira fazer (meu grupo) o que quero eh que voce modifique os relatorios que vc avia criado para se adequar mais ao estilo do que o relatorio pede, alem disso tambem criar alguma pasta com resultados que podem ser uteis para colocar no relatorio
```
