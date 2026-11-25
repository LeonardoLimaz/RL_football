# Por que o apoio diagonal raramente abriu um passe à frente?

O [teste de apoio diagonal](experimento-apoio-diagonal.md) encontrou uma linha livre em 10 de 552 posses sob pressão contra o template e em 5 de 356 contra as regras v2. Este diagnóstico localiza o primeiro requisito que continuou faltando mesmo no melhor momento de cada posse.

## Como ler os dados

Reproduzimos as mesmas políticas, sementes, lados e ações do teste anterior. Consideramos jogo corrido com portador controlado, antes de x = 0,70, no referencial do time que ataca. Há pressão quando um adversário ativo está a menos de 0,10 do portador. Os limiares usam as coordenadas do simulador. Para cada quadro sob pressão, um receptor precisa passar sucessivamente pelos seguintes critérios.

1. Ser um companheiro de linha ativo pelo menos 0,05 à frente do portador em x.
2. Estar em posição legal estimada a partir da bola, do meio-campo e do penúltimo rival.
3. Ter pelo menos 0,10 de espaço até o rival mais próximo.
4. Ter uma linha de passe com pelo menos 0,05 de espaço entre cada rival e o segmento que liga o portador ao receptor.

O quarto requisito inclui o ponto de partida do passe. Quando há um rival a menos de 0,05 do portador, o segmento falha mesmo que o adversário esteja atrás dele. Contamos separadamente esse veto e o bloqueio que ocorre quando todos os rivais já estão a pelo menos 0,05 do portador. Também recalculamos o último filtro ignorando apenas os rivais tão próximos da origem e mantendo a marcação sobre o receptor. Isso mede a sensibilidade do indicador à geometria. A distância ao segmento não prevê se uma bola realmente seria interceptada.

Uma posse pode apresentar vários impedimentos em momentos diferentes. A tabela de causas atribui uma categoria exclusiva pelo requisito mais avançado que **algum mesmo receptor** satisfez em **algum quadro sob pressão**. Assim, uma posse com opção livre por apenas um passo já conta como aberta. Uma posse na categoria de marcação chegou a ter um companheiro adiantado em posição legal, mas nenhum receptor assim ficou livre sob pressão. A distribuição descreve o funil nessa ordem, não o efeito causal isolado de remover cada adversário.

Para testar a ideia de antecipar o passe, procuramos a mesma geometria livre nos 20 passos imediatamente anteriores à **primeira pressão da posse**. Exigimos o mesmo portador, controle contínuo, bola em jogo e x < 0,70. Bola solta, troca de portador ou reinício interrompem essa janela. Distinguimos as posses que já começam sob pressão daquelas em que realmente havia um momento anterior observável.

## Resultados nas 96 partidas

Os 96 replays passaram nas conferências com o arquivo do experimento. A amostra contém 1.834 posses sob pressão, das quais 908 foram jogadas com apoio. Cada coluna abaixo conta posses distintas.

| Melhor situação alcançada sob pressão | Template original | Template com apoio | V2 original | V2 com apoio |
|---|---:|---:|---:|---:|
| Nenhum companheiro chegou a 0,05 à frente | 361 | 325 | 267 | 241 |
| Nenhum receptor adiantado em posição legal estimada | 8 | 3 | 7 | 10 |
| Todos os receptores adiantados e em posição legal continuaram marcados | 171 | 90 | 73 | 59 |
| Receptor livre, mas rival a menos de 0,05 do portador | 26 | 111 | 2 | 37 |
| Receptor livre, origem livre, trajeto bloqueado | 3 | 13 | 0 | 4 |
| Linha livre | 6 | 10 | 2 | 5 |
| **Total** | **575** | **552** | **351** | **356** |

**Quando a corrida começa.** Com o apoio ligado, a primeira observação elegível já tinha pressão em 509 de 552 posses contra o template (92,2%) e em 209 de 356 contra o v2 (58,7%). Nesses casos a regra pode começar a movimentar o companheiro já sob marcação. Nas 325 posses contra o template que terminaram sem ninguém suficientemente à frente, o algoritmo chegou a designar um corredor durante a pressão em 313. Contra o v2 foram 199 de 241. Em 187 dessas 325 posses contra o template e em 184 das 241 contra o v2, nem mesmo um companheiro ultrapassou a coordenada x do portador sob pressão. Nos demais casos ele chegou a ultrapassá-la por menos de 0,05.

Um exemplo é a semente 17.700.000, lado esquerdo, contra o template. A posse com apoio iniciada no passo 2.493 já começou pressionada. Houve 155 quadros sob pressão e em 116 a regra designou um corredor. Mesmo no melhor quadro, o companheiro mais adiantado ainda estava 0,131 atrás do portador em x.

**O peso do critério geométrico.** Com apoio contra o template, 134 posses chegaram a ter um receptor adiantado, livre e em posição legal (111 + 13 + 10), mas apenas dez tiveram um segmento livre. Ao retirar apenas os rivais a menos de 0,05 do portador do teste de trajetória, 119 das 542 posses antes classificadas como fechadas passaram a ter uma opção geométrica. A taxa total passaria de 10/552 (1,8%) para 129/552 (23,4%). Contra o v2, passaria de 5/356 (1,4%) para 34/356 (9,6%). Essa recontagem percorre todos os quadros e pode recuperar uma posse por um quadro diferente daquele que determinou sua categoria na tabela. O exercício não executou passes.

**Havia um passe antes da pressão?** Entre as 542 posses com apoio que ficaram fechadas contra o template, 39 tinham um histórico elegível imediatamente anterior à primeira pressão, e apenas três dessas 39 já tinham uma linha livre. Contra o v2, havia histórico em 143 de 351, e linha livre em 14 dessas 143. A janela cobre até 20 passos contínuos com o mesmo portador. Não mede opções posteriores entre duas ondas de pressão ou para o jogador que tinha a bola antes de uma troca de posse.

**Implicação para o próximo treino.** A primeira hipótese a testar é o posicionamento de um companheiro antes da confirmação da posse, durante uma disputa por bola solta. A regra atual espera a recuperação e, contra o template, quase sempre já encontra pressão no primeiro passo elegível. Medir a posição desse companheiro no instante da recuperação, as opções criadas e os gols sofridos permite verificar o benefício e o custo defensivo de sair da marcação mais cedo. Em paralelo, as 119 posses sensíveis ao critério da origem identificam situações específicas para um futuro teste de passe no simulador.

[Gráfico da distribuição de causas](../reports/diagnostico-apoio-diagonal/causas.png) · [Resumo numérico](../reports/diagnostico-apoio-diagonal/summary.json)

## Reprodução

Após gerar as partidas do estudo de apoio diagonal, execute na raiz do projeto, no ambiente de Google Research Football.

```bash
python -m scripts.diagnose_diagonal_lanes --workers 8
python -m scripts.plot_diagonal_diagnosis
```

O diagnóstico salva uma partida por arquivo em `runs/diagonal-lane-diagnosis` e recupera as partidas concluídas ao repetir o comando. A publicação do resumo exige coincidência com os placares, duração, contagens de posses, passos sob pressão, linhas abertas, alterações sem bola e pedidos de passe da avaliação original. [Dados por posse](../reports/diagnostico-apoio-diagonal/possessions.csv) · [Dados por jogo](../reports/diagnostico-apoio-diagonal/games.csv) · [Protocolo](../reports/diagnostico-apoio-diagonal/protocol.json)
