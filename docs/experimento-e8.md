# E8 — mudança estrutural inspirada no DB-Football

Autorizado em 30/10/2026. Novo treino do zero, independente de E0–E7.
Não é uma reprodução integral do DB-Football, nem MAPPO com crítico centralizado.
É IPPO com parâmetros compartilhados entre quatro jogadores de linha.

## Motivação observada

O [diagnóstico D6](resultados-e7-d6.md) mostrou que E7 preservou o exercício
fácil (20/20), mas continuou com 0/20 no médio/distante e perdeu 0–710 para
builtin em 40 jogos. Na trajetória de seis partidas, 99,29% das ações com
posse controlada foram LEFT. O export reproduziu o modelo original: o problema
estava na política aprendida, não em uma troca de ações na submissão.

Isso motiva treinar a tarefa de torneio desde o início, aumentar o controle da
equipe e adotar um conjunto coerente de componentes existentes. O usuário
autorizou comparar o pacote primeiro; as ablações serão posteriores se houver
ganho. Não atribuir eventual melhora a um componente isolado.

## Modelagem e pacote

| Componente | E8 |
|---|---|
| Ambiente | GRF `5_vs_5`, duração configurada 3000; engine pode produzir 3001 transições |
| Controle | 4 jogadores de linha; goleiros `controllable=False` no cenário oficial |
| Observação | `basic_5`: 114 características físicas + 19 disponibilidades |
| Encoder | Posições, direções, velocidades, papel, fadiga, posse, distância, zonas e vizinhos |
| Ações | 19, com máscara tática idêntica na coleta, loss e inferência |
| Redes | Ator/crítico separados, LayerNorm114 → 256/128/64 ReLU |
| Crítico | PopArt, momentos exponenciais por amostra beta=0,99999; preserva valor desnormalizado |
| Recompensa | `5 * scoring`, compartilhada; gol a favor +5, contra −5; sem bônus de comandos |
| Desconto / GAE | 0,9995 / 0,95 |
| PPO | 5 épocas, clip 0,2, minibatch 1024, Adam 5e-4 constante, eps 1e-5 |
| Regularização | Entropia 0,01; grad norm 0,5; interrompe época se KL estimada >0,03 |
| Coleta | 4 processos, 256 passos/processo/update = 1024 transições = 4096 amostras de jogador |
| Orçamento | 5.242.880 transições reais / 20.971.520 decisões de jogador; seed 83 |
| Dispositivo | Coleta/inferência CPU; atualização da rede CUDA |
| Fim de partida | Terminal finito: não propaga bootstrap ou GAE para a partida seguinte |

O encoder e as máscaras foram adaptados diretamente de
[basic_5/encoder_basic.py](https://github.com/Shanghai-Digital-Brain-Laboratory/DB-Football/blob/a89b2c230e68e37752be6bb912c39d87796039da/light_malib/model/gr_football/basic_5/encoder_basic.py),
revisão `a89b2c230e68e37752be6bb912c39d87796039da`. Foram removidas dependências
de Logger/Gym e acrescentada uma entrada para observações raw. A matemática
das features/máscaras é preservada; gramática de ações permanece desativada.
A licença Apache e os créditos originais acompanham código e cada submissão.

A máscara permite chute perto do gol (x≥0,64, |y|≤0,27), restringe comandos
com a bola distante e trata cobranças. Ela **não impede recuar** e não assegura
que um comando de passe/chute resulte em contato. Dados do monitor com esses
nomes são solicitações com posse, não passes completados ou finalizações oficiais.

LayerNorm, PopArt, gamma alto e MLP seguem ideias da
[configuração da liga](https://github.com/Shanghai-Digital-Brain-Laboratory/DB-Football/blob/a89b2c230e68e37752be6bb912c39d87796039da/light_malib/expr/gr_football/expr_10_vs_10_seq_league.yaml).
A entropia positiva, coleta pequena e critic loss quadrática são escolhas locais.
Não implementamos PSRO/Nash, exploiters distribuídos, recorrência ou crédito
retrospectivo do DB-Football nesta versão. A infraestrutura completa de 11×11
não cabe diretamente no objetivo 5×5 e no hardware local.

## Adversários e avaliação

Antes do primeiro snapshot treinado: 75% builtin, 25% E6-credit congelado.
Depois: 50% builtin, 25% E6-credit, 25% distribuídos pelos últimos quatro
snapshots aceitos. Sorteio por partida; adversário nunca muda no meio do jogo.
Todos os snapshots permanecem em disco, mesmo quando saem da população ativa.

Avaliação inicial e a cada 524.288 transições: dois seeds, ambos os lados
(4 partidas/adversário), contra builtin, random, E6 e o melhor snapshot anterior
quando diferente. Esses poucos jogos são diagnóstico, não prova de melhora.
Escolha provisória: vitórias contra builtin, depois saldo de gols. Não substituir
a submissão anterior oficial por esse vencedor provisório.

Se dois checkpoints seguidos sofrerem ≥20 gols/partida e ≥10 a mais que o
melhor anterior contra builtin, o treino pausa com STOP e mantém checkpoints.
Isso detecta regressões graves; não é teste estatístico de significância.

Ao completar o orçamento, o selecionado passa por avaliação independente:
20 seeds novos, ambos os lados, 40 jogos por adversário (builtin, random, E6,
E2 e o último candidato se diferente), seguida do verificador oficial completo.
Seeds de validação começam em 983000; avaliação final em 1983000.
Cada partida registra lados, seed, placar, duração e histograma de ações.
É necessário repetir seeds de treino se a melhora justificar a expansão.

O marco de 2.097.152 transições permite uma comparação de orçamento de
ambiente aproximadamente igual a E2/E4/E5. Ainda assim, quatro jogadores
geram quatro vezes mais amostras por transição e usam mais computação. A
comparação final mede o pacote completo; não isola arquitetura, recompensa
ou número de jogadores. Registrar também tempo e decisões de jogador.

## Checkpoints e execução

Run principal: `runs/e8_db5_seed83`. Não reutiliza pesos/Adam do E7.
Checkpoints atômicos a cada 16.384 transições, cinco recentes retidos; marcos
de avaliação permanentes em `milestones/`. Incluem pesos, Adam, PopArt,
RNGs, contadores, configuração, hashes e população. Cada snapshot inclui
pesos TorchScript, encoder, manifesto com quatro jogadores e prova de 600
estados / 2400 ações verificados contra a política original.

Retomada preserva o aprendizado exatamente no último update salvo, mas
reinicia partidas parciais: não serializa o estado físico do engine. Mantém
o gerador de seeds de cada worker e registra quantos passos parciais foram
abandonados. Interrupção forçada pode perder até 16.384 transições de treino;
STOP voluntário salva ao finalizar o update. Durante avaliação, conclui os
jogos em andamento e reaproveita os resultados já gravados na retomada.

No PowerShell, a partir da raiz do projeto:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml -f docker-compose.e3.yml run -d --name futebol-rl-e8-db5-seed83 -T gfootball python -u -m scripts.train_db5 --run runs/e8_db5_seed83
```

Pausar:

```powershell
New-Item -ItemType File -Path runs/e8_db5_seed83/STOP -Force
```

Após confirmar `paused` no monitor, retomar o mesmo container:

```powershell
Remove-Item -LiteralPath runs/e8_db5_seed83/STOP
docker start futebol-rl-e8-db5-seed83
```

O comando precisa manter a configuração. Mudanças de código/configuração
são recusadas na retomada desse run para impedir misturar experimentos.
Para inspecionar: `status.json`, `metrics.jsonl`, `episodes.jsonl`,
`evaluations/*/summary.json`, `best.json` e `final_check.json`.
Monitor local previsto: http://127.0.0.1:8772/.

## Validação de implementação

Testes unitários passam em Windows/PyTorch 2.11 e Docker/PyTorch 2.9.1:
dimensões/máscaras, PopArt preservando valores, GAE sem cruzar partidas ou
jogadores, export equivalente e update PPO com gradientes finitos.
O teste real separado `runs/e8_db5_smoke1` verifica pausa/retomada,
avaliação, snapshots e contrato da arena antes do treino principal.
Os resultados desse teste curto não medem qualidade de futebol.

Preflight concluído em 30/10/2026 às 16:45 (Brasília): 6 testes unitários no
Docker; pausa em 2048 e retomada até 8192 transições; três marcos permanentes;
população com snapshot ativada. `final_check.json`: PASS, 2400/2400 ações,
3,1 MB, inferência média 0,71 ms para os quatro jogadores (limite 20 ms).
Partidas do verificador sem corte de duração. A validação adicional
`results/e8_preflight/worker.json` passou com 4×4 controlados, goleiros da IA,
recompensa de gol, fim em 3001 passos e reinício automático.
