# D4 — validação inicial dos eventos de futebol

Concluído em 29/10/2026. Etapa de diagnóstico anterior a uma nova recompensa.
Nenhum peso, recompensa do ambiente ou treino PPO foi alterado. Os checkpoints
de E4/E5 e as submissões anteriores permanecem disponíveis.

## O que foi implementado

`core/football_events.py` acompanha observações antes/depois da ação e guarda o
ID do jogador que pediu passe/chute. Espera evidência de mudança na velocidade
horizontal da bola, distingue recepção por companheiro de recuperação por rival,
aceita primeiro toque com bola livre e corta cadeias em interrupções, gols,
posse adversária ou tempo excedido. Trocar o jogador controlado não transfere a
autoria da ação. Vários pedidos consecutivos formam um grupo, não vários passes.

O motor não fornece, nessas observações, um registro oficial de todos os contatos.
Assim, os contatos e créditos são candidatos heurísticos; `pass_completed`
significa recepção observada após um contato candidato. Casos disputados são
marcados ambíguos. Gols sem chute associado ficam sem atribuição individual.
Nenhuma recompensa é emitida pelo módulo.

Limiares: pedido observado a até 0,05 da bola; janela de 12 passos; velocidade
horizontal mínima 0,012; mudança de velocidade mínima 0,008; voo máximo de 60
passos; deslocamento mínimo de passe 0,03; assistência direta até 150 passos.
Usam as unidades das observações GRF, não metros. Os dois exemplos com seed 17
(chute com gol vazio e passe com goleiro) orientaram esses valores. Seeds 29 e
43 foram mantidas fora dessa inspeção inicial. São limiares de diagnóstico,
sem demonstração de cobertura de bolas altas, disputas ou todas as bolas paradas.

## Dados coletados

30 trajetórias, 55.836 transições, três seeds (17, 29, 43). Partidas completas
5v5 dos dois lados contra builtin; exercícios curtos e controles sem comando.
Além disso, três episódios de um cenário artificial com dois atacantes e gol
vazio validaram a sequência de assistência. Esse cenário é apenas um teste,
não evidencia força competitiva nem foi incorporado ao currículo.

| Grupo | Episódios | Pedidos de passe/chute | Contatos candidatos passe/chute | Recepções de passe | Gols próprios |
|---|---:|---:|---:|---:|---:|
| Chutar no exercício de gol vazio | 3 | 0 / 43 | 0 / 3 | 0 | 3 |
| Controles sem comando | 6 | 0 / 0 | 0 / 0 | 0 | 0 |
| Passe e chute com goleiro | 3 | 6 / 29 | 3 / 3 | 3 | 0 |
| Política programada para passar, 5v5 | 6 | 2.585 / 0 | 867 / 0 | 833 | 0 |
| E4, ação mais provável, 5v5 | 6 | 0 / 0 | 0 / 0 | 0 | 2 |
| E4, amostragem, 5v5 | 6 | 93 / 20 | 1 / 1 | 1 | 3 |

Gols próprios são gols da equipe, incluindo os jogadores da IA. Os gols das
partidas E4 não receberam crédito individual do detector: não havia um chute
controlado rastreado até esses gols. Isso evita atribuir automaticamente ao
agente um gol marcado por um companheiro da IA. A tabela não é uma nova
comparação estatística de desempenho; são trajetórias para diagnóstico.

## Verificações independentes

1. Oito testes unitários passaram: atraso, primeiro toque, recepção, troca de
   controle sem passe, interrupção por rival, grupo de pedidos repetidos,
   ambiguidade, pedido distante, gol sofrido e expiração.
2. Em cada trajetória com contatos, foram selecionados os dois primeiros
   candidatos (ou todos, quando havia menos), mais os contatos dos três testes
   artificiais. Total: 29 contatos para intervenção, incluindo 20 nas seeds
   29/43. Repetir os comandos originais reproduziu os estados registrados,
   com tolerância exigida de 1e-6.
3. Substituir pelo comando neutro apenas o grupo de pedidos ligado ao candidato
   mudou a posição horizontal da bola em 29/29 casos. Critério: distância maior
   que 0,005 entre trajetórias, do contato até quatro passos depois. O menor
   efeito observado foi 0,0491. Isso apoia influência causal do grupo de pedidos;
   não identifica qual pedido repetido acionou a animação e não é uma estimativa
   de precisão/recall do detector sobre todos os contatos de uma partida.
4. Nos três cenários artificiais houve passe, recepção, chute e gol; foram
   registrados um candidato a crédito de gol e um de assistência por episódio,
   com IDs distintos para passador e finalizador.
5. Foram produzidos quatro replays com comandos gravados e comparação de estados
   sem divergência: primeiro toque, passe seguido de chute recuperado pelo
   goleiro, assistência no cenário artificial e passes controlando o lado direito.
   As folhas de quadros permitem conferir os momentos e as trocas de controle.

Exemplo artificial, seed 17: pedidos de passe nos passos 6/8, saída da bola no
9, recepção no 28, chute no 39, gol no 53. Passador = jogador 2; finalizador =
jogador 1. Esse atraso explica por que contar somente a ação no instante da
saída da bola, ou exigir posse antes de todo chute, perde jogadas válidas.

![Passe, recepção, chute e gol no cenário de validação](../results/d4_event_validation/replays/assist_empty_left_17.jpg)

Vídeo: `results/d4_event_validation/replays/assist_empty_left_17.mp4`.
É uma política programada de teste, não o agente aprendido.

## Decisão para a próxima recompensa

Não usar bônus por qualquer passe concluído: a política programada produziu
833 recepções em seis jogos completos e nenhum gol próprio. Dar +0,02 por cada
uma já produziria 16,66 de bônus total sem um gol. Esse comportamento observado
torna concreta a possibilidade de explorar um bônus de passe sem atacar.

Investigar crédito condicionado à contribuição para gol, com valor limitado por
gol e sem multiplicar o bônus por repetir comandos. Contudo, esse sinal teria
ficado zerado nos jogos 5v5 de E4 coletados. Só acrescentá-lo ao mesmo treino não
garante exploração suficiente: o próximo piloto deve verificar a frequência de
ativação em exercícios de finalização/passe, antes de investir em outro treino
longo. Se comparar currículo e crédito, ambos os braços devem ter o mesmo
currículo e orçamento, variando apenas o crédito.

Ainda falta implementar/validar a redistribuição nos buffers do PPO: separar
episódios/ambientes, tratar contribuições que atravessam rollouts, recalcular GAE
após o ajuste e preservar estado ao pausar. Não premiar o jogador atualmente
selecionado quando a contribuição veio de outro instante. O detector está pronto
para instrumentação e testes controlados; não foi ligado a recompensas de produção.

## Reproduzir e consultar

- Coleta: `python scripts/collect_event_validation.py` (Docker GRF).
- Eventos: `python scripts/analyze_event_validation.py`.
- Intervenções e cenário artificial: `python scripts/validate_event_counterfactuals.py` (Docker).
- Replays: `python scripts/render_event_validation.py` (Docker).
- Testes: `python -m pytest tests/test_football_events.py`.

Dados: `results/d4_event_validation/`. Planos, hashes de trajetórias, parâmetros
e versão do detector estão em `plan.json`, `analysis/summary.json` e
`counterfactuals/plan.json`. Resultados das intervenções em
`counterfactuals/summary.json`. Coleta salva cada episódio completo e aceita
`STOP`; repetir o comando retoma, reiniciando apenas episódios incompletos.
