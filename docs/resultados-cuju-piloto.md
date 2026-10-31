# Piloto cuju — compatibilidade e desempenho local

Concluído em 29/10/2026. Imagem separada `t-zero-gfootball:cuju-pilot`, cuju
0.1.0 instalado com `--no-deps` sobre a imagem E3, preservando torch 2.9.1+cu128,
NumPy 2.2.6 e GRF original. Hardware detectado: Ryzen 7 5700X3D, 16 CPUs lógicas,
RTX 4060 Ti 8 GB; glibc 2.35. Dados e logs em `results/cuju_pilot/`.

## Compatibilidade observada

- Autoteste de CPU: 24/24 casos iguais aos digests da distribuição.
- Autoteste de GPU: 24/24 casos iguais aos digests da distribuição.
- Comparação com GRF local, scoring+checkpoints, simple115v2: cinco casos passaram
  por 3.001 passos, comparando observações, recompensa, término e estado a cada
  100 passos. Casos: 5v5 esquerda seeds 0/7, 5v5 direita seed 7, gol próximo seed 7
  e corrida com goleiro seed 7. Academies incluem reinícios.
- Continuação após carregar estado GRF em cuju: 1.501 passos nos três casos 5v5,
  71 no gol próximo e 95 na corrida com goleiro, até o término do episódio curto.

Foi preciso um ajuste de integração em `scripts/compare_cuju_local.py`: o
`EnvSpecTree.get` do Gym 0.23 lança erro para ID inexistente, enquanto cuju espera
o retorno padrão de `dict.get`. A adaptação altera somente essa consulta ao
registro. O motor e os cálculos de observação/recompensa não foram modificados.
O script upstream fica preservado em `logs/reference-cuju/compare_with_grf.py`;
seu SHA-256 consta em `runtime.json`. Usa precisão compatível com NumPy 2.

Essa é evidência favorável neste conjunto finito, apesar da glibc diferente da
referência declarada pelo cuju. Não prova igualdade de todas as trajetórias,
cenários, representações ou configurações. Ainda não foi validado um adaptador
de treinamento PPO para cuju.

## Velocidade

Mesmo cenário 5v5, um jogador à esquerda, builtin à direita, recompensa
scoring+checkpoints, observação simple115v2 e política E3 direta congelada.
Cada processo faz 100 passos de aquecimento e mede os próximos 1.000. Duas
rodadas intercaladas das seis configurações, sem treinos simultâneos nas janelas
medidas; processos separados evitam reaproveitamento de reserva CUDA.
Torch usa uma thread; cuju usa 4 threads nos lotes 4/64 e 8 no lote 256 CPU.

O benchmark mede coleta com inferência determinística e exclui atualização PPO,
gradientes, gravação de métricas e checkpoints. A seed numérica é 41 nos dois
backends, mas as APIs mapeiam seeds de maneira diferente: esse benchmark não
reivindica trajetórias idênticas. A equivalência foi verificada separadamente
com o protocolo de seeds do script upstream.

Resultados exatos, medianas e variação estão em
`results/cuju_pilot/throughput_summary.json` e `results.md`.

![Velocidade local](../results/cuju_pilot/throughput.png)

## Decisão para o E4

Cuju CPU é um candidato forte para acelerar os experimentos seguintes, inclusive
sem esperar a 4090. A GPU não foi a opção mais rápida nos lotes medidos. Não
extrapolar a taxa de simulação para tempo total de treino ou usar o maior lote
sem recalibrar o orçamento de atualizações do PPO.

O primeiro piloto E4 mantém GRF original e os quatro ambientes para isolar a
mudança de observação frente ao E2 existente. Não inserir às pressas um adaptador
com reset distinto e mudar simultaneamente o tamanho do batch. A migração futura
deverá provar: armazenamento do rollout sem aliasing, terminação/truncamento,
bootstrap correto, estatísticas de episódios, seeds e restauração de checkpoints,
seguida de comparação do ciclo PPO completo. A arena de seleção permanece GRF.
