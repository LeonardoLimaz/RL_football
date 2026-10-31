# D5 — chutes do E6 em 5×5

Protocolo registrado em 30/10/2026, antes da coleta. Sem treino novo.
Pesos finais congelados de E6 control/credit, argmax, builtin, ambas as posições,
seeds 2026111300–2026111302: 12 partidas de 3.001 transições. Subconjunto
descritivo da avaliação existente, não nova evidência independente de desempenho.
Reproduzir placares e contagens de comandos da arena antes de interpretar dados.

Guardar observações antes/depois, ações e hashes por partida. Aplicar o detector
conservador D4 sem alterar seus limiares. Separar pedidos, pedidos com posse,
sequências consecutivas de pedidos com posse e contatos candidatos. Coordenadas
relativas ao time: x<0 é campo próprio; x>=0,6 e |y|<=0,2 define uma região
avançada central apenas para descrição. Distâncias normalizadas, não metros.
Registrar proximidade do adversário, velocidade inicial da bola e recuperação.
Recuperação pelo goleiro não é prova de defesa; contato não é chute no alvo.

Selecionar o primeiro contato não ambíguo por agente/lado para quatro replays e
intervenções: substituir o grupo de pedidos por idle, mantendo outras ações.
Verificar reprodução original até 1e-6; deslocamento XY maior que 0,005 em até
quatro passos depois do contato sustenta influência do grupo de comandos.
Isso não mede precisão/recall global do detector nem identifica o pedido exato.

Execução: `python scripts/diagnose_e6_shots.py`. Cada partida concluída é salva;
reinício retoma os artefatos. `STOP` em `results/d5_e6_shots/` pausa entre lotes
de quatro partidas; remover o arquivo antes de retomar. Replays e intervenções
são curtos e persistidos individualmente. Diagnóstico não modifica checkpoints,
recompensas, submissões ou o painel do treino E6 concluído.
