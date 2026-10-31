# Avaliar e diagnosticar um checkpoint

Execute na raiz do projeto. A exportação deve receber nome novo; não substitua
políticas já usadas em resultados. Confira `weights/source.json`, que registra
o run, passo e SHA-256 do checkpoint. Use a imagem Docker GPU já instalada; a
arena executa a política exportada em CPU, com um thread, conforme suas regras.

Exemplo da avaliação E0 em 24/10/2026:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm -T gfootball python -m arena.check submissions/e0_seed1_final --json results/e0_seed1_final/check.json
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm -T gfootball python -m arena.tournament submissions/e0_seed1_final --out results/e0_seed1_final/tournament -n 20 --workers 2
```

O torneio inclui 20 jogos contra random, 20 contra builtin e 20 entre as próprias
âncoras. Alterna lados e registra a seed de cada partida em `matches.jsonl`.
Ao repetir o comando com a mesma pasta, pula jogos concluídos. Use outra pasta
para uma nova amostra e nunca mude os pesos de uma submissão já avaliada.

As seeds são sorteadas pelo runner oficial e registradas por partida. Não são
pares de seeds comuns entre agentes/candidatos; futuras comparações pareadas
precisam de uma agenda própria pré-fixada. Não use `--max-steps` para resultados.

Diagnóstico com trajetória e vídeo, em pastas novas:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm -T gfootball python scripts/diagnose_football.py submissions/e0_seed1_final --opponent builtin --seed 2026102402 --out results/e0_seed1_final/diagnostic_builtin --video videos/e0_seed1_final/vs_builtin.mp4
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm -T gfootball python scripts/diagnose_football.py submissions/e0_seed1_final --opponent random --seed 2026102401 --out results/e0_seed1_final/diagnostic_random --video videos/e0_seed1_final/vs_random.mp4
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm -T gfootball python scripts/inspect_football_videos.py --results results/e0_seed1_final --videos videos/e0_seed1_final
```

O diagnóstico observa o agente da esquerda e usa `arena.match.play_match` e
`RemoteAgent`. Registra ação, posse, jogador ativo, posição, direção e bola a cada
passo. Não mede eventos oficiais de passe ou chute: comandos podem não ser
executados quando não há posse, ou em animações e reinícios. Tempos instrumentados
incluem comunicação e coleta de dados; use os tempos de `arena.check` para a
verificação de inferência. Vídeos/diagnósticos não entram no resumo do torneio.

Gráficos e CSVs (Python local com Matplotlib e NumPy):

```powershell
.venv\Scripts\python scripts/summarize_football_evaluation.py --results results/e0_seed1_final --run runs/ppo_football_baseline/GFootball-5_vs_5-v0__a1ff80e299ee70c4__1__20261024_093226 --team e0-seed1-final
```

O resumo exige 20 partidas completas por adversário, dez em cada lado, sem
forfeits. Se ocorrer forfeit, investigue e relate antes de produzir a análise;
não apague silenciosamente o jogo. Intervalos de Wilson de 95% são calculados
para a proporção de vitórias. Não estimam variação entre seeds de treinamento.

Os arquivos grandes em `runs`, `results`, `videos`, `submissions` e `logs` são
ignorados pelo Git. Preserve essas pastas em backup junto com o código: um
clone do repositório não recupera os resultados nem os pesos locais.
