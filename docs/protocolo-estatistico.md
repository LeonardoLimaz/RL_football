# Protocolo estatístico e monitoramento

Regras comuns às frentes para comparar variantes de treino. Baseadas nas boas
práticas de Deep RL (Henderson et al., 2018; Agarwal et al., 2021): uma seed
não é um resultado, e a curva de treino não mede desempenho.

## Comparações entre variantes

- **Seeds:** no mínimo 5 por variante, **o mesmo conjunto de seeds e a mesma
  ordem** para todas. Com menos de 5, o resultado é exploratório e deve ser
  descrito assim (o agregador imprime o aviso).
- **Unidade de reamostragem:** a seed de treino. Jogos de avaliação de um mesmo
  treino não são independentes; o bootstrap nunca reamostra jogos.
- **Estatística:** IQM (média interquartil) com IC 95% por bootstrap percentil
  (10.000 reamostragens, seed do bootstrap fixa). Diferenças são pareadas por seed.
- **Métrica por seed:** `score` (vitória = 1, empate = 0,5), `win_rate` ou
  `goal_diff`. Prefira `score`: E8/E9 têm muitos empates, que `win_rate` ignora.
- **Decisão definida antes de ver os dados:** escreva no protocolo do
  experimento qual métrica, adversário e diferença mínima contam como melhora.

```powershell
python -m scripts.aggregate_seeds --opponent builtin --metric score `
  --variant direto  runs/d1/evaluations/final_gs.../summary.json runs/d2/... `
  --variant curriculo runs/c1/evaluations/final_gs.../summary.json runs/c2/... `
  --out results/<experimento>/aggregate.json
```

Os `summary.json` são os de `train_db5.gate` (uma pasta `final_gs*` por treino).
O script também grava um `.md` ao lado do JSON.

## Avaliação

- Avaliação separada do treino, nunca a recompensa de treino como resultado.
- **Informe o modo da política** (argmax ou amostragem). No E8, 95,9% das
  decisões eram RIGHT sob argmax; relate os dois modos ao diagnosticar ataque
  (como no D1). O `gate` atual avalia em um modo só.

## Monitoramento durante o treino

`metrics.jsonl` e o painel (`scripts/monitor_training.py`) mostram:

| Métrica | Leitura |
|---|---|
| `losses/explained_variance` | Qualidade do crítico. 1 = ótimo; 0 = inútil; **< 0 = alerta**. Queda súbita costuma preceder colapso da política. `null` quando os retornos do lote são constantes. |
| `losses/entropy` | Queda brusca = colapso prematuro. Observe após mudanças de cenário ou fase. |
| `losses/approx_kl`, `losses/clipfrac` | Alta e persistente: reduza `learning_rate` ou `epochs`. |

Calculada sobre o lote, na escala física, antes das atualizações (após o PopArt
ela é invariante). Métricas isoladas enganam: leia-as junto da avaliação.

## Aviso: hash do código nos runs

O `cfg` dos treinadores inclui o SHA-256 do código-fonte. A adição de
`explained_variance` a `scripts/train_db5_attack.py` altera esse arquivo:
**runs E9 iniciados antes desta mudança não retomam** (`Run
configuration/source changed`). Os runs publicados (E8, E9) estão concluídos;
novos treinos usam pastas novas. O mesmo diagnóstico em `scripts/train_db5.py`
vem da Frente B (PR #6); esta PR não altera esse arquivo para evitar conflito.
