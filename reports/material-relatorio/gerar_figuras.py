"""Regenera as figuras de uma coluna usando os CSVs e os logs de treino."""
import csv
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

PASTA = Path(__file__).resolve().parent
AZUL, LARANJA = "#145777", "#a84b19"


def linhas(nome):
    with (PASTA / nome).open(encoding="utf-8", newline="") as arquivo:
        return list(csv.DictReader(arquivo))


def salvar(figura, nome):
    figura.savefig(PASTA / nome, dpi=360, facecolor="white")
    plt.close(figura)


def validacao():
    figura, eixo = plt.subplots(figsize=(3.5, 2.55), layout="constrained")
    dados = linhas("validacao-abc.csv")
    for nome, cor, estilo in [("ippo", AZUL, "o--"), ("mappo", LARANJA, "s-")]:
        pontos = [r for r in dados if r["run"].endswith("/" + nome)]
        eixo.plot([int(r["passo"]) / 1000 for r in pontos],
                  [float(r["score_medio_pct"]) for r in pontos], estilo,
                  color=cor, label=nome.upper(), markersize=4)
    eixo.set(xlabel="Transições de treino (milhares)", ylabel="Score de validação (%)",
             xticks=[0, 131.072, 262.144, 393.216], xticklabels=["0", "131", "262", "393"],
             ylim=(72, 101))
    eixo.yaxis.set_major_locator(MultipleLocator(5))
    eixo.grid(axis="y", alpha=.24)
    eixo.legend(loc="lower left", ncols=2)
    salvar(figura, "01-validacao-abc.png")


def liga():
    figura, eixo = plt.subplots(figsize=(3.5, 2.45), layout="constrained")
    dados = linhas("liga-pareada.csv")
    for comparacao, rotulo, cor, simbolo, deslocamento in [
        ("C1-C0", "C1 − C0", AZUL, "o", -.07),
        ("C2-C1", "C2 − C1", LARANJA, "s", .07),
    ]:
        por_seed = {int(r["seed_rl"]): float(r["variacao_score_pp"])
                    for r in dados if r["comparacao"] == comparacao}
        eixo.scatter([i + deslocamento for i in range(3)],
                     [por_seed[s] for s in (97, 113, 167)], color=cor,
                     marker=simbolo, s=26, label=rotulo, zorder=3)
    eixo.axhline(0, color="#666", lw=.7)
    eixo.axhline(5, color="#444", lw=.9, ls=":", label="Margem +5 pp")
    eixo.set(xlabel="Seed de treino", ylabel="Diferença de score (pp)",
             xlim=(-.45, 2.45), ylim=(-9, 14), xticks=[0, 1, 2], xticklabels=["97", "113", "167"])
    eixo.legend(loc="upper right", fontsize=7)
    salvar(figura, "02-liga-pareada.png")


def torneio():
    figura, eixo = plt.subplots(figsize=(3.5, 2.65), layout="constrained")
    ordem = ["Random", "B0 intermediário", "B0 final", "Frente C", "Builtin", "Template"]
    dados = [r for r in linhas("placares.csv") if r["bateria"] == "ABC / teste"]
    for run, label, cor, marcador, offset in [
        ("abc/bc97", "BC", AZUL, "o", -.14),
        ("abc/seed113/mappo/gs131072", "E11", LARANJA, "s", .14),
    ]:
        pontos = {r["adversario"]: float(r["score_pct"]) for r in dados if r["run"] == run}
        eixo.scatter([pontos[a] for a in ordem], [i + offset for i in range(len(ordem))],
                     color=cor, marker=marcador, s=20, label=label, zorder=3)
    eixo.set(xlabel="Score no teste (%)", xlim=(-3, 105), xticks=[0, 25, 50, 75, 100],
             yticks=range(len(ordem)), yticklabels=ordem)
    eixo.invert_yaxis()
    eixo.grid(axis="x", alpha=.24)
    eixo.legend(loc="upper left")
    salvar(figura, "03-teste-abc.png")


def treino():
    figura, eixo = plt.subplots(figsize=(3.5, 2.55), layout="constrained")
    for arm, cor, estilo in [("ippo", AZUL, "--"), ("mappo", LARANJA, "-")]:
        arquivo = PASTA.parent / "e11-final" / f"{arm}-metrics.jsonl.gz"
        with gzip.open(arquivo, "rt", encoding="utf-8") as origem:
            updates = (json.loads(linha) for linha in origem)
            pontos = [(r["global_step"] / 1000, r["football/scoring_mean_last100"])
                      for r in updates if "football/scoring_mean_last100" in r]
        passos, saldos = zip(*pontos)
        eixo.plot(passos, saldos, estilo, color=cor, label=arm.upper(), lw=1.3)
    eixo.set(xlabel="Transições de treino (milhares)", ylabel="Saldo médio de gols por jogo",
             xticks=[0, 131.072, 262.144, 393.216], xticklabels=["0", "131", "262", "393"])
    eixo.grid(axis="y", alpha=.24)
    eixo.legend()
    salvar(figura, "04-treino-abc.png")


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "legend.frameon": False, "axes.spines.right": False,
                         "axes.spines.top": False})
    validacao()
    liga()
    torneio()
    treino()
