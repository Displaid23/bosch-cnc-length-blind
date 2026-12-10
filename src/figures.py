"""Figure del paper (PDF + PNG) dai riepiloghi in risultati/baseline/.

Fig. 0  Durata relativa good contro NOK per OP (scorciatoia della durata)
Fig. 1  AUROC e FPR(τ) per metodo: ID (S0) contro shift di macchina (S1) e di tempo (S3)
Fig. 2  Scomposizione macchina × tempo (S4): Δ_macchina e Δ_tempo per metodo
Fig. 3  Adattamento senza etichette: none contro a_batch (AUROC e FPR(τ)), media sui fold e celle OOD di S1–S4 (solo N1)
Uso: .venv/Scripts/python -I src/figures.py   (dopo summarize.py e adapt.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import ROOT  # noqa: E402

B = ROOT / "risultati" / "baseline"
FIG = ROOT / "paper" / "fig"
# slot categoriali 1–3 della palette di riferimento (validati a coppie, modo chiaro)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
METHODS = ["RMS (banale)", "IF", "OCSVM", "LOF", "kNN", "Mahalanobis", "PCA",
           "LOF [VMD]", "kNN [VMD]", "CAE1D", "DeepSVDD", "GANomaly"]
LABEL = {"RMS (banale)": "RMS (trivial)"}

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def dots(ax, df, cols, colors, labels, x_label, log=False):
    ms = [m for m in METHODS if m in df.index]
    y = range(len(ms))
    for m_i, m in enumerate(ms):
        v = df.loc[m, cols].values.astype(float)
        ax.plot([v.min(), v.max()], [m_i, m_i], color=GRID, lw=2, zorder=1)
    for c, col, lab in zip(cols, colors, labels):
        ax.scatter(df.loc[ms, c], list(y), s=36, color=col, edgecolor="white", lw=1.2,
                   zorder=3, label=lab)
    ax.set_yticks(list(y), [LABEL.get(m, m) for m in ms])
    ax.invert_yaxis()
    ax.set_xlabel(x_label)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    if log:
        ax.set_xscale("log")


def fig0():
    import numpy as np
    d = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    ops = sorted(d.op.unique())
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    rng = np.random.default_rng(1)
    for i, op in enumerate(ops):
        sub = d[d.op == op]
        rel = sub.duration_s / sub[sub.y == 0].duration_s.median()
        g, b = rel[sub.y == 0], rel[sub.y == 1]
        ax.scatter(i + rng.uniform(-.25, .25, len(g)), g, s=3, color="#8a8a8a", alpha=.5,
                   lw=0, label="normal (OK)" if i == 0 else None)
        ax.scatter(i + rng.uniform(-.12, .12, len(b)), b, s=16, color="#c0392b", marker="x",
                   lw=1, label="anomalous (NOK)" if i == 0 else None)
    ax.axhline(1, lw=.6, color=INK2)
    ax.set_xticks(range(len(ops)), ops, rotation=45)
    ax.set_ylabel("duration / median OK duration")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "fig0_duration_shortcut")


def fig1():
    r = pd.read_csv(B / "riepilogo_metodo_split.csv")
    r = r[r.cond == "N1"]
    a = r.pivot(index="method", columns="split", values="auroc")
    f = r.pivot(index="method", columns="split", values="fpr_tau").clip(lower=1e-3)
    cols = ["S0_random", "S1_lomo", "S3_forward"]
    labs = ["in-distribution (S0)", "new machine (S1)", "next period (S3)"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    dots(ax1, a, cols, [C1, C2, C3], labs, "AUROC (per recording)")
    ax1.axvline(0.5, color=INK2, lw=0.6, ls=":")
    dots(ax2, f, cols, [C1, C2, C3], labs, r"FPR at source threshold $\tau$ (log)", log=True)
    ax2.axvline(0.01, color=INK2, lw=0.6, ls=":")
    ax2.text(0.0105, 1.0, "nominal 1%", color=INK2, fontsize=7, va="bottom",
             transform=ax2.get_xaxis_transform())
    ax1.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3)
    save(fig, "fig1_id_vs_ood")


def fig2():
    s = pd.read_csv(B / "riepilogo_S4.csv").set_index("method")
    s = s.rename(columns={"d_macchina": "machine", "d_tempo": "time"})
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    dots(ax, s, ["machine", "time"], [C2, C3],
         [r"$\Delta$ machine", r"$\Delta$ time"], "AUROC loss vs. in-distribution (S4)")
    ax.axvline(0, color=INK2, lw=0.6)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2)
    save(fig, "fig2_machine_vs_time")


def fig3():
    a = pd.read_csv(B / "riepilogo_adattamento.csv")
    a = a[a.strategy.isin(["none", "a_batch"])]
    au = a.pivot(index="method", columns="strategy", values="auroc")
    fp = a.pivot(index="method", columns="strategy", values="fpr_tau").clip(lower=1e-3)
    labs = ["source statistics", "target-batch standardisation"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    dots(ax1, au, ["none", "a_batch"], [C2, C1], labs, "AUROC (mean over OOD folds, S1–S4)")
    dots(ax2, fp, ["none", "a_batch"], [C2, C1], labs, r"FPR at $\tau$ (log)", log=True)
    ax2.axvline(0.01, color=INK2, lw=0.6, ls=":")
    ax1.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2)
    save(fig, "fig3_adaptation")


if __name__ == "__main__":
    fig0()
    fig1()
    fig2()
    fig3()
    print("figure in", FIG)
