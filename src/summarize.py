"""Riassunto delle metriche.

Legge risultati/baseline/metriche_*.csv e scrive risultati/baseline/riepilogo_*.csv
e risultati/baseline/RIEPILOGO.md.
Uso: .venv/Scripts/python -I src/summarize.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import ROOT  # noqa: E402

IN_CORSO: tuple[str, ...] = ()
B = ROOT / "risultati" / "baseline"
SHIFT = {"S0_random": "ID", "S1_lomo": "macchina (LOMO)", "S2_lopo": "periodo (LOPO)",
         "S3_forward": "futuro (forward)", "S5_tnani": "Tnani Fig.10"}


def load():
    # IN_CORSO: file di run non ancora completi, esclusi finché il run non finisce
    fs = sorted(f for f in B.glob("metriche_*.csv") if not any(k in f.name for k in IN_CORSO))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    if "seed" not in d:
        d["seed"] = 0
    d["seed"] = d.seed.fillna(0)
    # media sui seed (metodi deep) prima di aggregare sui fold
    keys = ["cond", "split", "fold", "cell", "method"]
    d = d.drop_duplicates(keys + ["seed"], keep="last")
    num = d.select_dtypes("number").columns.drop("seed")
    return d.groupby(keys, dropna=False)[list(num)].mean().reset_index()


def md(df, floatfmt=".3f"):
    return df.to_markdown(index=False, floatfmt=floatfmt) if hasattr(df, "to_markdown") else df.to_string()


def main():
    d = load()
    tot = d[d.cell == "tutto"]
    # S3: solo fold aggregati sulle macchine (all_*) per la tabella principale
    main_ = tot[~((tot.split == "S3_forward") & ~tot.fold.str.startswith("all_"))]
    agg = (main_.groupby(["cond", "method", "split"])
           .agg(auroc=("auroc", "mean"), auprc_gain=("auprc_gain", "mean"),
                tpr_fpr1=("tpr_fpr1", "mean"), fpr_tau=("fpr_tau", "mean"),
                auroc_durata=("auroc_durata_stesso_test", "mean"),
                rho_durata=("spearman_score_durata", "mean"), n_fold=("fold", "nunique"))
           .reset_index())
    agg.to_csv(B / "riepilogo_metodo_split.csv", index=False, float_format="%.4f")
    n1 = agg[agg.cond == "N1"]
    piv_auc = n1.pivot(index="method", columns="split", values="auroc")
    piv_fpr = n1.pivot(index="method", columns="split", values="fpr_tau")
    piv_auc = piv_auc.sort_values("S0_random", ascending=False)
    piv_fpr = piv_fpr.loc[piv_auc.index]
    # ID vs OOD
    idood = piv_auc[["S0_random"]].copy()
    for s in ["S1_lomo", "S2_lopo", "S3_forward"]:
        if s in piv_auc:
            idood[f"dAUROC {s}"] = piv_auc["S0_random"] - piv_auc[s]
            idood[f"FPR(tau) {s}"] = piv_fpr[s]
    # S4 scomposizione
    s4 = d[(d.split == "S4_factorial") & (d.cond == "N1") & (d.cell != "tutto")]
    dec = None
    if len(s4):
        p = s4.pivot_table(index=["method", "fold"], columns="cell", values=["auroc", "fpr_tau"])
        rows = []
        for (meth, fold), r in p.iterrows():
            a = r["auroc"]
            f = r["fpr_tau"]
            rows.append(dict(method=meth, fold=fold,
                             auroc_ID=a["ID"], d_macchina=a["ID"] - a["macchina"],
                             d_tempo=a["ID"] - a["tempo"],
                             interazione=(a["ID"] - a["macchina+tempo"]) - (a["ID"] - a["macchina"]) - (a["ID"] - a["tempo"]),
                             fpr_ID=f["ID"], fpr_macchina=f["macchina"], fpr_tempo=f["tempo"],
                             fpr_macchina_tempo=f["macchina+tempo"]))
        dec = pd.DataFrame(rows)
        dec.to_csv(B / "riepilogo_S4_fold.csv", index=False, float_format="%.4f")
        dec = dec.groupby("method").mean(numeric_only=True).sort_values("auroc_ID", ascending=False)
        dec.to_csv(B / "riepilogo_S4.csv", float_format="%.4f")
    # N0 vs N1 su S0 (H2)
    h2 = agg[agg.split == "S0_random"].pivot(index="method", columns="cond", values="auroc")
    if {"N0", "N1"} <= set(h2.columns):
        h2["N0 - N1"] = h2["N0"] - h2["N1"]
        h2 = h2.dropna().sort_values("N0 - N1", ascending=False)
    # FPR per periodo (S2, cella tutto)
    s2 = tot[(tot.split == "S2_lopo") & (tot.cond == "N1")].pivot(index="method", columns="fold", values="fpr_tau")
    s2 = s2.loc[[m for m in piv_auc.index if m in s2.index]]
    with open(B / "RIEPILOGO.md", "w", encoding="utf-8") as fh:
        fh.write("# Riepilogo risultati (generato da src/summarize.py)\n\n")
        fh.write("Media sui fold (S3: solo fold `all_*`), condizione N1, metodi deep mediati sui seed.\n\n")
        fh.write("## AUROC\n\n" + piv_auc.round(3).to_string() + "\n\n")
        fh.write("## FPR alla soglia del sorgente (nominale 0.01)\n\n" + piv_fpr.round(3).to_string() + "\n\n")
        fh.write("## ID contro OOD\n\n" + idood.round(3).to_string() + "\n\n")
        if dec is not None:
            fh.write("## S4: scomposizione macchina x tempo (media su 3 rotazioni)\n\n" + dec.round(3).to_string() + "\n\n")
        fh.write("## H2: AUROC N0 (esposto) contro N1 (cieco), S0\n\n" + h2.round(3).to_string() + "\n\n")
        fh.write("## FPR(tau) per periodo target (S2)\n\n" + s2.round(3).to_string() + "\n")
    print(open(B / "RIEPILOGO.md", encoding="utf-8").read())


if __name__ == "__main__":
    main()
