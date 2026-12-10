"""Tabelle LaTeX dei risultati per il paper (paper/latex/tab_*.tex).

Legge i riepiloghi in risultati/baseline/ (summarize.py, adapt.py).
Uso: .venv/Scripts/python -I -X utf8 src/paper_tables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import ROOT  # noqa: E402

B = ROOT / "risultati" / "baseline"
OUT = ROOT / "paper" / "latex"
NAME = {"durata (scorciatoia)": "Duration (shortcut)", "RMS (banale)": "RMS (trivial)",
        "LOF [VMD]": "LOF [VMD]", "kNN [VMD]": "kNN [VMD]"}
MAIN = ["durata (scorciatoia)", "RMS (banale)", "IF", "OCSVM", "LOF", "kNN", "Mahalanobis",
        "PCA", "LOF [VMD]", "kNN [VMD]", "CAE1D", "DeepSVDD", "GANomaly"]
SPL = ["S0_random", "S1_lomo", "S2_lopo", "S3_forward", "S4_factorial", "S5_tnani"]


def f3(x):
    return "--" if pd.isna(x) else f"{x:.3f}".replace("0.", ".", 1) if x >= 0 else f"$-${abs(x):.3f}".replace("0.", ".", 1)


def pct(x):
    return "--" if pd.isna(x) else f"{100 * x:.1f}"


def write(name, s):
    (OUT / name).write_text(s, encoding="utf-8")


def tab_main():
    r = pd.read_csv(B / "riepilogo_metodo_split.csv")
    r = r[r.cond == "N1"]
    a = r.pivot_table(index="method", columns="split", values="auroc")
    f = r.pivot_table(index="method", columns="split", values="fpr_tau")
    rows = []
    for m in MAIN:
        if m == "IF" or m == "CAE1D":
            rows.append(r"\hline")
        rows.append(" & ".join([NAME.get(m, m)] + [f3(a.loc[m, s]) for s in SPL]
                               + [pct(f.loc[m, s]) for s in SPL[:5]]) + r" \\")
    write("tab_main.tex", r"""\begin{table*}[t]
\centering
\caption{Length-blind (N1) results per split: AUROC per recording and false-positive rate (\%) at the source threshold $\tau$ (nominal 1\%). Mean over folds (S3: pooled-machine folds); deep models averaged over five seeds. S0 is in-distribution; S1 new machine; S2 held-out period; S3 next period; S4 pooled test set of the four factorial cells (in-distribution and shifted together; cells in Table~\ref{tab:s4}); S5 approximation of the splits suggested by \protect\citeA{tnani2022smart}. IF: isolation forest. Classical detectors use N1 features unless marked [VMD]; all 21 detectors of the main family are in Table~\ref{tab:full}.}
\label{tab:main}
\small
\begin{tabular}{l rrrrrr rrrrr}
\hline\hline
 & \multicolumn{6}{c}{AUROC} & \multicolumn{5}{c}{FPR($\tau$) [\%]} \\
Method & S0 & S1 & S2 & S3 & S4 & S5 & S0 & S1 & S2 & S3 & S4 \\
\hline
""" + "\n".join(rows) + r"""
\hline\hline
\end{tabular}
\end{table*}
""")


def tab_s4():
    s = pd.read_csv(B / "riepilogo_S4.csv").set_index("method")
    ms = MAIN[1:]
    rows = []
    for m in ms:
        x = s.loc[m]
        rows.append(" & ".join([NAME.get(m, m), f3(x.auroc_ID), f3(x.d_macchina), f3(x.d_tempo),
                                f3(x.interazione), pct(x.fpr_ID), pct(x.fpr_tempo),
                                pct(x.fpr_macchina), pct(x.fpr_macchina_tempo)]) + r" \\")
    # anomalie per cella e semiampiezza media dell'IC al 95% dell'AUROC (classici N1)
    mc = pd.read_csv(B / "metriche_classici_N1.csv")
    mc = mc[(mc.split == "S4_factorial")
            & mc.method.isin(["IF", "OCSVM", "LOF", "kNN", "Mahalanobis", "PCA"])]
    celle = ["ID", "tempo", "macchina", "macchina+tempo"]
    nb = mc[mc.method == "LOF"].pivot_table(index="fold", columns="cell", values="n_bad",
                                            aggfunc="first")
    hw = ((mc.auroc_hi - mc.auroc_lo) / 2).groupby(mc.cell).mean()
    cnt = " & ".join(["Anomalies (M01/M02/M03)", "", "", "", ""]
                     + ["/".join(str(int(v)) for v in nb[c]) for c in celle]) + r" \\"
    hws = ", ".join(f"{lab} {hw[c]:.2f}" for lab, c in zip(["ID", "T", "M", "M+T"], celle))
    write("tab_s4.tex", r"""\begin{table*}[t]
\centering
\caption{Factorial machine $\times$ time design (S4), mean over the three held-out machines. $\Delta_\mathrm{M}$ and $\Delta_\mathrm{T}$ are the AUROC losses with respect to the in-distribution cell; the interaction is $\mathrm{AUROC_{ID}}-\mathrm{AUROC_{M+T}}-\Delta_\mathrm{M}-\Delta_\mathrm{T}$. Right: FPR($\tau$) in \% per cell. The last row gives the anomalous test recordings per cell when M01, M02 or M03 is held out; the mean half-width of the 95\% bootstrap CI of the AUROC of the classical detectors per cell is """ + hws + r""", so differences of about 0.1 in a single cell are within noise.}
\label{tab:s4}
\small
\begin{tabular}{l rrrr rrrr}
\hline\hline
Method & AUROC$_\mathrm{ID}$ & $\Delta_\mathrm{M}$ & $\Delta_\mathrm{T}$ & Interaction & ID & T & M & M+T \\
\hline
""" + "\n".join(rows) + r"""
\hline
""" + cnt + r"""
\hline\hline
\end{tabular}
\end{table*}
""")


def tab_adapt():
    a = pd.read_csv(B / "riepilogo_adattamento.csv")
    p = a.pivot_table(index="method", columns="strategy", values=["auroc", "fpr_tau", "tpr_tau"])
    ms = MAIN[1:]
    st = ["none", "k5", "a_batch", "a_clean"]
    rows = []
    for m in ms:
        rows.append(" & ".join([NAME.get(m, m)] + [f3(p.loc[m, ("auroc", s)]) for s in st]
                               + [pct(p.loc[m, ("fpr_tau", s)]) for s in st]
                               + [pct(p.loc[m, ("tpr_tau", s)]) for s in ["none", "a_batch"]]) + r" \\")
    write("tab_adapt.tex", r"""\begin{table*}[t]
\centering
\caption{Label-free score adaptation under N1, mean over the out-of-distribution folds of S1--S3 (S3: all 18 folds) and the three out-of-distribution cells of S4. none: source statistics; $k$=5: global shift of the scores estimated from five target normal recordings (five draws; the shots are removed from evaluation); a\_batch: per-OP robust standardisation on the unlabelled target test batch (natural contamination); a\_clean: same on target normals only (oracle). FPR and TPR at the source threshold $\tau$ in \%.}
\label{tab:adapt}
\small
\begin{tabular}{l rrrr rrrr rr}
\hline\hline
 & \multicolumn{4}{c}{AUROC} & \multicolumn{4}{c}{FPR($\tau$) [\%]} & \multicolumn{2}{c}{TPR($\tau$) [\%]} \\
Method & none & $k$=5 & a\_batch & a\_clean & none & $k$=5 & a\_batch & a\_clean & none & a\_batch \\
\hline
""" + "\n".join(rows) + r"""
\hline\hline
\end{tabular}
\end{table*}
""")


FULL = ["IF", "OCSVM", "LOF", "kNN", "Mahalanobis", "PCA"]


def tab_full():
    r = pd.read_csv(B / "riepilogo_metodo_split.csv")
    r = r[r.cond == "N1"]
    a = r.pivot_table(index="method", columns="split", values="auroc")
    f = r.pivot_table(index="method", columns="split", values="fpr_tau")
    g = r.pivot_table(index="method", columns="split", values="auprc_gain")
    rows = []
    for fs in ["", " [VMD]", " [N1+VMD]"]:
        rows.append(r"\hline")
        for m0 in FULL:
            m = m0 + fs
            rows.append(" & ".join([m] + [f3(a.loc[m, s]) for s in SPL] + [pct(f.loc[m, s]) for s in SPL[:5]]
                                   + [f3(g.loc[m, s]) for s in SPL[:4]]) + r" \\")
    rows.append(r"\hline")
    for m in ["CAE1D", "DeepSVDD", "GANomaly", "RMS (banale)"]:
        rows.append(" & ".join([NAME.get(m, m)] + [f3(a.loc[m, s]) for s in SPL] + [pct(f.loc[m, s]) for s in SPL[:5]]
                               + [f3(g.loc[m, s]) for s in SPL[:4]]) + r" \\")
    write("tab_full.tex", r"""\begin{table*}[t]
\centering
\caption{All 21 detectors of the main family and the RMS baseline under N1 (same aggregation as Table~\ref{tab:main}): AUROC, FPR($\tau$) in \% and AUPRC gain over prevalence. Feature sets: N1 (none), [VMD], [N1+VMD].}
\label{tab:full}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{l rrrrrr rrrrr rrrr}
\hline\hline
 & \multicolumn{6}{c}{AUROC} & \multicolumn{5}{c}{FPR($\tau$) [\%]} & \multicolumn{4}{c}{AUPRC gain} \\
Method & S0 & S1 & S2 & S3 & S4 & S5 & S0 & S1 & S2 & S3 & S4 & S0 & S1 & S2 & S3 \\
""" + "\n".join(rows) + r"""
\hline\hline
\end{tabular}
\end{table*}
""")


def tab_obr():
    """Detector spettrale con covarianza entro unità (risultati/obr, run_obr.py)."""
    m = pd.read_csv(ROOT / "risultati" / "obr" / "metriche.csv")
    m = m[m.cell != "ID"]
    # S0 (in distribuzione) senza adattamento, come nel resto del paper; gli split con
    # shift con a_batch
    m = m[((m.split == "S0_random") & (m.strategy == "none"))
          | ((m.split != "S0_random") & (m.strategy == "a_batch"))]
    g = m.groupby(["method", "split"])[["auroc", "fpr_tau", "tpr_tau"]].mean()
    held = ["S1_lomo", "S4_factorial", "S5_tnani"]
    lab = [("OBR l=0.5", "SWC"), ("OBR-Hz l=0.5", "\quad Hz bands, nominal speed"),
           ("OBR-pooled l=0.5", "\quad pooled covariance"),
           ("OBR-spec", "\quad spectral component only"), ("RMS (banale)", "RMS (trivial)")]
    rows = []
    for k, name in lab:
        a = [f3(g.loc[(k, sp), "auroc"]) for sp in ["S0_random"] + held + ["S2_lopo", "S3_forward"]]
        h = g.loc[k].loc[held]
        rows.append(" & ".join([name] + a + [f3(h.auroc.mean()), pct(h.fpr_tau.mean()),
                                             pct(h.tpr_tau.mean())]) + r" \\")
    write("tab_obr.tex", r"""\begin{table*}[t]
\centering
\caption{Spectral-shape detector with within-unit covariance (SWC) and its ablations: AUROC per split (S0 without adaptation, the other splits with a\_batch; S4: mean of the three out-of-distribution cells). S2 and S3 were used for development and are shown for reference only. Right: mean over the held-out splits S1, S4 and S5 of AUROC, FPR($\tau$) and TPR($\tau$) in \%.}
\label{tab:obr}
\small
\begin{tabular}{l r rrr rr rrr}
\hline\hline
 & ID & \multicolumn{3}{c}{Held out} & \multicolumn{2}{c}{Development} & \multicolumn{3}{c}{Mean S1, S4, S5} \\
Method & S0 & S1 & S4 & S5 & S2 & S3 & AUROC & FPR & TPR \\
\hline
""" + "\n".join(rows) + r"""
\hline\hline
\end{tabular}
\end{table*}
""")


if __name__ == "__main__":
    tab_main()
    tab_s4()
    tab_adapt()
    tab_full()
    tab_obr()
    print("ok")
