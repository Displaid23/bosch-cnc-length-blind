"""Test confermativi H2–H5. Score primario: media delle finestre.

Ingressi: risultati/baseline/metriche_*.csv (deep mediati sui seed, §6) e adattamento.csv.
Uscite: risultati/baseline/test_H2.csv … test_H5.csv e risultati/baseline/TEST_FORMALI.md
Uso: .venv/Scripts/python -I src/tests_formali.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import B, load  # noqa: E402

OOD = {"S1_lomo": "macchina", "S2_lopo": "periodo", "S3_forward": "futuro"}
BANALI = ["durata", "RMS", "periodo"]
# fuori dalle famiglie confermative: baseline banali e la ri-implementazione di Lee 2025,
# aggiunti dopo la definizione delle famiglie confermative (USAD, PatchCore, NN-DTW, riferimento supervisionato ERM), riportati a parte
ESCLUSI = BANALI + ["Lee2025", "USAD", "PatchCore", "NN-DTW", "ERM"]
RNG = np.random.default_rng(0)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def rank_biserial(d):
    d = np.asarray(d)[np.asarray(d) != 0]
    r = pd.Series(np.abs(d)).rank().values
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


def boot_mean(d, n=2000):
    d = np.asarray(d)
    m = d[RNG.integers(0, len(d), (n, len(d)))].mean(1)
    return np.quantile(m, [0.025, 0.975])


def primary(d):
    d = d[(d.cell == "tutto") & ~d.method.str.contains(r"q90|\+TN", regex=True)]
    return d[~d.method.str.contains("|".join(ESCLUSI))]


def main_fold(d):  # S3: solo fold all_* (§3.2, tabella principale)
    return d[~((d.split == "S3_forward") & ~d.fold.str.startswith("all_"))]


def h2(d):
    s0 = d[(d.split == "S0_random") & (d.cell == "tutto")]
    meth = sorted(m for m in set(s0[s0.cond == "N0"].method)
                  if "q90" not in m and not any(b in m for b in ESCLUSI))
    rows, all_d = [], []
    for m in meth:
        a = s0[(s0.method == m) & (s0.cond == "N0")].set_index("fold").auroc
        b = s0[(s0.method == m) & (s0.cond == "N1")].set_index("fold").auroc
        diff = (a - b.reindex(a.index)).dropna()
        all_d += list(diff)
        lo, hi = boot_mean(diff)
        rows.append(dict(pipeline=m, n_rip=len(diff), auroc_N0=a.mean(), auroc_N1=b.mean(),
                         diff=diff.mean(), ci_lo=lo, ci_hi=hi,
                         p=wilcoxon(diff, alternative="greater").pvalue))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    lo, hi = boot_mean(all_d)
    t.loc[len(t)] = dict(pipeline="TUTTE (ripetizione x pipeline)", n_rip=len(all_d),
                         diff=np.mean(all_d), ci_lo=lo, ci_hi=hi,
                         p=wilcoxon(all_d, alternative="greater").pvalue)
    return t


def h3(d):
    n1 = main_fold(primary(d[d.cond == "N1"]))
    idv = n1[n1.split == "S0_random"].groupby("method").auroc.mean()
    rows = []
    for s, lab in OOD.items():
        ood = n1[n1.split == s].groupby("method").auroc.mean()
        m = idv.index.intersection(ood.index)
        diff = idv[m] - ood[m]
        rows.append(dict(shift=lab, split=s, n_metodi=len(m), auroc_ID=idv[m].mean(),
                         auroc_OOD=ood[m].mean(), calo_medio=diff.mean(),
                         metodi_in_calo=int((diff > 0).sum()),
                         p=wilcoxon(diff, alternative="greater").pvalue,
                         r_rb=rank_biserial(diff)))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    return t


def h4(d):
    n1 = primary(d[d.cond == "N1"])  # tutti i fold OOD (anche S3 per macchina, §5 H4)
    idv = n1[n1.split == "S0_random"].groupby("method").auroc.mean()
    t = n1[n1.split.isin(OOD)].copy()
    t["n_good"] = (t.n_test - t.n_bad).round().astype(int)
    t["k_fp"] = (t.fpr_tau * t.n_good).round().astype(int)
    t["p"] = [binomtest(k, n, 0.01, alternative="greater").pvalue
              for k, n in zip(t.k_fp, t.n_good)]
    t["p_holm"] = holm(t.p)
    t["rapporto_fpr"] = t.fpr_tau / 0.01
    t["auroc_ID"] = t.method.map(idv)
    t["calo_rel"] = (t.auroc_ID - t.auroc) / (t.auroc_ID - 0.5)
    t["fpr_ge3"] = t.fpr_tau >= 0.03
    t["sostiene"] = t.fpr_ge3 & (t.calo_rel < 0.25)
    return t[["split", "fold", "method", "n_good", "n_bad", "fpr_tau", "rapporto_fpr", "p",
              "p_holm", "auroc", "auroc_ID", "calo_rel", "fpr_ge3", "sostiene"]]


def h5(a):
    a = a[(a.cond == "N1") & a.split.isin(OOD) & (a.cell == "tutto")
          & a.strategy.isin(["none", "a_batch", "a_clean", "a_c4"])
          & ~a.method.str.contains("|".join(ESCLUSI)) & ~a.method.str.contains("+TN", regex=False)]
    a = a.groupby(["split", "fold", "method", "strategy"])[
        ["fpr_tau", "auroc", "n_good"]].mean().reset_index()   # media sui seed
    w = a.pivot_table(index=["split", "fold", "method"], columns="strategy",
                      values=["fpr_tau", "auroc", "n_good"])
    w = w[w[("n_good", "none")] >= 30]
    rows = []
    for m, g in w.groupby(level="method"):
        e0 = (g[("fpr_tau", "none")] - 0.01).abs()
        ea = (g[("fpr_tau", "a_batch")] - 0.01).abs()
        ec = (g[("fpr_tau", "a_clean")] - 0.01).abs()
        e4 = (g[("fpr_tau", "a_c4")] - 0.01).abs()
        dauc = (g[("auroc", "a_batch")] - g[("auroc", "none")]).dropna()
        lo, hi = boot_mean(dauc)
        rows.append(dict(method=m, n_domini=len(g), err_fpr_none=e0.mean(), err_fpr_abatch=ea.mean(),
                         err_fpr_aclean=ec.mean(), err_fpr_ac4=e4.mean(),
                         p=wilcoxon(e0 - ea, alternative="greater").pvalue,
                         n_auc=len(dauc), d_auroc=dauc.mean(), d_auroc_lo=lo, d_auroc_hi=hi,
                         auroc_noninf=lo > -0.02))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    t["sostenuta"] = (t.p_holm < 0.05) & t.auroc_noninf
    return t


def from_adapt(a):
    """Righe 'none' di adattamento*.csv nel formato delle metriche (sensibilità §7.2)."""
    a = a[(a.strategy == "none") & (a.cond == "N1")]
    a = (a.groupby(["split", "fold", "cell", "method"])[["auroc", "fpr_tau", "n_good", "n_bad"]]
         .mean().reset_index())
    a["cond"] = "N1"
    a["n_test"] = a.n_good + a.n_bad
    return a


def sensitivity(f):
    a = pd.read_csv(B / "adattamento_senza_Feb_2019.csv")
    write_sensitivity(f, a, "§7.2 — senza Feb_2019 (escluso dal test, modelli non riaddestrati)")


def write_sensitivity(f, a, titolo):
    """H3-H5 sulle righe di un adattamento*.csv con parte del test esclusa."""
    t3, t4, t5 = h3(from_adapt(a)), h4(from_adapt(a)), h5(a)
    v = t4.dropna(subset=["auroc"])
    f.write(f"## Sensibilità {titolo}\n\n")
    f.write("H3:\n\n" + t3.to_markdown(index=False, floatfmt=".3g") + "\n\n")
    f.write(f"H4: coppie con AUROC {len(v)}; FPR ≥ 3% e calo < 25%: {v.sostiene.mean():.1%}; "
            f"FPR ≥ 3%: {v.fpr_ge3.mean():.1%}; binomiali significative (Holm): "
            f"{(t4.p_holm < 0.05).mean():.1%} di {len(t4)}.\n\n")
    f.write("H5:\n\n" + t5[["method", "n_domini", "err_fpr_none", "err_fpr_abatch", "p_holm",
                             "d_auroc", "d_auroc_lo", "sostenuta"]]
            .to_markdown(index=False, floatfmt=".3g") + "\n")


def main():
    d = load()
    t2, t3, t4, t5 = h2(d), h3(d), h4(d), h5(pd.read_csv(B / "adattamento.csv"))
    for n, t in zip(["H2", "H3", "H4", "H5"], [t2, t3, t4, t5]):
        t.to_csv(B / f"test_{n}.csv", index=False, float_format="%.4g")
    seeds = pd.concat([pd.read_csv(f) for f in B.glob("metriche_deep*.csv")]).seed.nunique()
    s4 = t4.groupby("split").agg(celle=("fold", "size"), fpr_medio=("fpr_tau", "mean"),
                                 sign_holm=("p_holm", lambda p: int((p < 0.05).sum())),
                                 fpr_ge3=("fpr_ge3", "mean"), sostiene=("sostiene", "mean"))
    v = t4.dropna(subset=["auroc"])
    with open(B / "TEST_FORMALI.md", "w", encoding="utf-8") as f:
        f.write("# Test confermativi H2–H5 (generato da src/tests_formali.py)\n\n")
        f.write(f"Score primario (media finestre), N1, deep mediati su {seeds} seed. α = 0,05, Holm per famiglia.\n\n")
        f.write("## H2 — N0 (esposto) − N1 (cieco), AUROC su S0\n\n" + t2.to_markdown(index=False, floatfmt=".3g") + "\n\n")
        f.write("## H3 — AUROC ID (S0) > OOD, Wilcoxon sui metodi\n\n" + t3.to_markdown(index=False, floatfmt=".3g") + "\n\n")
        f.write("## H4 — FPR(τ) > 1% nei fold OOD (binomiale) e calo relativo di AUROC\n\n"
                + s4.reset_index().to_markdown(index=False, floatfmt=".3g") + "\n\n"
                + f"Coppie metodo × fold con AUROC definita: {len(v)}; con FPR ≥ 3% e calo relativo < 25%: "
                  f"{v.sostiene.mean():.1%} (criterio: maggioranza). FPR ≥ 3%: {v.fpr_ge3.mean():.1%}; "
                  f"calo relativo < 25%: {(v.calo_rel < 0.25).mean():.1%}.\n\n")
        f.write("## H5 — a_batch contro none sui domini target (≥ 30 good)\n\n" + t5.to_markdown(index=False, floatfmt=".3g") + "\n\n")
        f.write("Contaminazione del lotto target: err_fpr_aclean = soli good (0%); "
                "err_fpr_ac4 = 4% di NOK; a_batch = prevalenza naturale.\n\n")
        if (B / "adattamento_senza_Feb_2019.csv").exists():
            sensitivity(f)
    sys.stdout.reconfigure(encoding="utf-8")
    print(open(B / "TEST_FORMALI.md", encoding="utf-8").read())


if __name__ == "__main__":
    main()
