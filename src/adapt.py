"""C3: soglia e falsi allarmi sotto shift, adattamento senza etichette di NOK.

Lavora sugli score grezzi salvati (risultati/cache/scores_*.csv*), senza rifare fit.
Strategie (C3):
  none    z per OP con mediana/MAD dei `val` del sorgente (protocollo principale)
  a_batch z per OP con mediana/MAD del lotto di test del target, NON etichettato
          (contiene i NOK alla prevalenza naturale); dominio = fold (S4: cella)
  a_clean come a_batch ma con i soli good del target (contaminazione 0%,
          controllo di R8: è un oracolo, non usabile in esercizio)
  a_c4    come a_batch con contaminazione fissata al 4% (§5 H5): tutti i good del
          lotto + NOK estratti (con reimmissione) in numero 0,04/0,96 x n_good
  k{1,3,5,10}  k registrazioni good del target (5 estrazioni): si sottrae la
          mediana dei loro z (spostamento globale); i k shot escono dalla valutazione
Soglia: tau = q99 degli z dei `val` del sorgente, sempre fissata sul sorgente.

S0_random è incluso solo come riferimento ID (strategia none) per i test formali.
--escludi-periodo P: le registrazioni del periodo P escono dal test (sensibilità §7.2;
i modelli NON sono riaddestrati). Uscita: adattamento_senza_<P>.csv
Uscita: risultati/baseline/adattamento.csv
Uso: .venv/Scripts/python -I src/adapt.py [--escludi-periodo Feb_2019 | --solo-riepilogo]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import standardize  # noqa: E402
from loader import ROOT  # noqa: E402

IN_CORSO: tuple[str, ...] = ()
AGGIUNTI = ("deep2", "dtw", "erm")
CACHE = ROOT / "risultati" / "cache"
OUT = ROOT / "risultati" / "baseline"
OOD = ["S1_lomo", "S2_lopo", "S3_forward", "S4_factorial"]


def robust(v):
    v = v.dropna()
    med = v.median()
    mad = 1.4826 * (v - med).abs().median()
    return med, (mad if mad > 0 else (v.std() if v.std() > 0 else 1.0))


def metrics(z, y, tau):
    good = y == 0
    out = dict(fpr_tau=float((z[good] > tau).mean()) if good.any() else np.nan,
               tpr_tau=float((z[~good] > tau).mean()) if (~good).any() else np.nan,
               n_good=int(good.sum()), n_bad=int((~good).sum()))
    out["auroc"] = roc_auc_score(y, z) if 0 < y.sum() < len(y) else np.nan
    return out


def main(escludi=None, escludi_rec=None, nome=None):
    """escludi: periodo da togliere dal test; escludi_rec: insieme di rec_row da togliere
    dal test (sensibilità §7.4), con uscita adattamento_senza_<nome>.csv."""
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    # IN_CORSO: file di run non ancora completi, esclusi finché il run non finisce
    files = sorted(f for f in CACHE.glob("scores_*.csv*") if not any(k in f.name for k in IN_CORSO))
    # metodi aggiunti dopo (USAD/PatchCore, NN-DTW, ERM) in coda e in ordine di aggiunta: il
    # generatore casuale condiviso dei k-shot consuma gli stessi numeri per i metodi già
    # presenti, che restano identici
    files.sort(key=lambda f: next((i + 1 for i, k in enumerate(AGGIUNTI) if k in f.name), 0))
    sc = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "seed" not in sc:
        sc["seed"] = 0
    sc["seed"] = sc.seed.fillna(0)
    # run deep interrotti e ripresi possono aver scritto due volte lo stesso fold
    sc = sc.drop_duplicates(["cond", "split", "fold", "method", "seed", "rec_row"], keep="last")
    sc = sc[sc.split.isin(OOD + ["S0_random"]) & ~sc.method.str.contains("q90|durata|periodo", regex=True)]
    splits = {s: pd.read_csv(ROOT / "splits" / f"{s}.csv") for s in OOD + ["S0_random"]}
    row_of = pd.Series(inv.index, index=inv.rec_id)
    rows = []
    rng = np.random.default_rng(0)
    for (split, fold_id, method, seed, cond), g in sc.groupby(
            ["split", "fold", "method", "seed", "cond"], sort=False):
        fold = splits[split]
        fold = fold[fold.fold == fold_id]
        fold = fold.set_index(fold.rec_id.map(row_of).values).sort_index()
        s = g.set_index("rec_row").score.reindex(fold.index)
        z0 = standardize(s, fold)
        tau = np.quantile(z0[fold.role == "val"].dropna(), 0.99)
        if escludi:
            fold.loc[(fold.role == "test") & (fold.period == escludi), "role"] = "escluso"
        if escludi_rec:
            fold.loc[(fold.role == "test") & fold.index.isin(list(escludi_rec)), "role"] = "escluso"
        doms = (fold.cell if split == "S4_factorial" else pd.Series("tutto", index=fold.index))
        for dom in doms[fold.role == "test"].unique():
            t = (fold.role == "test") & (doms == dom)
            y = (fold.label[t] == "bad").astype(int).values
            base = dict(split=split, fold=fold_id, cell=dom, method=method, seed=seed, cond=cond)
            rows.append(dict(base, strategy="none", **metrics(z0[t].values, y, tau)))
            if split == "S0_random":
                continue
            good_t, bad_t = t & (fold.label == "good"), t & (fold.label == "bad")
            for strat, mask in [("a_batch", t), ("a_clean", good_t), ("a_c4", good_t)]:
                za = pd.Series(np.nan, index=fold.index)
                for op in fold.op[t].unique():
                    o = t & (fold.op == op)
                    ref = s[mask & (fold.op == op)]
                    if ref.notna().sum() < 5:
                        ref = s[mask]  # fallback: tutto il lotto target
                    if strat == "a_c4" and bad_t.any():  # NOK della stessa OP se ce ne sono
                        pool = np.flatnonzero((bad_t & (fold.op == op)).values)
                        pool = pool if len(pool) else np.flatnonzero(bad_t.values)
                        n_c = int(round(0.04 / 0.96 * ref.notna().sum()))
                        ref = pd.concat([ref, s.iloc[rng.choice(pool, n_c)]])
                    med, mad = robust(ref)
                    za[o] = (s[o] - med) / mad
                rows.append(dict(base, strategy=strat, **metrics(za[t].values, y, tau)))
            goods = np.flatnonzero((t & (fold.label == "good")).values)
            for k in (1, 3, 5, 10):
                if len(goods) <= k + 5:
                    continue
                for draw in range(5):
                    shot = fold.index[rng.choice(goods, k, replace=False)]
                    zk = z0 - np.median(z0[shot])
                    ev = t & ~fold.index.isin(shot)
                    yk = (fold.label[ev] == "bad").astype(int).values
                    rows.append(dict(base, strategy=f"k{k}", draw=draw,
                                     **metrics(zk[ev].values, yk, tau)))
    out = pd.DataFrame(rows)
    nome = nome or escludi
    name = f"adattamento_senza_{nome}.csv" if nome else "adattamento.csv"
    out.to_csv(OUT / name, index=False, float_format="%.4f")
    if nome:
        return
    riepilogo(out)


def riepilogo(out):
    """Media su draw/seed, poi su fold e celle fuori distribuzione: solo N1 (il
    protocollo principale; le righe N0 servono ad altro) e senza la cella ID di S4."""
    key = ["split", "fold", "cell", "method", "strategy"]
    m = out[(out.split != "S0_random") & (out.cond == "N1") & (out.cell != "ID")]
    m = m.groupby(key)[["auroc", "fpr_tau", "tpr_tau"]].mean().reset_index()
    m["fpr_err"] = (m.fpr_tau - 0.01).abs()
    summ = m.groupby(["method", "strategy"])[["auroc", "fpr_tau", "fpr_err", "tpr_tau"]].mean()
    summ.to_csv(OUT / "riepilogo_adattamento.csv", float_format="%.4f")
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--escludi-periodo", default=None)
    ap.add_argument("--solo-riepilogo", action="store_true",
                    help="rifà solo riepilogo_adattamento.csv da adattamento.csv")
    args = ap.parse_args()
    if args.solo_riepilogo:
        riepilogo(pd.read_csv(OUT / "adattamento.csv"))
    else:
        main(args.escludi_periodo)
