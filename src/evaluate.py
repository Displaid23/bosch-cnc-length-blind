"""Valutazione per fold.

Dato uno score per registrazione (più alto = più anomalo) e un file di split:
- standardizzazione per OP con mediana/MAD dei `val` (fallback: `train`
  dell'OP se < 5 val; poi tutti i val);
- soglia tau = quantile 99% degli z dei val;
- metriche sul test: AUROC (IC bootstrap), AUPRC, prevalenza, TPR@FPR 1%/5%,
  FPR(tau), TPR(tau); controllo di leakage: AUROC della sola durata sullo stesso
  test e Spearman score-durata dentro l'OP tra i good.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

N_BOOT = 2000


def auroc_ci(y, s, seed=0):
    y = np.asarray(y)
    s = np.asarray(s, float)
    if y.min() == y.max():
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    sp = s[rng.choice(pos, (N_BOOT, len(pos)))]
    sn = np.sort(s[rng.choice(neg, (N_BOOT, len(neg)))], axis=1)
    less = np.stack([np.searchsorted(sn[b], sp[b], "left") for b in range(N_BOOT)])
    leq = np.stack([np.searchsorted(sn[b], sp[b], "right") for b in range(N_BOOT)])
    boots = (less + 0.5 * (leq - less)).sum(1) / (len(pos) * len(neg))
    return roc_auc_score(y, s), *np.percentile(boots, [2.5, 97.5])


def tpr_at_fpr(y, s, fpr_target):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_target, fpr, tpr))


def standardize(score: pd.Series, fold: pd.DataFrame) -> pd.Series:
    """fold: righe del fold indicizzate come score, con colonne op, role."""
    z = pd.Series(np.nan, index=score.index)
    val_all = score[fold.role == "val"].dropna()
    for op, idx in fold.groupby("op").groups.items():
        ref = score[(fold.op == op) & (fold.role == "val")].dropna()
        if len(ref) < 5:
            ref = score[(fold.op == op) & (fold.role == "train")].dropna()
        if len(ref) < 5:
            ref = val_all
        med = ref.median()
        mad = 1.4826 * (ref - med).abs().median()
        if not mad > 0:
            mad = ref.std() if ref.std() > 0 else 1.0
        z[idx] = (score[idx] - med) / mad
    return z


def fold_metrics(z: pd.Series, fold: pd.DataFrame, dur: pd.Series, seed=0) -> dict:
    tau = np.quantile(z[fold.role == "val"], 0.99)
    t = fold.role == "test"
    y = (fold.label[t] == "bad").astype(int).values
    s = z[t].values
    good = y == 0
    out = dict(n_test=int(t.sum()), n_bad=int(y.sum()), tau=tau,
               fpr_tau=float((s[good] > tau).mean()) if good.any() else np.nan,
               tpr_tau=float((s[~good] > tau).mean()) if (~good).any() else np.nan)
    if 0 < y.sum() < len(y):
        a, lo, hi = auroc_ci(y, s, seed)
        ap = average_precision_score(y, s)
        prev = y.mean()
        out.update(auroc=a, auroc_lo=lo, auroc_hi=hi, auprc=ap, prevalence=prev,
                   auprc_gain=ap - prev, tpr_fpr1=tpr_at_fpr(y, s, .01),
                   tpr_fpr5=tpr_at_fpr(y, s, .05),
                   auroc_durata_stesso_test=roc_auc_score(y, -dur[t].values))
    # leakage: Spearman score-durata tra i good del test, dentro l'OP, mediato
    rhos = []
    ft = fold[t & (fold.label == "good")]
    for op, g in ft.groupby("op"):
        if len(g) >= 10:
            r = spearmanr(z[g.index], dur[g.index]).statistic
            if np.isfinite(r):
                rhos.append(r)
    out["spearman_score_durata"] = float(np.mean(rhos)) if rhos else np.nan
    return out
