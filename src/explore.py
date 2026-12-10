"""Analisi esplorative E1.

Sempre semi-supervisionato: fit sui soli good `train`; nel target al più il lotto
di test NON etichettato (strategia a_batch). Sviluppo solo su S2 e S3; S1/S4
sono valutati solo dopo aver fissato la configurazione finale (--confirm).

Passi:
  1. score per registrazione per ogni (rappresentazione, detector, per_op)
     su ogni fold -> cache risultati/cache/explore_<split>.pkl
  2. valutazione di configurazioni singole e di ensemble, strategie none/a_batch
Uso:
  .venv/Scripts/python -I src/explore.py scores --splits S2_lopo S3_forward
  .venv/Scripts/python -I src/explore.py eval --splits S2_lopo S3_forward
"""
from __future__ import annotations

import argparse
import itertools
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import standardize  # noqa: E402
from loader import ROOT  # noqa: E402
from run_classic import DETECTORS, load_feats  # noqa: E402

CACHE = ROOT / "risultati" / "cache"
OUT = ROOT / "risultati" / "esplorative"
DEV = ["S2_lopo", "S3_forward"]
CONF = ["S1_lomo", "S4_factorial"]
REPRS = ["N1", "VMD", "N1+VMD"]
DETS = ["IF", "OCSVM", "LOF", "kNN", "Mahalanobis", "PCA"]


def inv_rows():
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    return inv, pd.Series(inv.index, index=inv.rec_id)


def prep_fold(sp, fold_id, row_of):
    f = sp[sp.fold == fold_id]
    f = f.set_index(f.rec_id.map(row_of).values).sort_index()
    f.loc[f.role.isin(["train", "val"]) & (f.label == "bad"), "role"] = "unused"
    return f


def score_fold(X, rec_row, op_w, fold, det, per_op):
    role_w = fold.role.reindex(rec_row).values
    # standardizzazione feature per OP sui train (come run_classic)
    Xs = np.empty_like(X)
    for op in np.unique(op_w):
        m = op_w == op
        ref = X[m & (role_w == "train")]
        if len(ref) < 10:
            ref = X[role_w == "train"]
        Xs[m] = (X[m] - ref.mean(0)) / (ref.std(0) + 1e-6)
    used = np.isin(role_w, ["train", "val", "test"])
    sw = np.full(len(X), np.nan)
    if per_op:
        for op in np.unique(op_w):
            m = used & (op_w == op)
            if not m.any():  # OP assente dal fold (es. M03 non ha OP14)
                continue
            tr = (op_w == op) & (role_w == "train")
            if tr.sum() < 30:
                tr = role_w == "train"  # fallback globale se l'OP ha poche finestre
            f = DETECTORS[det](Xs[tr])
            sw[m] = f(Xs[m])
    else:
        f = DETECTORS[det](Xs[role_w == "train"])
        sw[used] = f(Xs[used])
    df = pd.DataFrame({"r": rec_row, "s": sw}).dropna()
    return df.groupby("r").s.mean()


def score_pos(X, rec_row, win_idx, op_w, fold, width=0, k=5):
    """kNN posizionale: ogni finestra (OP, posizione j nel crop centrato) è
    confrontata con le finestre train della stessa OP in posizione j±width."""
    from sklearn.neighbors import NearestNeighbors
    role_w = fold.role.reindex(rec_row).values
    Xs = np.empty_like(X)
    for op in np.unique(op_w):
        m = op_w == op
        ref = X[m & (role_w == "train")]
        if len(ref) < 10:
            ref = X[role_w == "train"]
        Xs[m] = (X[m] - ref.mean(0)) / (ref.std(0) + 1e-6)
    used = np.isin(role_w, ["train", "val", "test"])
    sw = np.full(len(X), np.nan)
    for op in np.unique(op_w):
        for j in np.unique(win_idx[op_w == op]):
            tr = (op_w == op) & (role_w == "train") & (np.abs(win_idx - j) <= width)
            if tr.sum() < k + 1:
                tr = (op_w == op) & (role_w == "train")
            if tr.sum() < k + 1:
                continue
            nn_ = NearestNeighbors(n_neighbors=k).fit(Xs[tr])
            m = used & (op_w == op) & (win_idx == j)
            if m.any():
                sw[m] = nn_.kneighbors(Xs[m])[0].mean(1)
    df = pd.DataFrame({"r": rec_row, "s": sw}).dropna()
    return df.groupby("r").s.mean()


def cmd_pos(splits):
    inv, row_of = inv_rows()
    win_idx = np.load(CACHE / "feat_N1.npz")["win_idx"]
    feats = {r: load_feats(r) for r in REPRS}
    for split in splits:
        path = CACHE / f"explore_pos_{split}.pkl"
        store = pickle.load(open(path, "rb")) if path.exists() else {}
        sp = pd.read_csv(ROOT / "splits" / f"{split}.csv")
        for fold_id in sp.fold.unique():
            fold = prep_fold(sp, fold_id, row_of)
            if not (fold.role == "test").any() or not (fold.role == "train").any():
                continue
            t0 = time.time()
            for rep in REPRS:
                X, rr, _ = feats[rep]
                for w in (0, 1):
                    key = (fold_id, rep, f"kNNpos{w}", False)
                    if key not in store:
                        store[key] = score_pos(X, rr, win_idx, inv.op.values[rr], fold, width=w)
            pickle.dump(store, open(path, "wb"))
            print(f"pos {split} {fold_id}: {time.time() - t0:.0f}s", flush=True)


def cmd_rms(splits):
    """Solo il membro RMS (economico), per gli split di conferma."""
    inv, row_of = inv_rows()
    X, rr, names = load_feats("N1")
    cols = [i for i, n in enumerate(names) if n.endswith("log_std")]
    rms = pd.DataFrame({"r": rr, "s": X[:, cols].mean(1)}).groupby("r").s.mean()
    for split in splits:
        sp = pd.read_csv(ROOT / "splits" / f"{split}.csv")
        store = {(f, "N1", "RMS", False): rms for f in sp.fold.unique()}
        pickle.dump(store, open(CACHE / f"explore_rms_{split}.pkl", "wb"))


def cmd_scores(splits):
    inv, row_of = inv_rows()
    feats = {r: load_feats(r) for r in REPRS}
    for split in splits:
        path = CACHE / f"explore_{split}.pkl"
        store = pickle.load(open(path, "rb")) if path.exists() else {}
        sp = pd.read_csv(ROOT / "splits" / f"{split}.csv")
        for fold_id in sp.fold.unique():
            fold = prep_fold(sp, fold_id, row_of)
            if not (fold.role == "test").any() or not (fold.role == "train").any():
                continue
            t0 = time.time()
            for rep, det, per_op in itertools.product(REPRS, DETS, [False, True]):
                key = (fold_id, rep, det, per_op)
                if key in store:
                    continue
                X, rr, _ = feats[rep]
                store[key] = score_fold(X, rr, inv.op.values[rr], fold, det, per_op)
            # RMS banale (rappresentazione N1, media log_std)
            X, rr, names = feats["N1"]
            cols = [i for i, n in enumerate(names) if n.endswith("log_std")]
            store[(fold_id, "N1", "RMS", False)] = pd.DataFrame(
                {"r": rr, "s": X[:, cols].mean(1)}).groupby("r").s.mean()
            pickle.dump(store, open(path, "wb"))
            print(f"{split} {fold_id}: {time.time() - t0:.0f}s", flush=True)


# ---------------- valutazione ----------------
def zscores(s, fold, strategy, domains):
    """z per OP: none = mediana/MAD dei val del sorgente; a_batch = per OP x
    dominio sul lotto di test non etichettato (val/train restano sul sorgente)."""
    z = standardize(s, fold)
    if strategy == "a_batch":
        t = fold.role == "test"
        for dom in domains[t].unique():
            td = t & (domains == dom)
            for op in fold.op[td].unique():
                o = td & (fold.op == op)
                ref = s[o].dropna()
                if len(ref) < 5:
                    ref = s[td].dropna()
                med = ref.median()
                mad = 1.4826 * (ref - med).abs().median()
                mad = mad if mad > 0 else (ref.std() if ref.std() > 0 else 1.0)
                z[o] = (s[o] - med) / mad
    return z


def metrics(z, fold, mask):
    tau = np.quantile(z[fold.role == "val"].dropna(), 0.99)
    y = (fold.label[mask] == "bad").astype(int).values
    v = z[mask].values
    ok = np.isfinite(v)  # configurazioni che non danno score a qualche registrazione
    n_nan = int((~ok).sum())
    y, v = y[ok], v[ok]
    g = y == 0
    out = dict(n_bad=int(y.sum()), n_good=int(g.sum()), n_nan=n_nan,
               fpr_tau=float((v[g] > tau).mean()) if g.any() else np.nan,
               tpr_tau=float((v[~g] > tau).mean()) if (~g).any() else np.nan)
    if 0 < y.sum() < len(y):
        out["auroc"] = roc_auc_score(y, v)
        out["auprc_gain"] = average_precision_score(y, v) - y.mean()
    return out


def evaluate_split(split, configs, strategies=("none", "a_batch")):
    inv, row_of = inv_rows()
    sp = pd.read_csv(ROOT / "splits" / f"{split}.csv")
    store = {}
    for f in CACHE.glob(f"explore*_{split}.pkl"):  # explore_, explore_deep_, explore_pos_
        store.update(pickle.load(open(f, "rb")))
    if configs is None:
        configs = {f"{d}|{r}|{'perOP' if p else 'glob'}": [(r, d, p)]
                   for (_, r, d, p) in store}
    rows = []
    for fold_id in sp.fold.unique():
        if (fold_id, "N1", "RMS", False) not in store:
            continue
        fold = prep_fold(sp, fold_id, row_of)
        domains = fold.cell if "cell" in fold and split == "S4_factorial" else pd.Series("tutto", index=fold.index)
        for name, members in configs.items():
            if any((fold_id, *m) not in store for m in members):
                continue
            for strat in strategies:
                zs = [zscores(store[(fold_id, *m)].reindex(fold.index), fold, strat, domains)
                      for m in members]
                z = sum(zs) / len(zs)
                cells = domains[fold.role == "test"].unique()
                for c in (["tutto"] + list(cells) if split == "S4_factorial" else ["tutto"]):
                    mask = (fold.role == "test") & ((domains == c) if c != "tutto" else True)
                    rows.append(dict(split=split, fold=fold_id, cell=c, config=name,
                                     strategy=strat, **metrics(z, fold, mask)))
    return pd.DataFrame(rows)


def single_configs():
    cf = {f"{d}|{r}|{'perOP' if p else 'glob'}": [(r, d, p)]
          for r, d, p in itertools.product(REPRS, DETS, [False, True])}
    cf["RMS"] = [("N1", "RMS", False)]
    return cf


def dev_table(df):
    """Media su S2 (fold con NOK) e S3 fold all_* : AUROC, FPR su tutti i fold."""
    d = df[(df.cell == "tutto") & ~((df.split == "S3_forward") & ~df.fold.str.startswith("all_"))]
    return (d.groupby(["config", "strategy"])
            .agg(auroc=("auroc", "mean"), auprc_gain=("auprc_gain", "mean"),
                 fpr_tau=("fpr_tau", "mean"), fpr_max=("fpr_tau", "max"),
                 tpr_tau=("tpr_tau", "mean"))
            .reset_index().sort_values("auroc", ascending=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scores", "pos", "rms", "eval"])
    ap.add_argument("--splits", nargs="+", default=DEV)
    a = ap.parse_args()
    if a.cmd == "scores":
        cmd_scores(a.splits)
    elif a.cmd == "pos":
        cmd_pos(a.splits)
    elif a.cmd == "rms":
        cmd_rms(a.splits)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        df = pd.concat([evaluate_split(s, None) for s in a.splits])
        df.to_csv(OUT / f"singoli_{'_'.join(a.splits)}.csv", index=False, float_format="%.4f")
        t = dev_table(df)
        t.to_csv(OUT / f"dev_singoli_{'_'.join(a.splits)}.csv", index=False, float_format="%.4f")
        pd.set_option("display.width", 200)
        print(t.head(40).round(3).to_string(index=False))
