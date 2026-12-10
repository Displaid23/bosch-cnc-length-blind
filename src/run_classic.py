"""Baseline banali e detector semi-supervisionati classici su tutti gli split.

Training sui soli good etichettati con ruolo `train` (nessun NOK).
Feature per finestra da risultati/cache/feat_<cond>.npz; per ogni fold:
  1. standardizzazione delle feature per OP con media/std delle finestre `train`;
  2. fit del detector sulle finestre `train` (tutte le OP insieme);
  3. score per finestra -> score per registrazione (media; variante q90);
  4. valutazione con src/evaluate.py (z per OP sui val, soglia q99, metriche).

Uso: .venv/Scripts/python -I src/run_classic.py [--cond N1 N0] [--splits S0_random ...]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import fold_metrics, standardize  # noqa: E402
from loader import ROOT  # noqa: E402

CACHE = ROOT / "risultati" / "cache"
OUT = ROOT / "risultati" / "baseline"
SPLITS = ["S0_random", "S1_lomo", "S2_lopo", "S3_forward", "S4_factorial", "S5_tnani"]
MAX_FIT = 20000   # finestre di training massime (sottocampione con seed fisso)
MAX_SVM = 5000    # OCSVM è O(n^2)


def _sub(X, n, seed=0):
    if len(X) <= n:
        return X
    return X[np.random.default_rng(seed).choice(len(X), n, replace=False)]


# ---- detector: fit(Xtr) -> funzione score(X), più alto = più anomalo ----
def det_iforest(Xtr):
    m = IsolationForest(n_estimators=300, random_state=0, n_jobs=-1).fit(_sub(Xtr, MAX_FIT))
    return lambda X: -m.score_samples(X)


def det_ocsvm(Xtr):
    m = OneClassSVM(nu=0.05, gamma="scale").fit(_sub(Xtr, MAX_SVM))
    return lambda X: -m.score_samples(X)


def det_lof(Xtr):
    m = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1).fit(_sub(Xtr, MAX_FIT))
    return lambda X: -m.score_samples(X)


def det_knn(Xtr):
    m = NearestNeighbors(n_neighbors=5, n_jobs=-1).fit(_sub(Xtr, MAX_FIT))
    return lambda X: m.kneighbors(X)[0].mean(1)


def det_mahalanobis(Xtr):
    lw = LedoitWolf().fit(Xtr)
    return lambda X: lw.mahalanobis(X)


def det_pca(Xtr):
    p = PCA(n_components=0.95, random_state=0).fit(Xtr)
    return lambda X: ((X - p.inverse_transform(p.transform(X))) ** 2).sum(1)


DETECTORS = {"IF": det_iforest, "OCSVM": det_ocsvm, "LOF": det_lof, "kNN": det_knn,
             "Mahalanobis": det_mahalanobis, "PCA": det_pca}


def load_feats(cond):
    """N1, N0, VMD (feature VMD su finestre N1), N1+VMD (concatenate)."""
    parts = cond.split("+")
    Xs, rr, names = [], None, []
    for p in parts:
        z = np.load(CACHE / f"feat_{p}.npz")
        if rr is not None:
            assert (rr == z["rec_row"]).all()
        rr = z["rec_row"]
        Xs.append(z["X"])
        names += [f"{p}:{n}" if len(parts) > 1 else str(n) for n in z["names"]]
    return np.concatenate(Xs, 1), rr, names


def expand_cells(split: str, fold: pd.DataFrame):
    """Per S4 restituisce una vista per cella (test limitato alla cella) più
    la vista complessiva; altrimenti solo la vista complessiva."""
    yield "tutto", fold
    if split == "S4_factorial":
        for c in ["ID", "tempo", "macchina", "macchina+tempo"]:
            f = fold.copy()
            f.loc[(f.role == "test") & (f.cell != c), "role"] = "unused"
            yield c, f


def _msqrt(C, inv=False):
    w, V = np.linalg.eigh(C)
    w = np.clip(w, 1e-9, None) ** (-0.5 if inv else 0.5)
    return (V * w) @ V.T


def run(conds, splits, tn=False, coral=False):
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    row_of = pd.Series(inv.index, index=inv.rec_id)
    # durata normalizzata dentro l'OP (mediana/MAD su tutti i file, senza etichette)
    dur = inv.groupby('op').duration_s.transform(
        lambda v: (v - v.median()) / (1.4826 * (v - v.median()).abs().median()))
    OUT.mkdir(parents=True, exist_ok=True)
    for cond in conds:
        X, rec_row, names = load_feats(cond)
        log_std_cols = [i for i, n in enumerate(names) if n.endswith("log_std")]
        rows, raw = [], []
        # le condizioni con VMD sono cieche alla lunghezza come N1: si etichettano
        # come N1 con il nome della rappresentazione nel nome del metodo
        cond_label = cond if cond in ("N0", "N1") else "N1"
        tag = "" if cond in ("N0", "N1") else f" [{cond}]"
        if tn:
            tag += " +TN"
        if coral:
            tag += " +CORAL"
        for split in splits:
            sp = pd.read_csv(ROOT / "splits" / f"{split}.csv")
            for fold_id, fold in sp.groupby("fold", sort=False):
                t0 = time.time()
                fold = fold.set_index(fold.rec_id.map(row_of).values).sort_index()
                fold = fold[["op", "role", "label", "machine", "period"] +
                            (["cell"] if "cell" in fold else [])]
                # S5: i NOK con ruolo train/val vengono ignorati (semi-supervisionato)
                fold.loc[fold.role.isin(["train", "val"]) & (fold.label == "bad"), "role"] = "unused"
                role_w = fold.role.reindex(rec_row).values
                op_w = inv.op.values[rec_row]
                # standardizzazione feature per OP sui train
                Xs = np.empty_like(X)
                for op in np.unique(op_w):
                    m = op_w == op
                    ref = X[m & (role_w == "train")]
                    if len(ref) < 10:
                        ref = X[role_w == "train"]
                    mu, sd = ref.mean(0), ref.std(0) + 1e-6
                    Xs[m] = (X[m] - mu) / sd
                if tn:
                    # C3 "TN" (analogo di AdaBN): le finestre di test sono standardizzate
                    # per OP x dominio con media/std del lotto di test NON etichettato
                    dom_w = (fold.cell.reindex(rec_row).values if "cell" in fold
                             else np.full(len(rec_row), "tutto"))
                    for op in np.unique(op_w):
                        for dm in np.unique(dom_w[role_w == "test"]):
                            m = (op_w == op) & (role_w == "test") & (dom_w == dm)
                            if m.sum() < 10:
                                continue
                            Xs[m] = (X[m] - X[m].mean(0)) / (X[m].std(0) + 1e-6)
                if coral:
                    # C3 CORAL (Sun et al. 2016): finestre di test per OP x dominio
                    # allineate alle finestre train della stessa OP (covarianze + I)
                    dom_w = (fold.cell.reindex(rec_row).values if "cell" in fold
                             else np.full(len(rec_row), "tutto"))
                    eye = np.eye(X.shape[1])
                    for op in np.unique(op_w):
                        src = Xs[(op_w == op) & (role_w == "train")]
                        if len(src) < 10:
                            src = Xs[role_w == "train"]
                        cs = _msqrt(np.cov(src, rowvar=False) + eye)
                        mu_s = src.mean(0)
                        for dm in np.unique(dom_w[role_w == "test"]):
                            m = (op_w == op) & (role_w == "test") & (dom_w == dm)
                            if m.sum() < 10:
                                continue
                            xt = Xs[m]
                            ct = _msqrt(np.cov(xt, rowvar=False) + eye, inv=True)
                            Xs[m] = (xt - xt.mean(0)) @ ct @ cs + mu_s
                tr = role_w == "train"
                # good di training: controllo di sicurezza (nessun NOK)
                assert (inv.label.values[rec_row[tr]] == "good").all()
                scores = {}
                for name, det in DETECTORS.items():
                    f = det(Xs[tr])
                    used = np.isin(role_w, ["train", "val", "test"])  # train: fallback in-sample §2
                    sw = np.full(len(Xs), np.nan)
                    sw[used] = f(Xs[used])
                    df = pd.DataFrame({"r": rec_row, "s": sw}).dropna()
                    g = df.groupby("r").s
                    scores[f"{name}{tag}"] = g.mean()
                    scores[f"{name}{tag} (q90)"] = g.quantile(0.9)
                if cond == "N1" and not (tn or coral):
                    self_banali(scores, X, rec_row, log_std_cols, dur, fold)
                elif not (tn or coral) and log_std_cols and "VMD" not in cond:
                    # N0 e varianti di sensibilità (K3, N2, N1_500): RMS sullo stesso ingresso
                    rms = pd.DataFrame({"r": rec_row, "s": X[:, log_std_cols].mean(1)}).groupby("r").s.mean()
                    scores[f"RMS (banale){tag}"] = rms
                for name, s in scores.items():
                    s = s.reindex(fold.index)
                    # anche i train: servono al fallback della standardizzazione (<5 val per OP)
                    keep = fold.role.isin(["train", "val", "test"])
                    raw.append(pd.DataFrame({"cond": cond_label, "split": split, "fold": fold_id,
                                             "method": name, "rec_row": fold.index[keep],
                                             "score": s[keep].values}))
                    z = standardize(s, fold)
                    for cell, fv in expand_cells(split, fold):
                        m = fold_metrics(z, fv, dur)
                        rows.append(dict(cond=cond_label, split=split, fold=fold_id, cell=cell,
                                         method=name, **m))
                print(f"{cond} {split} {fold_id}: {time.time() - t0:.0f}s", flush=True)
        out = pd.DataFrame(rows)
        sfx = f"{cond}{'_TN' if tn else ''}{'_CORAL' if coral else ''}"
        out.to_csv(OUT / f"metriche_classici_{sfx}.csv", index=False, float_format="%.4f")
        pd.concat(raw).to_csv(CACHE / f"scores_classici_{sfx}.csv.gz", index=False,
                              float_format="%.6g")


def self_banali(scores, X, rec_row, log_std_cols, dur, fold):
    """Baseline banali (solo condizione N1)."""
    rms = pd.DataFrame({"r": rec_row, "s": X[:, log_std_cols].mean(1)}).groupby("r").s.mean()
    scores["RMS (banale)"] = rms
    scores["durata (scorciatoia)"] = -dur
    src = fold[fold.role.isin(["train", "val", "source_nok"])]
    prev = (src.label == "bad").groupby(src.period).mean()
    scores["periodo (banale)"] = fold.period.map(prev).fillna(
        (src.label == "bad").mean()).astype(float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", nargs="+", default=["N1", "N0"])
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--tn", action="store_true", help="C3: standardizzazione feature sul lotto target")
    ap.add_argument("--coral", action="store_true", help="C3: CORAL sul lotto target")
    a = ap.parse_args()
    run(a.cond, a.splits, a.tn, a.coral)
