"""E2: GANomaly con normalizzazione d'ingresso adattata (analogo AdaBN; i modelli non hanno BN).

Stessa architettura, iperparametri, 20 epoche e seed 0 di deep_epochs.py; fit sui soli good `train`.
Varianti (chiavi (fold, "raw", nome, False) in risultati/cache/explore_e2d_<split>.pkl):
  GANrec-tgt / GANlat-tgt : modello identico a GANrec@e20; al test le finestre sono scalate per OP
                            con la std per asse del lotto di test NON etichettato (train/val: sorgente)
  GANrec-inst / GANlat-inst: training e score su finestre normalizzate per istanza (media 0, std 1
                            per asse e finestra): il modello vede solo la forma, non l'ampiezza
Uso: .venv/Scripts/python -I src/deep_e2.py --splits S2_lopo S3_forward [--dev-only]
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deep_epochs as DE  # noqa: E402
from features import CACHE  # noqa: E402
from loader import ROOT  # noqa: E402
from run_deep import DEV, MAX_TRAIN  # noqa: E402

DE.SNAP = [20]


def op_scale(X, op_w, sel, fallback):
    """std per asse per OP calcolata sulle finestre `sel`; restituisce tensore (n,3,1)."""
    scale = torch.ones(len(X), 3, 1, device=DEV)
    for op in np.unique(op_w):
        m = op_w == op
        ref = np.flatnonzero(m & sel)
        sd = X[torch.from_numpy(ref).to(DEV)].std((0, 2)) if len(ref) >= 10 else fallback
        scale[torch.from_numpy(np.flatnonzero(m)).to(DEV)] = sd.view(1, 3, 1)
    return scale


def main(splits, dev_only, seed=0):
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    row_of = pd.Series(inv.index, index=inv.rec_id)
    rec_row = np.load(CACHE / "win_N1_rec_row.npy")
    X = torch.from_numpy(np.load(CACHE / "win_N1.npy")).to(DEV)
    op_w = inv.op.values[rec_row]
    Xi = (X - X.mean(2, keepdim=True)) / (X.std(2, keepdim=True) + 1e-8)
    for split in splits:
        path = CACHE / f"explore_e2d_{split}.pkl"
        store = pickle.load(open(path, "rb")) if path.exists() else {}
        sp = pd.read_csv(ROOT / "splits" / f"{split}.csv")
        for fold_id in sp.fold.unique():
            if dev_only and split == "S3_forward" and not fold_id.startswith("all_"):
                continue
            if (fold_id, "raw", "GANrec-inst", False) in store:
                continue
            fold = sp[sp.fold == fold_id]
            fold = fold.set_index(fold.rec_id.map(row_of).values).sort_index()
            fold.loc[fold.role.isin(["train", "val"]) & (fold.label == "bad"), "role"] = "unused"
            role_w = fold.role.reindex(rec_row).values
            tr = np.flatnonzero(role_w == "train")
            te = role_w == "test"
            if len(tr) == 0 or not te.any():
                continue
            assert (inv.label.values[rec_row[tr]] == "good").all()
            glob = X[torch.from_numpy(tr).to(DEV)].std((0, 2))
            s_src = op_scale(X, op_w, role_w == "train", glob)
            s_tgt = op_scale(X, op_w, te, X[torch.from_numpy(np.flatnonzero(te)).to(DEV)].std((0, 2)))
            tet = torch.from_numpy(te).to(DEV).view(-1, 1, 1)
            Xn = X / s_src
            Xt = torch.where(tet, X / s_tgt, Xn)
            rng = np.random.default_rng(seed)
            tr_fit = tr if len(tr) <= MAX_TRAIN else np.sort(rng.choice(tr, MAX_TRAIN, False))
            used = np.flatnonzero(np.isin(role_w, ["train", "val", "test"]))
            t0 = time.time()
            for suffix, Xtrain, Xscore in [("tgt", Xn, Xt), ("inst", Xi, Xi)]:
                torch.manual_seed(seed)
                gen = torch.Generator().manual_seed(seed)
                Xtr = Xtrain[torch.from_numpy(tr_fit).to(DEV)]

                def cb(ep, fn, tag=None, suffix=suffix, Xscore=Xscore):
                    name = f"{tag or 'GANlat'}-{suffix}"
                    store[(fold_id, "raw", name, False)] = DE.per_rec(fn, Xscore, used, rec_row)

                DE.run_gan(Xtr, gen, cb)
                del Xtr
                torch.cuda.empty_cache()
            del Xn, Xt
            pickle.dump(store, open(path, "wb"))
            print(f"e2d {split} {fold_id}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["S2_lopo", "S3_forward"])
    ap.add_argument("--dev-only", action="store_true")
    a = ap.parse_args()
    main(a.splits, a.dev_only)
