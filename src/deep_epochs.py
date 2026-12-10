"""E1: effetto della durata del training dei deep sotto shift (esplorativo).

Stessi modelli e iperparametri di run_deep.py (CAE1D, GANomaly), seed 0; si salvano
gli score per registrazione alle epoche 1, 2, 5, 10, 20. Fit sui soli good `train`.
Uscita: risultati/cache/explore_deep_<split>.pkl con chiavi
(fold, "raw", "<metodo>@e<k>", False) -> Series score per registrazione.
Uso: .venv/Scripts/python -I src/deep_epochs.py --splits S2_lopo S3_forward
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
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import CACHE  # noqa: E402
from loader import ROOT  # noqa: E402
from run_deep import BATCH, CAE, DEV, MAX_TRAIN, Disc, GDec, GEnc, batches, score_all  # noqa: E402

SNAP = [1, 2, 5, 10, 20]


def per_rec(fn, Xn, used, rec_row):
    sw = score_all(fn, Xn, torch.from_numpy(used).to(DEV))
    return pd.DataFrame({"r": rec_row[used], "s": sw}).groupby("r").s.mean()


def run_cae(Xtr, gen, snap_cb):
    m = CAE().to(DEV)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for ep in range(1, max(SNAP) + 1):
        m.train()
        for b in batches(len(Xtr), BATCH, gen):
            x = Xtr[b.to(DEV)]
            loss = F.mse_loss(m(x), x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if ep in SNAP:
            m.eval()
            snap_cb(ep, lambda x: ((m(x) - x) ** 2).mean((1, 2)))


def run_gan(Xtr, gen, snap_cb):
    e1, dec, e2, D = GEnc().to(DEV), GDec().to(DEV), GEnc().to(DEV), Disc().to(DEV)
    optG = torch.optim.Adam([*e1.parameters(), *dec.parameters(), *e2.parameters()], 2e-4, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    for ep in range(1, max(SNAP) + 1):
        for mod in (e1, dec, e2):
            mod.train()
        for b in batches(len(Xtr), BATCH, gen):
            x = Xtr[b.to(DEV)]
            z = e1(x)
            xr = dec(z)
            zr = e2(xr)
            _, hr = D(x)
            _, hf = D(xr)
            lossG = F.mse_loss(hf, hr.detach()) + 50 * F.l1_loss(xr, x) + F.mse_loss(zr, z)
            optG.zero_grad(set_to_none=True)
            lossG.backward()
            optG.step()
            pr, _ = D(x)
            pf, _ = D(xr.detach())
            lossD = bce(pr, torch.ones_like(pr)) + bce(pf, torch.zeros_like(pf))
            optD.zero_grad(set_to_none=True)
            lossD.backward()
            optD.step()
            if lossD.item() < 1e-5:
                for mod in D.modules():
                    if hasattr(mod, "reset_parameters"):
                        mod.reset_parameters()
        if ep in SNAP:
            for mod in (e1, dec, e2):
                mod.eval()
            snap_cb(ep, lambda x: ((e1(x) - e2(dec(e1(x)))) ** 2).mean(1))
            snap_cb(ep, lambda x: (dec(e1(x)) - x).abs().mean((1, 2)), tag="GANrec")


def main(splits, seed=0):
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    row_of = pd.Series(inv.index, index=inv.rec_id)
    rec_row = np.load(CACHE / "win_N1_rec_row.npy")
    X = torch.from_numpy(np.load(CACHE / "win_N1.npy")).to(DEV)
    op_w = inv.op.values[rec_row]
    for split in splits:
        path = CACHE / f"explore_deep_{split}.pkl"
        store = pickle.load(open(path, "rb")) if path.exists() else {}
        sp = pd.read_csv(ROOT / "splits" / f"{split}.csv")
        for fold_id in sp.fold.unique():
            if (fold_id, "raw", "CAE1D@e20", False) in store:
                continue
            fold = sp[sp.fold == fold_id]
            fold = fold.set_index(fold.rec_id.map(row_of).values).sort_index()
            fold.loc[fold.role.isin(["train", "val"]) & (fold.label == "bad"), "role"] = "unused"
            role_w = fold.role.reindex(rec_row).values
            tr = np.flatnonzero(role_w == "train")
            if len(tr) == 0 or not (role_w == "test").any():
                continue
            assert (inv.label.values[rec_row[tr]] == "good").all()
            scale = torch.ones(len(X), 3, 1, device=DEV)
            glob = X[torch.from_numpy(tr).to(DEV)].std((0, 2))
            for op in np.unique(op_w):
                m = op_w == op
                ref = np.flatnonzero(m & (role_w == "train"))
                sd = X[torch.from_numpy(ref).to(DEV)].std((0, 2)) if len(ref) >= 10 else glob
                scale[torch.from_numpy(np.flatnonzero(m)).to(DEV)] = sd.view(1, 3, 1)
            Xn = X / scale
            rng = np.random.default_rng(seed)
            tr_fit = tr if len(tr) <= MAX_TRAIN else np.sort(rng.choice(tr, MAX_TRAIN, False))
            used = np.flatnonzero(np.isin(role_w, ["train", "val", "test"]))
            t0 = time.time()
            for meth, runner in [("CAE1D", run_cae), ("GANomaly", run_gan)]:
                torch.manual_seed(seed)
                gen = torch.Generator().manual_seed(seed)
                Xtr = Xn[torch.from_numpy(tr_fit).to(DEV)]

                def cb(ep, fn, tag=None, meth=meth):
                    store[(fold_id, "raw", f"{tag or meth}@e{ep}", False)] = per_rec(fn, Xn, used, rec_row)

                runner(Xtr, gen, cb)
                del Xtr
                torch.cuda.empty_cache()
            pickle.dump(store, open(path, "wb"))
            print(f"{split} {fold_id}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["S2_lopo", "S3_forward"])
    a = ap.parse_args()
    main(a.splits)
