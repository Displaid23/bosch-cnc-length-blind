"""E2: detector spettrale per bande (semi-supervisionato).

Rappresentazione: log-PSD per finestra N1, 128 bande da 8 Hz (0–1024 Hz) x 3 assi.
Detector "SZ" per OP:
  scala  = MAD per banda delle finestre good `train` dell'OP (sorgente, etichettate)
  centro = mediana per banda dei good `train` (variante "src")
           oppure mediana del lotto di test non etichettato dell'OP x dominio
           (variante "tgt": analogo per banda di a_batch; val e train restano "src")
  score finestra = media su bande di min(z^2, 25)  (oppure media dei top-10% |z|)
  score registrazione = media sulle finestre (oppure media del 25% di finestre peggiori)
Uso:
  .venv/Scripts/python -I src/explore_e2.py psd
  .venv/Scripts/python -I src/explore_e2.py scores --splits S2_lopo S3_forward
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
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import explore as E  # noqa: E402
from loader import ROOT  # noqa: E402

CACHE = ROOT / "risultati" / "cache"
NB = 128
WIN_AGGS = ["sq", "top10", "pos", "mean"]


def cmd_psd():
    win = np.load(CACHE / "win_N1.npy", mmap_mode="r")
    rr = np.load(CACHE / "win_N1_rec_row.npy")
    n = len(win)
    out = np.empty((n, 3 * NB), np.float32)
    hann = torch.hann_window(4096, dtype=torch.float64, device="cuda")
    edges = np.round(np.linspace(0, 2048, NB + 1)).astype(int)  # 0..1000 Hz circa, bin 0.488 Hz
    for s in range(0, n, 1024):
        x = torch.from_numpy(np.asarray(win[s:s + 1024], dtype=np.float64)).cuda()
        P = torch.fft.rfft(x * hann, dim=2).abs() ** 2                  # (b, 3, 2049)
        cs = torch.cumsum(P, 2)
        cs = torch.cat([torch.zeros_like(cs[:, :, :1]), cs], 2)
        band = cs[:, :, edges[1:]] - cs[:, :, edges[:-1]]
        out[s:s + 1024] = torch.log(band + 1e-6).reshape(len(x), -1).float().cpu().numpy()
    np.savez(CACHE / "feat_PSD.npz", X=out, rec_row=rr)
    print("PSD", out.shape)


def sz_scores(X, rec_row, op_w, fold, center, win_agg, rec_agg, domains):
    role_w = fold.role.reindex(rec_row).values
    dom_w = domains.reindex(rec_row).values
    used = np.isin(role_w, ["train", "val", "test"])
    sw = np.full(len(X), np.nan)
    for op in np.unique(op_w):
        mop = op_w == op
        tr = mop & (role_w == "train")
        if tr.sum() < 20:
            continue
        med = np.median(X[tr], 0)
        mad = 1.4826 * np.median(np.abs(X[tr] - med), 0) + 1e-3
        for part in [mop & used & (role_w != "test")] + [
                mop & (role_w == "test") & (dom_w == d) for d in np.unique(dom_w[role_w == "test"])]:
            if not part.any():
                continue
            c = med
            if center == "tgt" and (role_w[part] == "test").all() and part.sum() >= 20:
                c = np.median(X[part], 0)
            z = (X[part] - c) / mad
            if win_agg == "sq":
                sw[part] = np.minimum(z ** 2, 25).mean(1)
            elif win_agg == "pos":
                sw[part] = np.clip(z, 0, 5).mean(1)
            elif win_agg == "mean":
                sw[part] = z.mean(1)
            else:  # top10
                a = np.sort(np.abs(z), 1)
                sw[part] = a[:, -max(1, a.shape[1] // 10):].mean(1)
    df = pd.DataFrame({"r": rec_row, "s": sw}).dropna()
    g = df.groupby("r").s
    if rec_agg == "mean":
        return g.mean()
    return g.apply(lambda v: np.sort(v.values)[-max(1, len(v) // 4):].mean())


def cmd_scores(splits):
    inv, row_of = E.inv_rows()
    z = np.load(CACHE / "feat_PSD.npz")
    X, rr = z["X"], z["rec_row"]
    op_w = inv.op.values[rr]
    for split in splits:
        path = CACHE / f"explore_e2_{split}.pkl"
        store = pickle.load(open(path, "rb")) if path.exists() else {}
        sp = pd.read_csv(ROOT / "splits" / f"{split}.csv")
        for fold_id in sp.fold.unique():
            fold = E.prep_fold(sp, fold_id, row_of)
            if not (fold.role == "test").any() or not (fold.role == "train").any():
                continue
            domains = (fold.cell if split == "S4_factorial" else pd.Series("tutto", index=fold.index))
            t0 = time.time()
            for center, wa, ra in itertools.product(["src", "tgt"], WIN_AGGS, ["mean", "top25"]):
                key = (fold_id, "PSD", f"SZ-{center}-{wa}-{ra}", False)
                if key not in store:
                    store[key] = sz_scores(X, rr, op_w, fold, center, wa, ra, domains)
            pickle.dump(store, open(path, "wb"))
            print(f"e2 {split} {fold_id}: {time.time() - t0:.0f}s", flush=True)


# ---- energie a banda limitata / per asse (score "alla RMS", nessun training) ----
RANGES = {"0-50": (0, 50), "50-200": (50, 200), "200-500": (200, 500), "500-1000": (500, 1000),
          "0-200": (0, 200), "200-1000": (200, 1000), "0-1000": (0, 1000)}
AXES = {"x": [0], "y": [1], "z": [2], "xyz": [0, 1, 2]}


def band_energy_scores():
    z = np.load(CACHE / "feat_PSD.npz")
    X, rr = z["X"].reshape(-1, 3, NB), z["rec_row"]
    f = (np.arange(NB) + 0.5) * 1000 / NB   # centro banda in Hz (~7.8 Hz per banda)
    out = {}
    for (rn, (lo, hi)), (an, ax) in itertools.product(RANGES.items(), AXES.items()):
        m = (f >= lo) & (f < hi)
        e = np.log(np.exp(X[:, ax][:, :, m].astype(np.float64)).sum(2)).mean(1)  # log-energia, media assi
        g = pd.DataFrame({"r": rr, "s": e}).groupby("r").s
        out[f"E{rn}-{an}"] = g.mean()
        if rn == "0-1000":
            out[f"E{rn}-{an}-max"] = g.max()
    return out


def cmd_bands(splits):
    sc = band_energy_scores()
    for split in splits:
        sp = pd.read_csv(ROOT / "splits" / f"{split}.csv")
        store = {(fid, "PSD", k, False): v for fid in sp.fold.unique() for k, v in sc.items()}
        pickle.dump(store, open(CACHE / f"explore_e2b_{split}.pkl", "wb"))
        print("bande", split, len(store), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["psd", "scores", "bands"])
    ap.add_argument("--splits", nargs="+", default=E.DEV)
    a = ap.parse_args()
    if a.cmd == "psd":
        cmd_psd()
    elif a.cmd == "bands":
        cmd_bands(a.splits)
    else:
        cmd_scores(a.splits)
