"""NN-DTW e riferimento supervisionato (ERM) su finestre N1, scelte fissate prima dei risultati.
Entrambi riportati a parte: le famiglie H3-H5 non cambiano.

  NN-DTW  inviluppo RMS su blocchi di 64 campioni (64 punti per asse), DTW multivariata
          dipendente con banda di Sakoe-Chiba +-6, distanza dal piu' vicino tra <= 300
          finestre `train` della stessa OP. Deterministico (seed 0 per i riferimenti).
  ERM     CNN 2D su log|STFT| (n_fft 256, hop 64), addestrata su `train` good + finestre
          delle registrazioni NOK del sorgente (`source_nok`; S5: NOK `train`), BCE con
          pos_weight, 15 epoche, 5 seed; score = logit. Solo S1, S2, S3, S5.

Ingressi come run_deep.py (scala per asse e OP sui `train`); score di registrazione = media
(e q90) delle finestre; z per OP sui `val`, tau = q99. Score salvati per `val` e `test`.
Uscite: risultati/baseline/metriche_{dtw,erm}_N1.csv, risultati/cache/scores_{dtw,erm}_N1.csv.

Uso: .venv/Scripts/python -I -X utf8 src/run_dtw_erm.py dtw
     .venv/Scripts/python -I -X utf8 src/run_dtw_erm.py erm --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import fold_metrics, standardize  # noqa: E402
from features import CACHE  # noqa: E402
from loader import ROOT  # noqa: E402
from run_classic import SPLITS, expand_cells  # noqa: E402
from run_deep import MAX_TRAIN, METRIC_COLS, batches  # noqa: E402

DEV = "cuda"
OUT = ROOT / "risultati" / "baseline"
ERM_SPLITS = ["S1_lomo", "S2_lopo", "S3_forward", "S5_tnani"]


# ---------------------------------------------------------------- NN-DTW
BLOCK, BAND, N_REF = 64, 6, 300


def envelope(x):
    """x (n, 3, 4096) -> (n, 64, 3): RMS su blocchi di 64 campioni"""
    n = x.shape[0]
    return (x.reshape(n, 3, -1, BLOCK) ** 2).mean(-1).sqrt().transpose(1, 2).contiguous()


@torch.no_grad()
def dtw_nn(Q, R, band=BAND):
    """Q (b, L, c), R (r, L, c) -> (b,) min sui riferimenti della distanza DTW.
    Programmazione dinamica per antidiagonali; le diagonali sono indicizzate da i+1
    (l'indice 0 e' un bordo a +inf)."""
    b, L, _ = Q.shape
    r = R.shape[0]
    inf = torch.tensor(float("inf"), device=Q.device)
    prev2 = torch.full((b, r, L + 1), float("inf"), device=Q.device)
    prev1 = prev2.clone()
    for k in range(2 * L - 1):
        i = torch.arange(max(0, k - L + 1), min(k, L - 1) + 1, device=Q.device)
        j = k - i
        ok = (i - j).abs() <= band
        i, j = i[ok], j[ok]
        cur = torch.full((b, r, L + 1), float("inf"), device=Q.device)
        if len(i) == 0:
            prev2, prev1 = prev1, cur
            continue
        c = ((Q[:, i][:, None] - R[:, j][None]) ** 2).sum(-1)          # (b, r, n)
        if k == 0:
            cur[..., 1] = c[..., 0]
        else:
            # (i-1, j) e (i, j-1) stanno sulla diagonale k-1; (i-1, j-1) sulla k-2
            best = torch.minimum(torch.minimum(prev1[..., i], prev1[..., i + 1]), prev2[..., i])
            cur[..., i + 1] = c + best
        prev2, prev1 = prev1, cur
    d = prev1[..., L]
    d = torch.where(torch.isfinite(d), d, inf)
    return d.min(1).values.sqrt()


def score_dtw(Xn, op_w, role_w, used):
    rng = np.random.default_rng(0)
    tr_all = np.flatnonzero(role_w == "train")
    s = np.full(len(Xn), np.nan, dtype=np.float32)
    for op in np.unique(op_w[used]):
        q = used[op_w[used] == op]
        ref = np.flatnonzero((op_w == op) & (role_w == "train"))
        if len(ref) < 10:
            ref = tr_all
        if len(ref) > N_REF:
            ref = np.sort(rng.choice(ref, N_REF, False))
        R = envelope(Xn[torch.from_numpy(ref).to(DEV)])
        bs = max(1, 40000 // len(ref))
        for st in range(0, len(q), bs):
            qi = q[st:st + bs]
            s[qi] = dtw_nn(envelope(Xn[torch.from_numpy(qi).to(DEV)]), R).cpu().numpy()
    return s[used]


# ---------------------------------------------------------------- ERM
NFFT_S, HOP, EPOCHS_ERM = 256, 64, 15
_win = {}


def stft_img(x):
    """x (n, 3, 4096) -> log|STFT| (n, 3, 129, 65)"""
    if "w" not in _win:
        _win["w"] = torch.hann_window(NFFT_S, device=x.device)
    n = x.shape[0]
    S = torch.stft(x.reshape(n * 3, -1), NFFT_S, HOP, window=_win["w"], return_complex=True)
    return torch.log(S.abs() + 1e-6).reshape(n, 3, *S.shape[-2:])


class ERMNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers, c = [], 3
        for o in (16, 32, 64):
            layers += [nn.Conv2d(c, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
            c = o
        self.f = nn.Sequential(*layers)
        self.out = nn.Linear(64, 1)

    def forward(self, x):
        return self.out(self.f(x).mean((2, 3))).squeeze(1)


def train_erm(Xtr, ytr, gen):
    with torch.no_grad():
        acc = [stft_img(Xtr[s:s + 512]) for s in range(0, len(Xtr), 512)]
        S = torch.cat(acc)
        mu = S.mean((0, 3), keepdim=True)[0]
        sd = S.std((0, 3), keepdim=True)[0] + 1e-6
        del S, acc
    m = ERMNet().to(DEV)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    pw = torch.tensor((ytr == 0).sum().item() / max(1, (ytr == 1).sum().item()), device=DEV)
    for _ in range(EPOCHS_ERM):
        m.train()
        for b in batches(len(Xtr), 128, gen):
            b = b.to(DEV)
            loss = F.binary_cross_entropy_with_logits(m((stft_img(Xtr[b]) - mu) / sd), ytr[b],
                                                      pos_weight=pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    m.eval()

    @torch.no_grad()
    def score(x):
        return m((stft_img(x) - mu) / sd)
    return score


# ---------------------------------------------------------------- ciclo
def main(kind, seeds, splits):
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    row_of = pd.Series(inv.index, index=inv.rec_id)
    dur = inv.groupby("op").duration_s.transform(
        lambda v: (v - v.median()) / (1.4826 * (v - v.median()).abs().median()))
    rec_row = np.load(CACHE / "win_N1_rec_row.npy")
    X = torch.from_numpy(np.load(CACHE / "win_N1.npy")).to(DEV)
    op_w = inv.op.values[rec_row]
    lab_w = (inv.label.values[rec_row] == "bad")
    name = {"dtw": "NN-DTW", "erm": "ERM (supervisionato)"}[kind]
    out_path = OUT / f"metriche_{kind}_N1.csv"
    raw_path = CACHE / f"scores_{kind}_N1.csv"
    done = set()
    if out_path.exists():
        prev = pd.read_csv(out_path)
        done = set(zip(prev.split, prev.fold, prev.seed))
    for seed in seeds:
        for split in splits:
            sp = pd.read_csv(ROOT / "splits" / f"{split}.csv")
            for fold_id, fold in sp.groupby("fold", sort=False):
                if (split, fold_id, seed) in done:
                    continue
                t0 = time.time()
                fold = fold.set_index(fold.rec_id.map(row_of).values).sort_index()
                # NOK del sorgente: source_nok (S1-S3) o NOK train (S5); solo per l'ERM
                nok_rec = fold.index[(fold.label == "bad")
                                     & fold.role.isin(["source_nok", "train"])]
                fold.loc[fold.role.isin(["train", "val"]) & (fold.label == "bad"), "role"] = "unused"
                role_w = fold.role.reindex(rec_row).values
                tr = np.flatnonzero(role_w == "train")
                scale = torch.ones(len(X), 3, 1, device=DEV)
                glob = X[torch.from_numpy(tr).to(DEV)].std((0, 2))
                for op in np.unique(op_w):
                    m = op_w == op
                    ref = np.flatnonzero(m & (role_w == "train"))
                    sd = X[torch.from_numpy(ref).to(DEV)].std((0, 2)) if len(ref) >= 10 else glob
                    scale[torch.from_numpy(np.flatnonzero(m)).to(DEV)] = sd.view(1, 3, 1)
                Xn = X / scale
                used = np.flatnonzero(np.isin(role_w, ["val", "test"]))
                if kind == "dtw":
                    sw = score_dtw(Xn, op_w, role_w, used)
                else:
                    rng = np.random.default_rng(seed)
                    tr_fit = tr if len(tr) <= MAX_TRAIN else np.sort(rng.choice(tr, MAX_TRAIN, False))
                    nok_w = np.flatnonzero(np.isin(rec_row, nok_rec))
                    assert len(nok_w) and lab_w[nok_w].all()
                    idx = np.concatenate([tr_fit, nok_w])
                    torch.manual_seed(seed)
                    gen = torch.Generator().manual_seed(seed)
                    Xtr = Xn[torch.from_numpy(idx).to(DEV)]
                    ytr = torch.from_numpy(lab_w[idx].astype(np.float32)).to(DEV)
                    fn = train_erm(Xtr, ytr, gen)
                    sw = torch.cat([fn(Xn[torch.from_numpy(used[s:s + 1024]).to(DEV)])
                                    for s in range(0, len(used), 1024)]).cpu().numpy()
                    del Xtr, ytr
                df = pd.DataFrame({"r": rec_row[used], "s": sw})
                g = df.groupby("r").s
                rows = []
                for meth, s in {name: g.mean(), f"{name} (q90)": g.quantile(0.9)}.items():
                    s = s.reindex(fold.index)
                    keep = fold.role.isin(["val", "test"])
                    pd.DataFrame({"cond": "N1", "split": split, "fold": fold_id, "method": meth,
                                  "seed": seed, "rec_row": fold.index[keep],
                                  "score": s[keep].values}).to_csv(
                        raw_path, mode="a", header=not raw_path.exists(), index=False,
                        float_format="%.6g")
                    z = standardize(s, fold)
                    for cell, fv in expand_cells(split, fold):
                        rows.append(dict(cond="N1", split=split, fold=fold_id, cell=cell,
                                         method=meth, seed=seed, **fold_metrics(z, fv, dur)))
                pd.DataFrame(rows).reindex(columns=METRIC_COLS).to_csv(
                    out_path, mode="a", header=not out_path.exists(), index=False,
                    float_format="%.4f")
                del Xn
                torch.cuda.empty_cache()
                print(f"seed{seed} {split} {fold_id} {name}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["dtw", "erm"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--splits", nargs="+", default=None)
    a = ap.parse_args()
    splits = a.splits or (SPLITS if a.kind == "dtw" else ERM_SPLITS)
    main(a.kind, a.seeds if a.kind == "erm" else [0], splits)
