"""Detector deep semi-supervisionati (training su soli good `train`) su finestre N1.

Metodi (iperparametri fissati prima di vedere risultati, nessuna selezione sul test):
  CAE1D     autoencoder convoluzionale 1D, score = MSE di ricostruzione
  DeepSVDD  encoder 1D senza bias, score = distanza dal centro (Ruff et al. 2018)
  GANomaly  generatore enc-dec-enc + discriminatore (Akcay et al. 2018),
            score = ||z - z'||^2 tra codifica dell'ingresso e della ricostruzione
Ingresso: finestre (3, 4096) a media nulla, divise per la std per asse e per OP
calcolata sulle finestre `train` del fold.
Score per registrazione: media (e q90) sulle K_op finestre; valutazione come run_classic.

Uso: .venv/Scripts/python -I src/run_deep.py --seeds 0 [--splits ...] [--methods ...]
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

DEV = "cuda"
OUT = ROOT / "risultati" / "baseline"
EPOCHS = 20
OUT_NAME = "metriche_deep_N1.csv"
BATCH = 128
MAX_TRAIN = 25000
torch.backends.cudnn.benchmark = True


def enc_layers(bias=True, ch=(3, 32, 64, 128)):
    layers = []
    for a, b in zip(ch[:-1], ch[1:]):
        layers += [nn.Conv1d(a, b, 8, 4, 2, bias=bias), nn.LeakyReLU(0.1)]
    return nn.Sequential(*layers)  # 4096 -> 64


class CAE(nn.Module):
    def __init__(self, zc=16):
        super().__init__()
        self.enc = nn.Sequential(enc_layers(), nn.Conv1d(128, zc, 1))
        self.dec = nn.Sequential(
            nn.Conv1d(zc, 128, 1), nn.LeakyReLU(0.1),
            nn.ConvTranspose1d(128, 64, 8, 4, 2), nn.LeakyReLU(0.1),
            nn.ConvTranspose1d(64, 32, 8, 4, 2), nn.LeakyReLU(0.1),
            nn.ConvTranspose1d(32, 3, 8, 4, 2))

    def forward(self, x):
        return self.dec(self.enc(x))


class SVDDNet(nn.Module):
    def __init__(self, zd=32):
        super().__init__()
        self.f = nn.Sequential(enc_layers(bias=False), nn.Conv1d(128, 16, 1, bias=False),
                               nn.Flatten(), nn.Linear(16 * 64, zd, bias=False))

    def forward(self, x):
        return self.f(x)


class GEnc(nn.Module):
    def __init__(self, zd=64):
        super().__init__()
        self.f = nn.Sequential(enc_layers(), nn.Conv1d(128, 16, 1), nn.Flatten(),
                               nn.Linear(16 * 64, zd))

    def forward(self, x):
        return self.f(x)


class GDec(nn.Module):
    def __init__(self, zd=64):
        super().__init__()
        self.fc = nn.Linear(zd, 128 * 64)
        self.f = nn.Sequential(
            nn.LeakyReLU(0.1), nn.ConvTranspose1d(128, 64, 8, 4, 2), nn.LeakyReLU(0.1),
            nn.ConvTranspose1d(64, 32, 8, 4, 2), nn.LeakyReLU(0.1),
            nn.ConvTranspose1d(32, 3, 8, 4, 2))

    def forward(self, z):
        return self.f(self.fc(z).view(-1, 128, 64))


class Disc(nn.Module):
    def __init__(self):
        super().__init__()
        self.feat = nn.Sequential(enc_layers(), nn.Conv1d(128, 16, 1), nn.Flatten())
        self.out = nn.Linear(16 * 64, 1)

    def forward(self, x):
        h = self.feat(x)
        return self.out(h), h


def batches(n, bs, gen):
    idx = torch.randperm(n, generator=gen, device="cpu")
    for s in range(0, n, bs):
        yield idx[s:s + bs]


@torch.no_grad()
def score_all(fn, X, idx, bs=1024):
    out = torch.empty(len(idx), device=DEV)
    for s in range(0, len(idx), bs):
        out[s:s + bs] = fn(X[idx[s:s + bs]])
    return out.cpu().numpy()


def train_cae(Xtr, gen):
    m = CAE().to(DEV)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(EPOCHS):
        for b in batches(len(Xtr), BATCH, gen):
            x = Xtr[b.to(DEV)]
            loss = F.mse_loss(m(x), x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    m.eval()
    return lambda x: ((m(x) - x) ** 2).mean((1, 2))


def train_svdd(Xtr, gen):
    m = SVDDNet().to(DEV)
    with torch.no_grad():
        c = torch.cat([m(Xtr[i:i + 1024]) for i in range(0, min(len(Xtr), 8192), 1024)]).mean(0)
        c[(c.abs() < 0.01)] = 0.01 * torch.sign(c[(c.abs() < 0.01)] + 1e-12)
    opt = torch.optim.Adam(m.parameters(), 1e-4, weight_decay=1e-6)
    for _ in range(EPOCHS):
        for b in batches(len(Xtr), BATCH, gen):
            loss = ((m(Xtr[b.to(DEV)]) - c) ** 2).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    m.eval()
    return lambda x: ((m(x) - c) ** 2).sum(1)


def train_ganomaly(Xtr, gen, w_adv=1.0, w_con=50.0, w_enc=1.0):
    e1, dec, e2, D = GEnc().to(DEV), GDec().to(DEV), GEnc().to(DEV), Disc().to(DEV)
    optG = torch.optim.Adam([*e1.parameters(), *dec.parameters(), *e2.parameters()],
                            2e-4, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    for _ in range(EPOCHS):
        for b in batches(len(Xtr), BATCH, gen):
            x = Xtr[b.to(DEV)]
            z = e1(x)
            xr = dec(z)
            zr = e2(xr)
            _, hr = D(x)
            _, hf = D(xr)
            lossG = (w_adv * F.mse_loss(hf, hr.detach()) + w_con * F.l1_loss(xr, x)
                     + w_enc * F.mse_loss(zr, z))
            optG.zero_grad(set_to_none=True)
            lossG.backward()
            optG.step()
            pr, _ = D(x)
            pf, _ = D(xr.detach())
            lossD = bce(pr, torch.ones_like(pr)) + bce(pf, torch.zeros_like(pf))
            optD.zero_grad(set_to_none=True)
            lossD.backward()
            optD.step()
            if lossD.item() < 1e-5:  # re-inizializza D se collassa (come GANomaly)
                for mod in D.modules():
                    if hasattr(mod, "reset_parameters"):
                        mod.reset_parameters()
    for mod in (e1, dec, e2):
        mod.eval()
    return lambda x: ((e1(x) - e2(dec(e1(x)))) ** 2).mean(1)


METHODS = {"CAE1D": train_cae, "DeepSVDD": train_svdd, "GANomaly": train_ganomaly}
METRIC_COLS = ["cond", "split", "fold", "cell", "method", "seed", "n_test", "n_bad", "tau",
               "fpr_tau", "tpr_tau", "auroc", "auroc_lo", "auroc_hi", "auprc", "prevalence",
               "auprc_gain", "tpr_fpr1", "tpr_fpr5", "auroc_durata_stesso_test",
               "spearman_score_durata"]


def main(seeds, splits, methods):
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    row_of = pd.Series(inv.index, index=inv.rec_id)
    # durata normalizzata dentro l'OP (mediana/MAD su tutti i file, senza etichette)
    dur = inv.groupby('op').duration_s.transform(
        lambda v: (v - v.median()) / (1.4826 * (v - v.median()).abs().median()))
    rec_row = np.load(CACHE / "win_N1_rec_row.npy")
    X = torch.from_numpy(np.load(CACHE / "win_N1.npy")).to(DEV)        # (n, 3, 4096)
    op_w = inv.op.values[rec_row]
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / OUT_NAME
    raw_path = CACHE / OUT_NAME.replace("metriche", "scores")
    done = set()
    if out_path.exists():
        prev = pd.read_csv(out_path)
        done = set(zip(prev.split, prev.fold, prev.seed, prev.method.str.replace(" (q90)", "")))
    for seed in seeds:
        for split in splits:
            sp = pd.read_csv(ROOT / "splits" / f"{split}.csv")
            for fold_id, fold in sp.groupby("fold", sort=False):
                todo = [m for m in methods if (split, fold_id, seed, m) not in done]
                if not todo:
                    continue
                fold = fold.set_index(fold.rec_id.map(row_of).values).sort_index()
                # S5: i NOK con ruolo train/val vengono ignorati (semi-supervisionato)
                fold.loc[fold.role.isin(["train", "val"]) & (fold.label == "bad"), "role"] = "unused"
                role_w = fold.role.reindex(rec_row).values
                tr = np.flatnonzero(role_w == "train")
                assert (inv.label.values[rec_row[tr]] == "good").all()
                # scala per asse e per OP dalle finestre train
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
                used = np.flatnonzero(np.isin(role_w, ["train", "val", "test"]))  # train: fallback §2
                rows = []
                for meth in todo:
                    t0 = time.time()
                    torch.manual_seed(seed)
                    gen = torch.Generator().manual_seed(seed)
                    Xtr = Xn[torch.from_numpy(tr_fit).to(DEV)]
                    fn = METHODS[meth](Xtr, gen)
                    sw = score_all(fn, Xn, torch.from_numpy(used).to(DEV))
                    df = pd.DataFrame({"r": rec_row[used], "s": sw})
                    g = df.groupby("r").s
                    for name, s in {meth: g.mean(), f"{meth} (q90)": g.quantile(0.9)}.items():
                        s = s.reindex(fold.index)
                        keep = fold.role.isin(["val", "test"])
                        pd.DataFrame({"cond": "N1", "split": split, "fold": fold_id, "method": name,
                                      "seed": seed, "rec_row": fold.index[keep],
                                      "score": s[keep].values}).to_csv(
                            raw_path, mode="a", header=not raw_path.exists(), index=False,
                            float_format="%.6g")
                        z = standardize(s, fold)
                        for cell, fv in expand_cells(split, fold):
                            rows.append(dict(cond="N1", split=split, fold=fold_id, cell=cell,
                                             method=name, seed=seed, **fold_metrics(z, fv, dur)))
                    print(f"seed{seed} {split} {fold_id} {meth}: {time.time() - t0:.0f}s", flush=True)
                    del Xtr
                    torch.cuda.empty_cache()
                # colonne fisse: le righe dei fold senza NOK non hanno auroc & co.
                # e, scritte in append, finivano disallineate
                new = pd.DataFrame(rows).reindex(columns=METRIC_COLS)
                new.to_csv(out_path, mode="a", header=not out_path.exists(), index=False,
                           float_format="%.4f")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--out", default="metriche_deep_N1.csv")
    a = ap.parse_args()
    EPOCHS = a.epochs
    OUT_NAME = a.out
    main(a.seeds, a.splits, a.methods)
