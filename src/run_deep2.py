"""USAD e PatchCore su finestre N1.

Riusa il ciclo di run_deep.py (stessi ingressi, scala per asse e OP sui `train`, 5 seed,
score di registrazione = media delle finestre). Uscita: risultati/baseline/metriche_deep2_N1.csv
e risultati/cache/scores_deep2_N1.csv. Riportati a parte: le famiglie H3-H5 non cambiano.

  USAD       Audibert et al. 2020: encoder condiviso, due decoder (architettura di CAE1D),
             loss a due fasi con pesi 1/n e 1-1/n; score 0,5*MSE(AE1) + 0,5*MSE(AE2(AE1)).
  PatchCore  Roth et al. 2022 su scalogrammi di Morlet (3 assi = 3 canali, 224x224),
             WideResNet-50-2 ImageNet congelato, layer2+layer3, coreset greedy 1%.

Uso: .venv/Scripts/python -I -X utf8 src/run_deep2.py --seeds 0 1 2 3 4 [--methods USAD PatchCore]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_deep as RD  # noqa: E402
from run_classic import SPLITS  # noqa: E402

DEV = RD.DEV


# ---------------------------------------------------------------- USAD
class USADNet(nn.Module):
    def __init__(self, zc=16):
        super().__init__()
        self.enc = nn.Sequential(RD.enc_layers(), nn.Conv1d(128, zc, 1))
        self.dec1, self.dec2 = self._dec(zc), self._dec(zc)

    @staticmethod
    def _dec(zc):
        return nn.Sequential(
            nn.Conv1d(zc, 128, 1), nn.LeakyReLU(0.1),
            nn.ConvTranspose1d(128, 64, 8, 4, 2), nn.LeakyReLU(0.1),
            nn.ConvTranspose1d(64, 32, 8, 4, 2), nn.LeakyReLU(0.1),
            nn.ConvTranspose1d(32, 3, 8, 4, 2))


def train_usad(Xtr, gen):
    m = USADNet().to(DEV)
    opt1 = torch.optim.Adam([*m.enc.parameters(), *m.dec1.parameters()], 1e-3)
    opt2 = torch.optim.Adam([*m.enc.parameters(), *m.dec2.parameters()], 1e-3)
    for ep in range(1, RD.EPOCHS + 1):
        w = 1.0 / ep
        for b in RD.batches(len(Xtr), RD.BATCH, gen):
            x = Xtr[b.to(DEV)]
            z = m.enc(x)
            w1 = m.dec1(z)
            w3 = m.dec2(m.enc(w1))
            loss1 = w * F.mse_loss(w1, x) + (1 - w) * F.mse_loss(w3, x)
            opt1.zero_grad(set_to_none=True)
            loss1.backward()
            opt1.step()
            z = m.enc(x)
            w1 = m.dec1(z)
            w2 = m.dec2(z)
            w3 = m.dec2(m.enc(w1))
            loss2 = w * F.mse_loss(w2, x) - (1 - w) * F.mse_loss(w3, x)
            opt2.zero_grad(set_to_none=True)
            loss2.backward()
            opt2.step()
    m.eval()

    def score(x):
        w1 = m.dec1(m.enc(x))
        w3 = m.dec2(m.enc(w1))
        return 0.5 * ((x - w1) ** 2).mean((1, 2)) + 0.5 * ((x - w3) ** 2).mean((1, 2))
    return score


# ---------------------------------------------------------------- PatchCore
FS, NFFT, NFREQ, IMG = 2000, 8192, 64, 224
_cache = {}


def morlet_bank():
    if "H" not in _cache:
        fc = torch.logspace(math.log10(10), math.log10(1000), NFREQ, device=DEV)
        f = torch.fft.fftfreq(NFFT, 1 / FS).to(DEV)
        s = 6.0 / (2 * math.pi * fc)                       # scala per omega0 = 6
        arg = s[:, None] * 2 * math.pi * f[None, :]
        H = 2 * torch.exp(-0.5 * (arg - 6.0) ** 2) * (f[None, :] > 0)  # analitica, picco 2
        _cache["H"] = H.to(torch.complex64)                 # (NFREQ, NFFT)
    return _cache["H"]


def scalogram(x):
    """x (n, 3, 4096) -> log |CWT| (n, 3, 224, 224)"""
    H = morlet_bank()
    X = torch.fft.fft(x, n=NFFT)                           # (n, 3, NFFT)
    W = torch.fft.ifft(X[:, :, None, :] * H[None, None], dim=-1)[..., :x.shape[-1]].abs()
    n = x.shape[0]
    W = F.adaptive_avg_pool1d(W.reshape(n * 3 * NFREQ, 1, -1), IMG).reshape(n, 3, NFREQ, IMG)
    W = torch.log(W + 1e-6)
    return F.interpolate(W, size=(IMG, IMG), mode="bilinear", align_corners=False)


def backbone():
    if "wrn" not in _cache:
        import torchvision as tv
        m = tv.models.wide_resnet50_2(weights="IMAGENET1K_V1").to(DEV).eval().half()
        for p in m.parameters():
            p.requires_grad_(False)
        _cache["wrn"] = m
    return _cache["wrn"]


@torch.no_grad()
def patch_features(img):
    """img (n, 3, 224, 224) standardizzata -> (n, 196, 384)"""
    m = backbone()
    h = m.maxpool(m.relu(m.bn1(m.conv1(img.half()))))
    l2 = m.layer2(m.layer1(h))
    l3 = m.layer3(l2)
    l2 = F.avg_pool2d(l2, 3, 1, 1)
    l3 = F.interpolate(F.avg_pool2d(l3, 3, 1, 1), size=l2.shape[-2:], mode="bilinear",
                       align_corners=False)
    f = torch.cat([l2, l3], 1).float()                     # (n, 1536, 28, 28)
    n, c, hh, ww = f.shape
    f = f.permute(0, 2, 3, 1).reshape(-1, 1, c)
    f = F.adaptive_avg_pool1d(f, 384).reshape(n, hh, ww, 384).permute(0, 3, 1, 2)
    f = F.avg_pool2d(f, 2)                                 # (n, 384, 14, 14)
    return f.flatten(2).transpose(1, 2).contiguous()       # (n, 196, 384)


def features(x, mu, sd, bs=128):
    out = []
    for s in range(0, len(x), bs):
        out.append(patch_features((scalogram(x[s:s + bs]) - mu) / sd))
    return torch.cat(out)


def greedy_coreset(P, k, gen):
    proj = torch.randn(P.shape[1], 128, generator=gen).to(DEV) / math.sqrt(128)
    Q = P @ proj
    sel = [int(torch.randint(len(Q), (1,), generator=gen))]
    dmin = ((Q - Q[sel[0]]) ** 2).sum(1)
    for _ in range(k - 1):
        i = int(torch.argmax(dmin))
        sel.append(i)
        dmin = torch.minimum(dmin, ((Q - Q[i]) ** 2).sum(1))
    return P[torch.tensor(sel, device=DEV)]


def train_patchcore(Xtr, gen, n_bank=2000, frac=0.01):
    idx = torch.randperm(len(Xtr), generator=gen)[:n_bank].to(DEV)
    xb = Xtr[idx]
    with torch.no_grad():
        S = torch.cat([scalogram(xb[s:s + 128]) for s in range(0, len(xb), 128)])
        mu = S.mean((0, 2, 3), keepdim=True)
        sd = S.std((0, 2, 3), keepdim=True) + 1e-6
        del S
        P = features(xb, mu, sd).reshape(-1, 384)
        bank = greedy_coreset(P, max(1, int(frac * len(P))), gen)
        del P
    torch.cuda.empty_cache()

    @torch.no_grad()
    def score(x):
        out = []
        for s in range(0, len(x), 128):
            f = features(x[s:s + 128], mu, sd)             # (b, 196, 384)
            d = torch.cdist(f.reshape(-1, 384), bank).min(1).values
            out.append(d.reshape(len(f), -1).max(1).values)
        return torch.cat(out)
    return score


RD.METHODS.update({"USAD": train_usad, "PatchCore": train_patchcore})

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--methods", nargs="+", default=["USAD", "PatchCore"])
    a = ap.parse_args()
    RD.OUT_NAME = "metriche_deep2_N1.csv"
    RD.main(a.seeds, a.splits, a.methods)
