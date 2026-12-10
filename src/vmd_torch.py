"""Stessa VMD di vmd_features.py, eseguita su GPU con PyTorch (float64).

Legge le finestre da risultati/cache/win_N1.npy e scrive feat_VMD.npz.
Uso: .venv/Scripts/python -I src/vmd_torch.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import CACHE, SPINDLE_HZ  # noqa: E402
from loader import FS, ROOT  # noqa: E402
from vmd_features import ALPHA, K_MODES, N_ITER, TOL  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def vmd_torch(x: torch.Tensor, omega0: torch.Tensor):
    """x: (B, T) float64; omega0: (B, K). -> modi (B, K, T), omega (B, K)"""
    B, T = x.shape
    xm = torch.cat([x[:, :T // 2].flip(1), x, x[:, T // 2:].flip(1)], 1)
    N = xm.shape[1]
    fh = torch.fft.rfft(xm, dim=1)
    freqs = torch.fft.rfftfreq(N, device=x.device, dtype=x.dtype)
    u = torch.zeros(B, K_MODES, fh.shape[1], dtype=fh.dtype, device=x.device)
    om = omega0.clone()
    for it in range(N_ITER):
        u_old = u.clone()
        for k in range(K_MODES):
            others = u.sum(1) - u[:, k]
            u[:, k] = (fh - others) / (1 + ALPHA * (freqs[None] - om[:, k:k + 1]) ** 2)
            p = u[:, k].abs() ** 2
            om[:, k] = (p * freqs[None]).sum(1) / (p.sum(1) + 1e-30)
        diff = ((u - u_old).abs() ** 2).sum((1, 2)) / ((u_old.abs() ** 2).sum((1, 2)) + 1e-30)
        if it > 5 and diff.max() < TOL:
            break
    modes = torch.fft.irfft(u, n=N, dim=2)[:, :, T // 2:T // 2 + T]
    return modes, om


def main() -> None:
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    win = np.load(CACHE / "win_N1.npy", mmap_mode="r")
    rr = np.load(CACHE / "win_N1_rec_row.npy")
    spindle = inv.op.map(SPINDLE_HZ).values[rr]                   # (n_win,)
    n = len(win)
    out = np.empty((n, 36), np.float32)
    bs = 512  # finestre per batch (x3 assi)
    t0 = time.time()
    for s in range(0, n, bs):
        e = min(n, s + bs)
        x = torch.from_numpy(np.asarray(win[s:e], dtype=np.float64)).to(DEV)   # (b, 3, T)
        b = x.shape[0]
        sig = x.reshape(b * 3, -1)
        om0 = torch.from_numpy(np.repeat(spindle[s:e], 3)[:, None] *
                               np.arange(1, K_MODES + 1)[None] / FS).to(DEV)
        modes, om = vmd_torch(sig, om0)
        logE = torch.log((modes ** 2).mean(2) + 1e-9)
        mc = modes - modes.mean(2, keepdim=True)
        kurt = (mc ** 4).mean(2) / ((mc ** 2).mean(2) ** 2 + 1e-30) - 3
        f = torch.cat([logE, om * FS, kurt], 1)                    # (b*3, 12)
        out[s:e] = f.reshape(b, 36).float().cpu().numpy()
        print(f"{e}/{n} {time.time() - t0:.0f}s", flush=True)
    assert np.isfinite(out).all()
    names = [f"{ax}_m{k + 1}_{q}" for ax in "xyz" for q in ("logE", "fc", "kurt")
             for k in range(K_MODES)]
    np.savez(CACHE / "feat_VMD.npz", X=out, rec_row=rr,
             win_idx=np.zeros(n, int), names=np.array(names))
    print("VMD", out.shape, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
