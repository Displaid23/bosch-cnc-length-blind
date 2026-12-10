"""Feature VMD per finestra (condizione N1).

VMD (Dragomiretskiy & Zosso 2014), implementazione propria vettorializzata:
- segnale specchiato (lunghezza 2W) per ridurre gli effetti di bordo;
- aggiornamento nel dominio di Fourier sui bin positivi (rfft);
- K = 4 modi, alpha = 2000, tau = 0 (nessun moltiplicatore: tollera rumore);
- frequenze centrali inizializzate a h * f_mandrino (h = 1..4, Tab. 1 di Tnani 2022);
- 200 iterazioni o tolleranza 1e-7.
Feature per asse e per modo: log energia, frequenza centrale (Hz), curtosi
del modo nel tempo -> 3 x 4 x 3 = 36.

Uscita: risultati/cache/feat_VMD.npz (stesso ordine finestre di feat_N1.npz).
Uso: .venv/Scripts/python -I src/vmd_features.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import CACHE, SPINDLE_HZ, W, compute_k_op  # noqa: E402
from loader import DATA_DIR, FS, ROOT, load_signal  # noqa: E402

K_MODES = 4
ALPHA = 2000.0
N_ITER = 200
TOL = 1e-7


def vmd_batch(x: np.ndarray, omega0: np.ndarray):
    """x: (B, T) reale; omega0: (K,) in cicli/campione.
    Restituisce modi (B, K, T) e frequenze centrali (B, K)."""
    B, T = x.shape
    xm = np.concatenate([x[:, T // 2 - 1::-1], x, x[:, :T // 2 - 1:-1]], axis=1)  # (B, 2T)
    N = xm.shape[1]
    fh = np.fft.rfft(xm, axis=1)                    # (B, F)
    freqs = np.fft.rfftfreq(N)                       # [0, 0.5]
    u = np.zeros((B, K_MODES, fh.shape[1]), complex)
    om = np.tile(omega0, (B, 1)).astype(float)
    for it in range(N_ITER):
        u_old = u.copy()
        for k in range(K_MODES):
            others = u.sum(1) - u[:, k]
            u[:, k] = (fh - others) / (1 + ALPHA * (freqs[None] - om[:, k:k + 1]) ** 2)
            p = np.abs(u[:, k]) ** 2
            om[:, k] = (p * freqs[None]).sum(1) / (p.sum(1) + 1e-30)
        diff = (np.abs(u - u_old) ** 2).sum((1, 2)) / ((np.abs(u_old) ** 2).sum((1, 2)) + 1e-30)
        if it > 5 and diff.max() < TOL:
            break
    modes = np.fft.irfft(u, n=N, axis=2)[:, :, T // 2:T // 2 + T]
    return modes, om


def main() -> None:
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    k_op = compute_k_op(inv)
    feats, rr = [], []
    t0 = time.time()
    for i, r in inv.iterrows():
        x = load_signal(DATA_DIR / r.relpath)
        n, K = len(x), int(k_op[r.op])
        a = n // 2 - K * W // 2
        win = np.stack([x[a + j * W: a + (j + 1) * W] for j in range(K)])   # (K, W, 3)
        win = win - win.mean(1, keepdims=True)
        sig = win.transpose(0, 2, 1).reshape(-1, W)                          # (K*3, W)
        omega0 = np.array([h * SPINDLE_HZ[r.op] / FS for h in range(1, K_MODES + 1)])
        modes, om = vmd_batch(sig, omega0)
        f = np.concatenate([np.log((modes ** 2).mean(2) + 1e-9), om * FS,
                            kurtosis(modes, axis=2)], axis=1)               # (K*3, 12)
        feats.append(f.reshape(K, 3 * 3 * K_MODES).astype(np.float32))
        rr.append(np.full(K, i))
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(inv)} {time.time() - t0:.0f}s", flush=True)
    X = np.concatenate(feats)
    assert np.isfinite(X).all()
    names = [f"{ax}_m{k + 1}_{q}" for ax in "xyz" for q in ("logE", "fc", "kurt")
             for k in range(K_MODES)]
    np.savez(CACHE / "feat_VMD.npz", X=X, rec_row=np.concatenate(rr),
             win_idx=np.concatenate([np.arange(len(v)) for v in rr]), names=np.array(names))
    n1 = np.load(CACHE / "feat_N1.npz")["rec_row"]
    assert (n1 == np.concatenate(rr)).all(), "ordine diverso da feat_N1"
    print("VMD", X.shape, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
