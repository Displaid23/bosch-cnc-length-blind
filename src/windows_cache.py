"""Cache delle finestre grezze N1 (K_op finestre centrate, 4096 x 3) in float32.

Uscita: risultati/cache/win_N1.npy (n_win, 3, 4096) e win_N1_rec_row.npy,
nello stesso ordine di feat_N1.npz. Media per asse tolta per finestra.
Uso: .venv/Scripts/python -I src/windows_cache.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import CACHE, W, compute_k_op  # noqa: E402
from loader import DATA_DIR, ROOT, load_signal  # noqa: E402


def main() -> None:
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    k_op = compute_k_op(inv)
    tot = int(inv.op.map(k_op).sum())
    out = np.lib.format.open_memmap(CACHE / "win_N1.npy", "w+", np.float32, (tot, 3, W))
    rr = np.empty(tot, np.int32)
    p = 0
    for i, r in inv.iterrows():
        x = load_signal(DATA_DIR / r.relpath)
        K = int(k_op[r.op])
        a = len(x) // 2 - K * W // 2
        win = np.stack([x[a + j * W: a + (j + 1) * W] for j in range(K)]).transpose(0, 2, 1)
        win = win - win.mean(2, keepdims=True)
        out[p:p + K] = win
        rr[p:p + K] = i
        p += K
    assert p == tot
    out.flush()
    np.save(CACHE / "win_N1_rec_row.npy", rr)
    n1 = np.load(CACHE / "feat_N1.npz")["rec_row"]
    assert (n1 == rr).all()
    print("finestre", out.shape)


if __name__ == "__main__":
    main()
