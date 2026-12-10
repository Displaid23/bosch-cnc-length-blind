"""Feature per finestra, nelle due condizioni N1 (cieca alla lunghezza) e N0.

N1 (cieco alla lunghezza): K_op finestre da 4096 campioni, contigue, centrate sul
    punto medio; K_op = floor((min_OP - 2*7000) / 4096), uguale per tutta l'OP.
N0 (esposto): tutte le finestre complete da 4096 a partire dal campione 0
    (l'ultima finestra parziale è scartata); il numero varia con la durata.

Feature per asse (23 x 3 = 69):
  log std, curtosi, asimmetria, fattore di cresta, log picco-picco;
  log energia nelle bande h * f_mandrino ± 10 Hz, h = 1..4 (Tnani 2022, Tab. 1);
  log energia in 12 bande log-spaziate 20–1000 Hz;
  centroide spettrale, flatness spettrale.

Uscita: risultati/cache/feat_<cond>.npz (X float32, rec_row int, win_idx int)
e risultati/cache/k_op.csv.

Uso: .venv/Scripts/python -I src/features.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import DATA_DIR, FS, ROOT, load_signal  # noqa: E402

W = 4096
MARGIN = 7000
CACHE = ROOT / "risultati" / "cache"
SPINDLE_HZ = {"OP00": 250, "OP01": 250, "OP02": 200, "OP03": 250, "OP04": 250,
              "OP05": 200, "OP06": 250, "OP07": 200, "OP08": 250, "OP09": 250,
              "OP10": 250, "OP11": 250, "OP12": 250, "OP13": 75, "OP14": 250}
FREQ = np.fft.rfftfreq(W, 1 / FS)
HANN = np.hanning(W)
BAND_EDGES = np.geomspace(20, 1000, 13)
AXES = "xyz"


def feature_names() -> list[str]:
    per = (["log_std", "kurt", "skew", "crest", "log_p2p"]
           + [f"harm{h}" for h in range(1, 5)]
           + [f"band{b:02d}" for b in range(12)] + ["centroid", "flatness"])
    return [f"{a}_{p}" for a in AXES for p in per]


def window_features(win: np.ndarray, spindle: float) -> np.ndarray:
    """win: (n_win, W, 3) -> (n_win, 69)"""
    xc = win - win.mean(axis=1, keepdims=True)
    std = xc.std(axis=1)  # (n, 3)
    eps = 1e-9
    out = [np.log(std + eps), kurtosis(xc, axis=1), skew(xc, axis=1),
           np.abs(xc).max(axis=1) / (std + eps),
           np.log(xc.max(axis=1) - xc.min(axis=1) + eps)]
    P = np.abs(np.fft.rfft(xc * HANN[None, :, None], axis=1)) ** 2  # (n, F, 3)
    for h in range(1, 5):
        m = np.abs(FREQ - h * spindle) <= 10
        out.append(np.log(P[:, m].sum(axis=1) + eps))
    for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
        m = (FREQ >= lo) & (FREQ < hi)
        out.append(np.log(P[:, m].sum(axis=1) + eps))
    tot = P.sum(axis=1) + eps
    out.append((P * FREQ[None, :, None]).sum(axis=1) / tot)
    out.append(np.exp(np.log(P + eps).mean(axis=1)) / (P.mean(axis=1) + eps))
    F = np.stack(out, axis=2)  # (n, 3, 23)
    return F.reshape(len(win), -1).astype(np.float32)


def compute_k_op(inv: pd.DataFrame) -> pd.Series:
    return ((inv.groupby("op").n_samples.min() - 2 * MARGIN) // W).astype(int)


def main() -> None:
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    k_op = compute_k_op(inv)
    CACHE.mkdir(parents=True, exist_ok=True)
    k_op.rename("K_op").to_csv(CACHE / "k_op.csv")
    acc = {"N1": ([], [], []), "N0": ([], [], [])}
    for i, r in inv.iterrows():
        x = load_signal(DATA_DIR / r.relpath)
        n, K = len(x), int(k_op[r.op])
        a = n // 2 - K * W // 2
        assert a >= MARGIN and a + K * W <= n - MARGIN, r.rec_id
        grids = {"N1": a + W * np.arange(K), "N0": W * np.arange(n // W)}
        for cond, starts in grids.items():
            win = np.stack([x[s:s + W] for s in starts])
            X, rr, wi = acc[cond]
            X.append(window_features(win, SPINDLE_HZ[r.op]))
            rr.append(np.full(len(starts), i))
            wi.append(np.arange(len(starts)))
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(inv)}", flush=True)
    for cond, (X, rr, wi) in acc.items():
        X = np.concatenate(X)
        assert np.isfinite(X).all(), cond
        np.savez(CACHE / f"feat_{cond}.npz", X=X, rec_row=np.concatenate(rr),
                 win_idx=np.concatenate(wi), names=np.array(feature_names()))
        print(cond, X.shape)
    # controllo N1: ogni registrazione di un'OP ha esattamente K_op finestre
    rr = np.load(CACHE / "feat_N1.npz")["rec_row"]
    cnt = pd.Series(rr).value_counts().sort_index()
    assert (cnt.values == inv.op.map(k_op).values).all()
    print("controllo K_op superato")


if __name__ == "__main__":
    main()
