"""Inventario dei 1702 file .h5: una riga per registrazione.

Uscita: risultati/inventario.csv
Colonne: identificativi (rec_id, macchina, OP, periodo, etichetta), numero di
campioni, durata in secondi, md5 del file, statistiche per asse (media,
deviazione standard = RMS della componente AC, min, max, curtosi), RMS AC
complessivo sull'intera registrazione e sul tratto centrale (crop fisso).

Uso: .venv/Scripts/python -I src/inventario.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import FS, PERIOD_INDEX, ROOT, list_records, load_signal  # noqa: E402

OUT = ROOT / "risultati" / "inventario.csv"
CENTRAL_CROP_S = 8.0  # secondi; < durata minima delle registrazioni, verificato sotto


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rms_ac(x: np.ndarray) -> float:
    """RMS del modulo della componente AC (media tolta per asse)."""
    xc = x - x.mean(axis=0, keepdims=True)
    return float(np.sqrt((xc ** 2).sum(axis=1).mean()))


def main() -> None:
    rows = []
    recs = list_records()
    for i, r in enumerate(recs):
        x = load_signal(r)
        n = x.shape[0]
        c = int(CENTRAL_CROP_S * FS)
        a = max(0, n // 2 - c // 2)
        row = dict(
            rec_id=r.rec_id, machine=r.machine, op=r.op, period=r.period,
            period_idx=PERIOD_INDEX[r.period], label=r.label, y=r.y, file_idx=r.idx,
            relpath=r.relpath, file_bytes=r.path.stat().st_size, md5=md5(r.path),
            n_samples=n, duration_s=n / FS,
            n_nan=int(np.isnan(x).sum()),
            rms_ac=rms_ac(x), rms_ac_central=rms_ac(x[a:a + c]),
        )
        for j, ax in enumerate("xyz"):
            v = x[:, j]
            row.update({
                f"mean_{ax}": v.mean(), f"std_{ax}": v.std(), f"min_{ax}": v.min(),
                f"max_{ax}": v.max(), f"kurt_{ax}": kurtosis(v),
            })
        rows.append(row)
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(recs)}", flush=True)
    df = pd.DataFrame(rows)
    assert df.md5.is_unique, "file duplicati"
    assert (df.duration_s > CENTRAL_CROP_S).all(), "crop centrale più lungo di qualche registrazione"
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False, float_format="%.6g")
    print(f"Scritto {OUT} ({len(df)} righe)")


if __name__ == "__main__":
    main()
