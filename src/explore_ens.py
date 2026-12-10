"""E1: ensemble (media degli z per OP) valutati sugli split di sviluppo o di conferma.
Uso: .venv/Scripts/python -I src/explore_ens.py --splits S2_lopo S3_forward
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import explore as E  # noqa: E402

MEMBERS = {
    "GANrec": ("raw", "GANrec@e20", False),
    "CAE": ("raw", "CAE1D@e20", False),
    "GANlat": ("raw", "GANomaly@e20", False),
    "RMS": ("N1", "RMS", False),
    "LOF": ("N1+VMD", "LOF", False),
    "OCSVMop": ("N1", "OCSVM", True),
    "IFvmd": ("VMD", "IF", False),
}


def configs():
    out = {}
    names = list(MEMBERS)
    for r in (1, 2, 3, 4):
        for combo in itertools.combinations(names, r):
            out["+".join(combo)] = [MEMBERS[c] for c in combo]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=E.DEV)
    ap.add_argument("--only", nargs="*", default=None, help="solo queste configurazioni")
    a = ap.parse_args()
    cf = configs()
    if a.only:
        cf = {k: v for k, v in cf.items() if k in a.only}
    df = pd.concat([E.evaluate_split(s, cf, strategies=("none", "a_batch")) for s in a.splits])
    tag = "_".join(a.splits)
    df.to_csv(E.OUT / f"ensemble_{tag}.csv", index=False, float_format="%.4f")
    t = E.dev_table(df)
    t.to_csv(E.OUT / f"dev_ensemble_{tag}.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(t.head(30).round(3).to_string(index=False))
