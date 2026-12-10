"""Ricalcola risultati/baseline/metriche_deep_N1*.csv dagli score grezzi salvati
(risultati/cache/scores_deep_N1*.csv), dopo il bug di disallineamento delle colonne
(append di righe con chiavi diverse per i fold senza NOK).
Nota: gli score grezzi contengono solo val e test, quindi il fallback della
standardizzazione su `train` qui passa direttamente a tutti i val.
Uso: .venv/Scripts/python -I src/recompute_deep.py [pattern]
(es. "scores_deep2_N1*.csv" per USAD e PatchCore)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import fold_metrics, standardize  # noqa: E402
from loader import ROOT  # noqa: E402
from run_classic import expand_cells  # noqa: E402
from run_deep import METRIC_COLS  # noqa: E402

CACHE = ROOT / "risultati" / "cache"
OUT = ROOT / "risultati" / "baseline"


def main(pattern="scores_deep_N1*.csv"):
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    row_of = pd.Series(inv.index, index=inv.rec_id)
    dur = inv.groupby("op").duration_s.transform(
        lambda v: (v - v.median()) / (1.4826 * (v - v.median()).abs().median()))
    for raw_path in sorted(CACHE.glob(pattern)):
        raw = pd.read_csv(raw_path).drop_duplicates(
            ["split", "fold", "method", "seed", "rec_row"], keep="last")
        rows = []
        splits = {}
        for (split, fold_id, method, seed), g in raw.groupby(["split", "fold", "method", "seed"], sort=False):
            if split not in splits:
                splits[split] = pd.read_csv(ROOT / "splits" / f"{split}.csv")
            sp = splits[split]
            fold = sp[sp.fold == fold_id]
            fold = fold.set_index(fold.rec_id.map(row_of).values).sort_index()
            fold.loc[fold.role.isin(["train", "val"]) & (fold.label == "bad"), "role"] = "unused"
            s = g.set_index("rec_row").score.reindex(fold.index)
            z = standardize(s, fold)
            for cell, fv in expand_cells(split, fold):
                rows.append(dict(cond="N1", split=split, fold=fold_id, cell=cell, method=method,
                                 seed=seed, **fold_metrics(z, fv, dur)))
        out = OUT / raw_path.name.replace("scores", "metriche")
        pd.DataFrame(rows).reindex(columns=METRIC_COLS).to_csv(out, index=False, float_format="%.4f")
        print(out.name, len(rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
