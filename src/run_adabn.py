"""AdaBN sui deep: CAE1D, DeepSVDD e GANomaly con un
BatchNorm1d dopo ogni convoluzione dell'encoder; dopo il training le statistiche dei
BatchNorm sono ristimate su ogni gruppo OP x dominio del lotto di test (AdaBN).

Varianti valutate sugli stessi modelli:
  BN          statistiche del sorgente (nessun adattamento)
  BN+AdaBN    statistiche ristimate sul lotto target non etichettato
  ... + a_batch  standardizzazione robusta per OP sul lotto target (calcolata in --riepilogo)

Uso: .venv/Scripts/python -I src/run_adabn.py --seeds 0 1 2
     .venv/Scripts/python -I src/run_adabn.py --riepilogo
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_deep as rd  # noqa: E402
from evaluate import fold_metrics, standardize  # noqa: E402
from features import CACHE  # noqa: E402
from loader import ROOT  # noqa: E402

DEV = rd.DEV
OUT = ROOT / "risultati" / "revisione"
RAW = CACHE / "scores_adabn_N1.csv"
SPLITS = {"S1_lomo": None, "S2_lopo": None, "S3_forward": "all_", "S4_factorial": None}
S4_OOD = ["tempo", "macchina", "macchina+tempo"]


def enc_layers_bn(bias=True, ch=(3, 32, 64, 128)):
    layers = []
    for a, b in zip(ch[:-1], ch[1:]):
        layers += [nn.Conv1d(a, b, 8, 4, 2, bias=bias), nn.BatchNorm1d(b, affine=bias),
                   nn.LeakyReLU(0.1)]
    return nn.Sequential(*layers)


rd.enc_layers = enc_layers_bn  # le classi di run_deep lo chiamano dal modulo


def modules_of(fn):
    mods = [c.cell_contents for c in (fn.__closure__ or ())
            if isinstance(c.cell_contents, nn.Module)]
    return [b for m in mods for b in m.modules() if isinstance(b, nn.BatchNorm1d)]


@torch.no_grad()
def score_adabn(fn, bns, X, groups, bs=1024):
    """groups: lista di coppie (finestre per le statistiche, finestre da valutare)."""
    src = [(b.running_mean.clone(), b.running_var.clone(), b.momentum) for b in bns]
    out = {}
    for ref, idx in groups:
        for b in bns:
            b.reset_running_stats()
            b.momentum = None
            b.train()
        for s in range(0, len(ref), bs):
            fn(X[torch.from_numpy(ref[s:s + bs]).to(DEV)])
        for b in bns:
            b.eval()
        sc = rd.score_all(fn, X, torch.from_numpy(idx).to(DEV))
        out.update(zip(idx.tolist(), sc.tolist()))
    for b, (mu, var, mom) in zip(bns, src):
        b.running_mean.copy_(mu)
        b.running_var.copy_(var)
        b.momentum = mom
    return out


def run(seeds):
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    row_of = pd.Series(inv.index, index=inv.rec_id)
    rec_row = np.load(CACHE / "win_N1_rec_row.npy")
    X = torch.from_numpy(np.load(CACHE / "win_N1.npy")).to(DEV)
    op_w = inv.op.values[rec_row]
    done = set()
    if RAW.exists():
        prev = pd.read_csv(RAW)
        done = set(zip(prev.split, prev.fold, prev.seed, prev.method))
    for seed in seeds:
        for split, pref in SPLITS.items():
            sp = pd.read_csv(ROOT / "splits" / f"{split}.csv")
            for fold_id, fold in sp.groupby("fold", sort=False):
                if pref and not fold_id.startswith(pref):
                    continue
                fold = fold.set_index(fold.rec_id.map(row_of).values).sort_index()
                role_w = fold.role.reindex(rec_row).values
                dom_w = (fold.cell.reindex(rec_row).values if split == "S4_factorial"
                         else np.full(len(rec_row), "tutto"))
                tr = np.flatnonzero(role_w == "train")
                assert (inv.label.values[rec_row[tr]] == "good").all()
                scale = torch.ones(len(X), 3, 1, device=DEV)
                glob = X[torch.from_numpy(tr).to(DEV)].std((0, 2))
                for op in np.unique(op_w):
                    m = op_w == op
                    ref = np.flatnonzero(m & (role_w == "train"))
                    sd = X[torch.from_numpy(ref).to(DEV)].std((0, 2)) if len(ref) >= 10 else glob
                    scale[torch.from_numpy(np.flatnonzero(m)).to(DEV)] = sd.view(1, 3, 1)
                Xn = X / scale
                rng = np.random.default_rng(seed)
                tr_fit = tr if len(tr) <= rd.MAX_TRAIN else np.sort(rng.choice(tr, rd.MAX_TRAIN, False))
                val = np.flatnonzero(role_w == "val")
                test = np.flatnonzero(role_w == "test")
                groups = []
                for dm in np.unique(dom_w[test]):
                    td = test[dom_w[test] == dm]
                    rest = []
                    for op in np.unique(op_w[td]):
                        g = td[op_w[td] == op]
                        if len(g) >= 10:
                            groups.append((g, g))
                        else:
                            rest.append(g)
                    if rest:  # OP con meno di 10 finestre: statistiche dell'intero dominio
                        groups.append((td, np.concatenate(rest)))
                for meth in rd.METHODS:
                    if (split, fold_id, seed, meth) in done:
                        continue
                    t0 = time.time()
                    torch.manual_seed(seed)
                    gen = torch.Generator().manual_seed(seed)
                    fn = rd.METHODS[meth](Xn[torch.from_numpy(tr_fit).to(DEV)], gen)
                    bns = modules_of(fn)
                    assert bns, meth
                    used = np.concatenate([val, test])
                    s_src = dict(zip(used.tolist(),
                                     rd.score_all(fn, Xn, torch.from_numpy(used).to(DEV)).tolist()))
                    s_ada = dict(s_src)
                    s_ada.update(score_adabn(fn, bns, Xn, groups))
                    for name, sw in [(f"{meth} BN", s_src), (f"{meth} BN+AdaBN", s_ada)]:
                        df = pd.DataFrame({"r": rec_row[used], "s": [sw[i] for i in used.tolist()]})
                        s = df.groupby("r").s.mean().reindex(fold.index)
                        keep = fold.role.isin(["val", "test"])
                        pd.DataFrame({"split": split, "fold": fold_id, "method": meth,
                                      "variant": name, "seed": seed, "rec_row": fold.index[keep],
                                      "score": s[keep].values}).to_csv(
                            RAW, mode="a", header=not RAW.exists(), index=False, float_format="%.6g")
                    print(f"seed{seed} {split} {fold_id} {meth}: {time.time() - t0:.0f}s", flush=True)
                    del fn
                    torch.cuda.empty_cache()


def robust(v):
    v = v.dropna()
    med = v.median()
    mad = 1.4826 * (v - med).abs().median()
    return med, (mad if mad > 0 else (v.std() if v.std() > 0 else 1.0))


def riepilogo():
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    row_of = pd.Series(inv.index, index=inv.rec_id)
    dur = inv.groupby("op").duration_s.transform(
        lambda v: (v - v.median()) / (1.4826 * (v - v.median()).abs().median()))
    raw = pd.read_csv(RAW)
    splits = {s: pd.read_csv(ROOT / "splits" / f"{s}.csv") for s in SPLITS}
    rows = []
    for (split, fold_id, variant, seed), g in raw.groupby(["split", "fold", "variant", "seed"]):
        fold = splits[split]
        fold = fold[fold.fold == fold_id]
        fold = fold.set_index(fold.rec_id.map(row_of).values).sort_index()
        s = g.set_index("rec_row").score.reindex(fold.index)
        # deep: fallback su tutti i val del fold (score di train non salvati)
        f2 = fold.copy()
        f2.loc[f2.role == "train", "role"] = "unused"
        z0 = standardize(s, f2)
        views = ([(c, fold.role.eq("test") & fold.cell.eq(c)) for c in S4_OOD]
                 if split == "S4_factorial" else [("tutto", fold.role.eq("test"))])
        for cell, t in views:
            fv = f2.copy()
            fv.loc[(fv.role == "test") & ~t, "role"] = "unused"
            za = z0.copy()
            for op in fold.op[t].unique():
                o = t & (fold.op == op)
                ref = s[o] if s[o].notna().sum() >= 5 else s[t]
                med, mad = robust(ref)
                za[o] = (s[o] - med) / mad
            for strat, z in [("none", z0), ("a_batch", za)]:
                m = fold_metrics(z, fv, dur)
                rows.append(dict(split=split, fold=fold_id, cell=cell, variant=variant,
                                 strategy=strat, seed=seed, **m))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "adabn_metriche.csv", index=False, float_format="%.4f")
    out["meth"] = out.variant.str.split().str[0]
    out["v"] = out.variant.str.split().str[1] + " " + out.strategy
    r = out.groupby(["meth", "v"]).agg(auroc=("auroc", "mean"), fpr=("fpr_tau", "mean"),
                                       tpr=("tpr_tau", "mean")).unstack("v")
    r.to_csv(OUT / "adabn_riepilogo.csv", float_format="%.4f")
    s1 = out[out.split == "S1_lomo"].groupby(["meth", "v"]).auroc.mean().unstack("v")
    pd.set_option("display.width", 200)
    print(r.round(3))
    print("S1 AUROC\n", s1.round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--riepilogo", action="store_true")
    a = ap.parse_args()
    riepilogo() if a.riepilogo else run(a.seeds)
