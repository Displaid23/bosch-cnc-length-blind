"""OBR (SWC nel paper): feature di forma spettrale in ordini e Mahalanobis con covarianza
entro unità macchina × periodo, combinata con l'RMS.

Fasi:
  feat   velocità del mandrino stimata per registrazione e feature di forma per asse
         (in ordini e, per l'ablazione, in Hz con velocità nominale), mediana sulle
         finestre N1. Uscita: risultati/cache/obr_feat.npz
  dev    solo S2 e S3: AUROC a_batch per λ ∈ {0,25; 0,5; 1; 2}, scelta: AUROC media più alta.
         Uscita: risultati/obr/dev.csv
  final  λ fissato, tutti gli split, OBR e ablazioni.
         Uscita: risultati/obr/metriche.csv, riepilogo.csv, scores.csv.gz

Uso: .venv/Scripts/python -I src/run_obr.py feat | dev | final --lam 0.5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from sklearn.covariance import LedoitWolf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapt import metrics, robust  # noqa: E402
from evaluate import standardize  # noqa: E402
from features import CACHE, SPINDLE_HZ, W  # noqa: E402
from loader import FS, ROOT  # noqa: E402

OUT = ROOT / "risultati" / "obr"
FREQ = np.fft.rfftfreq(W, 1 / FS)
HANN = np.hanning(W)
LAMS = [0.25, 0.5, 1.0, 2.0]
SRC_FACTOR = {"S0_random": [], "S1_lomo": ["machine"], "S2_lopo": ["period"],
              "S3_forward": ["period"], "S5_tnani": ["period"],
              "S4_factorial": ["machine", "period"]}
OOD = ["S1_lomo", "S2_lopo", "S3_forward", "S4_factorial", "S5_tnani"]


def n_harm(f0: float) -> int:
    return max(h for h in range(1, 40) if h * 1.06 * f0 < 990)


def estimate_speed(logP: np.ndarray, f0: float) -> tuple[float, float]:
    """logP: log-PSD (F,) sommata sugli assi. Ritorna (velocità, salienza).
    Salienza = media su h di log-PSD nel bin più vicino a h·f meno la mediana mobile
    in ±15 Hz (calcolata una volta per bin)."""
    half = int(round(15 / (FREQ[1] - FREQ[0])))
    base = median_filter(logP, size=2 * half + 1, mode="nearest")
    rel = logP - base
    cand = np.arange(0.90 * f0, 1.06 * f0, 0.02)
    H = n_harm(f0)
    df = FREQ[1] - FREQ[0]
    bins = np.rint(np.outer(np.arange(1, H + 1), cand) / df).astype(int)  # (H, C)
    sc = rel[bins].mean(0)
    k = int(np.argmax(sc))
    return float(cand[k]), float(sc[k])


def shape_features(P: np.ndarray, fr: float, f0: float) -> np.ndarray:
    """P: (K, F, 3) PSD delle finestre; fr: velocità usata per scalare le bande.
    Ritorna (n_feat,): mediana sulle finestre di log(E_banda / E_tot) per asse."""
    eps = 1e-12
    tot = P[:, (FREQ >= 10) & (FREQ <= 990), :].sum(1) + eps  # (K, 3)
    bands = []
    for h in range(1, n_harm(f0) + 1):
        bands.append(((h - 0.04) * fr, (h + 0.04) * fr))
    edges = np.geomspace(20 / f0, 950 / (1.04 * f0), 13) * fr
    bands += list(zip(edges[:-1], edges[1:]))
    feats = []
    for lo, hi in bands:
        m = (FREQ >= lo) & (FREQ < hi)
        if not m.any():
            m = np.zeros_like(FREQ, bool)
            m[np.argmin(np.abs(FREQ - (lo + hi) / 2))] = True
        feats.append(np.log(P[:, m, :].sum(1) + eps) - np.log(tot))  # (K, 3)
    F_ = np.stack(feats, 1)  # (K, B, 3)
    return np.median(F_, 0).T.reshape(-1)  # asse-major


def _psd(win, a, b):
    x = np.asarray(win[a:b], dtype=np.float64)  # (K, 3, W)
    X = np.fft.rfft(x * HANN[None, None, :], axis=2)
    return x, (np.abs(X) ** 2).transpose(0, 2, 1)  # (K, F, 3)


def fase_feat() -> None:
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    win = np.load(CACHE / "win_N1.npy", mmap_mode="r")
    rr = np.load(CACHE / "win_N1_rec_row.npy")
    starts = np.r_[0, np.flatnonzero(np.diff(rr)) + 1]
    ends = np.r_[starts[1:], len(rr)]
    assert (rr[starts] == np.arange(len(inv))).all()
    # passo 1: stima della velocità e salienza
    sp, sal = np.zeros(len(inv)), np.zeros(len(inv))
    for i, (a, b) in enumerate(zip(starts, ends)):
        _, P = _psd(win, a, b)
        sp[i], sal[i] = estimate_speed(np.log(P.mean(0).sum(1) + 1e-12), float(SPINDLE_HZ[inv.op[i]]))
    # fallback (salienza < 2): mediana delle stime salienti della stessa OP sulla stessa
    # macchina, altrimenti la velocità nominale
    used = sp.copy()
    for (op, mac), idx in inv.groupby(["op", "machine"]).groups.items():
        idx = np.asarray(idx)
        ok, low = idx[sal[idx] >= 2], idx[sal[idx] < 2]
        used[low] = np.median(sp[ok]) if len(ok) else SPINDLE_HZ[op]
    # passo 2: feature
    f_ord, f_hz, rms = [], [], []
    for i, (a, b) in enumerate(zip(starts, ends)):
        f0 = float(SPINDLE_HZ[inv.op[i]])
        x, P = _psd(win, a, b)
        f_ord.append(shape_features(P, used[i], f0))
        f_hz.append(shape_features(P, f0, f0))
        rms.append(np.log(x.std(2) + 1e-9).mean())
    np.savez(CACHE / "obr_feat.npz", speed=sp, used=used, sal=sal, rms=np.array(rms),
             f_ord=np.array(f_ord, dtype=object), f_hz=np.array(f_hz, dtype=object))
    d = inv[["machine", "op"]].assign(speed=used, sal=sal, low=sal < 2)
    print(d.groupby(["op", "machine"]).agg(f=("speed", "median"), sal=("sal", "median"),
                                           low=("low", "mean")).unstack().round(2))


def load_feat():
    z = np.load(CACHE / "obr_feat.npz", allow_pickle=True)
    return z


def ref_standardize(F: pd.DataFrame, fold: pd.DataFrame, split: str, center: bool = False) -> pd.DataFrame:
    """Standardizza per OP rispetto al proprio dominio: sorgente per fattore dello split
    (statistiche dalle train del dominio), target = lotto di test (cella in S4)."""
    Z = pd.DataFrame(np.nan, index=F.index, columns=F.columns)
    src = fold.role.isin(["train", "val"])
    fac = SRC_FACTOR[split]
    sdom = fold[fac].astype(str).agg("|".join, axis=1) if fac else pd.Series("s", index=fold.index)
    tdom = fold.cell.fillna("tutto") if split == "S4_factorial" else pd.Series("tutto", index=fold.index)
    for op in fold.op.unique():
        o = fold.op == op
        trall = o & (fold.role == "train")
        for d in sdom[src & o].unique():
            m = src & o & (sdom == d)
            ref = m & (fold.role == "train")
            if ref.sum() < 5:
                ref = trall
            if ref.sum() < 5:
                ref = m
            med = F[ref].median()
            mad = 1.4826 * (F[ref] - med).abs().median()
            mad = mad.where(mad > 0, 1.0)
            Z[m] = (F[m] - med) if center else (F[m] - med) / mad
        for d in tdom[(fold.role == "test") & o].unique():
            m = (fold.role == "test") & o & (tdom == d)
            ref = m if m.sum() >= 5 else (fold.role == "test") & (tdom == d) & o
            med = F[ref].median()
            mad = 1.4826 * (F[ref] - med).abs().median()
            mad = mad.where(mad > 0, 1.0)
            Z[m] = (F[m] - med) if center else (F[m] - med) / mad
    return Z


def src_standardize(F: pd.DataFrame, fold: pd.DataFrame) -> pd.DataFrame:
    """Ablazione OBR-src: per OP con le train del sorgente, uguale per tutti."""
    Z = pd.DataFrame(np.nan, index=F.index, columns=F.columns)
    for op in fold.op.unique():
        o = fold.op == op
        ref = o & (fold.role == "train")
        if ref.sum() < 5:  # OP senza train: come evaluate.standardize
            ref = o & (fold.role == "val")
        if ref.sum() < 5:
            ref = fold.role == "train"
        med = F[ref].median()
        mad = 1.4826 * (F[ref] - med).abs().median()
        mad = mad.where(mad > 0, 1.0)
        Z[o] = (F[o] - med) / mad
    return Z


def zscore_like(s: pd.Series, fold: pd.DataFrame, split: str, mode) -> pd.Series:
    """Score -> z per OP nello stesso riferimento delle feature. mode: True (batch),
    False (src) o "center" (centrato sul dominio, scala dalle train centrate)."""
    df = pd.DataFrame({"v": s})
    if mode == "center":
        c = ref_standardize(df, fold, split, center=True)
        return src_scale(c, fold).v
    return ref_standardize(df, fold, split).v if mode else src_standardize(df, fold).v


def src_scale(Z: pd.DataFrame, fold: pd.DataFrame) -> pd.DataFrame:
    out = Z.copy()
    for op in fold.op.unique():
        o = fold.op == op
        ref = o & (fold.role == "train")
        if ref.sum() < 5:
            ref = fold.role == "train"
        mad = 1.4826 * Z[ref].abs().median()
        out[o] = Z[o] / mad.where(mad > 0, 1.0)
    return out


def spec_distance(Z: pd.DataFrame, fold: pd.DataFrame) -> pd.Series:
    tr = (fold.role == "train") & Z.notna().all(1)
    lw = LedoitWolf().fit(Z[tr].values)
    ok = Z.notna().all(1)
    d = pd.Series(np.nan, index=Z.index)
    d[ok] = np.sqrt(lw.mahalanobis(Z[ok].values))
    return d


def shift_aware_distance(Z: pd.DataFrame, fold: pd.DataFrame, kappas) -> dict:
    """Mahalanobis con covarianza Σ_w + κ·Σ_b: Σ_w = covarianza entro unità (macchina ×
    periodo) delle train, stimata con Ledoit–Wolf sui residui dalle medie di unità;
    Σ_b = covarianza delle medie di unità. Direzioni in cui le unità sorgente differiscono
    contano meno. Ritorna {κ: distanze}."""
    tr = (fold.role == "train") & Z.notna().all(1)
    unit = fold.machine.astype(str) + "|" + fold.period.astype(str)
    X = Z[tr]
    u = unit[tr]
    mu = X.groupby(u).transform("median")
    R = (X - mu).values
    Sw = LedoitWolf().fit(R).covariance_
    means = X.groupby(u).median()
    Sb = np.cov(means.values.T) if len(means) > 1 else np.zeros_like(Sw)
    center = X.median().values
    ok = Z.notna().all(1)
    out = {}
    for k in kappas:
        P = np.linalg.pinv(Sw + k * Sb)
        D = Z[ok].values - center
        d = pd.Series(np.nan, index=Z.index)
        d[ok] = np.sqrt(np.einsum("ij,jk,ik->i", D, P, D))
        out[k] = d
    return out


KAPPAS = [0, 1, 4, 16]


def op_frames(inv, z, key):
    """Le feature hanno lunghezza diversa per OP: una matrice per OP, con NaN fuori dall'OP."""
    out = {}
    for op, idx in inv.groupby("op").groups.items():
        idx = np.asarray(idx)
        out[op] = pd.DataFrame(np.stack(z[key][idx]), index=idx)
    return out


def model_distance(inv, z, fold, key, kappa):
    """Distanza spettrale per registrazione: feature `key` standardizzate per OP sulle train
    del sorgente, Mahalanobis con covarianza entro unità (+ κ·Σ_b), una per OP."""
    frames = op_frames(inv.loc[fold.index], {key: z[key]}, key)
    d = pd.Series(np.nan, index=fold.index)
    for op, F in frames.items():
        f = fold.loc[F.index]
        if (f.role == "train").sum() < 10:
            continue
        d[F.index] = shift_aware_distance(src_standardize(F, f), f, [kappa])[kappa]
    return d


VARIANTS = [("f_ord", 0, "OBR"), ("f_hz", 0, "OBR-Hz"), ("f_ord", 1, "OBR-pooled")]


def scores_fold(inv, z, fold, split, lam_list):
    """Ritorna dict nome -> pd.Series di score sulle righe del fold."""
    rms = pd.Series(z["rms"][fold.index], index=fold.index)
    zr = zscore_like(rms, fold, split, False)
    res = {"RMS (banale)": rms}
    for key, kappa, name in VARIANTS:
        zs = zscore_like(model_distance(inv, z, fold, key, kappa), fold, split, False)
        zs = zs.fillna(0.0)  # OP senza train (solo S5 c_operation): resta l'ampiezza
        if name == "OBR":
            res["OBR-spec"] = zs
        for lam in lam_list:
            res[f"{name} l={lam:g}"] = zr + lam * zs
    return res


def evaluate(split_list, lam_list):
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    z = load_feat()
    row_of = pd.Series(inv.index, index=inv.rec_id)
    rows, sc_rows = [], []
    for split in split_list:
        sp = pd.read_csv(ROOT / "splits" / f"{split}.csv")
        for fold_id, fold in sp.groupby("fold", sort=False):
            # come run_classic: i NOK con ruolo train/val (solo S5) non si usano
            fold = fold[fold.role.isin(["train", "val", "test"]) & ~(fold.role.isin(["train", "val"]) & (fold.label == "bad"))]
            fold = fold.set_index(fold.rec_id.map(row_of).values).sort_index()
            if "cell" not in fold:
                fold["cell"] = np.nan
            for name, s in scores_fold(inv, z, fold, split, lam_list).items():
                sc_rows.append(pd.DataFrame({"split": split, "fold": fold_id, "method": name,
                                             "rec_row": s.index, "score": s.values}))
                z0 = standardize(s, fold)
                tau = np.quantile(z0[fold.role == "val"].dropna(), 0.99)
                doms = fold.cell.fillna("tutto") if split == "S4_factorial" else pd.Series("tutto", index=fold.index)
                for dom in doms[fold.role == "test"].unique():
                    t = (fold.role == "test") & (doms == dom)
                    y = (fold.label[t] == "bad").astype(int).values
                    base = dict(split=split, fold=fold_id, cell=dom, method=name)
                    rows.append(dict(base, strategy="none", **metrics(z0[t].values, y, tau)))
                    za = pd.Series(np.nan, index=fold.index)
                    for op in fold.op[t].unique():
                        o = t & (fold.op == op)
                        ref = s[o] if s[o].notna().sum() >= 5 else s[t]
                        med, mad = robust(ref)
                        za[o] = (s[o] - med) / mad
                    rows.append(dict(base, strategy="a_batch", **metrics(za[t].values, y, tau)))
            print(split, fold_id, flush=True)
    return pd.DataFrame(rows), pd.concat(sc_rows, ignore_index=True)


def summary(m: pd.DataFrame) -> pd.DataFrame:
    m = m[m.cell != "ID"]
    g = m.groupby(["split", "method", "strategy"])[["auroc", "fpr_tau", "tpr_tau"]].mean()
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("fase", choices=["feat", "dev", "final"])
    ap.add_argument("--lam", type=float, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    if a.fase == "feat":
        fase_feat()
        return
    if a.fase == "dev":
        m, _ = evaluate(["S2_lopo", "S3_forward"], LAMS)
        m.to_csv(OUT / "dev.csv", index=False, float_format="%.4f")
        k = m[(m.strategy == "a_batch") & m.method.str.match(r"OBR l=")]
        k = k.groupby("method").auroc.mean().sort_values(ascending=False)
        print(k.round(4))
        return
    lam = a.lam
    m, sc = evaluate(["S0_random"] + OOD, [lam])
    m.to_csv(OUT / "metriche.csv", index=False, float_format="%.4f")
    sc.to_csv(OUT / "scores.csv.gz", index=False, float_format="%.6g")
    s = summary(m)
    s.to_csv(OUT / "riepilogo.csv", float_format="%.4f")
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
