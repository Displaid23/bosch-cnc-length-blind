"""Analisi aggiuntive (post hoc, descrittive).

Scelte fissate prima dell'esecuzione.
Sottocomandi:
  kcausale  K_op dalla registrazione train good più corta di ogni fold invece che dal minimo globale
  lotti     adattamento a_batch con le prime n registrazioni del lotto target (ordine casuale)
  soglia    soglia sul target senza etichette: quantile (1-c) degli z adattati del lotto
  spearman  correlazione score RMS-durata tra i good di test di S0 dentro OP x macchina x periodo
  pooling   media contro q90 sui fold OOD (dai riepiloghi esistenti)
Uscite: risultati/revisione/
Uso: .venv/Scripts/python -I src/revisione.py <sottocomando>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import standardize  # noqa: E402
from loader import ROOT  # noqa: E402
from tests_formali import ESCLUSI  # noqa: E402

CACHE = ROOT / "risultati" / "cache"
OUT = ROOT / "risultati" / "revisione"
OUT.mkdir(exist_ok=True)
OOD = ["S1_lomo", "S2_lopo", "S3_forward"]
W, MARG = 4096, 7000


def inv_():
    return pd.read_csv(ROOT / "risultati" / "inventario.csv")


def row_of(inv):
    return pd.Series(inv.index, index=inv.rec_id)


def kop(n):
    return np.floor((n - 2 * MARG) / W).astype(int)


# ------------------------------------------------------------------ K causale
def cmd_kcausale():
    inv = inv_()
    k_glob = inv.groupby("op").n_samples.min().pipe(kop)
    rows = []
    for split in ["S1_lomo", "S2_lopo", "S3_forward", "S4_factorial", "S5_tnani"]:
        sp = pd.read_csv(ROOT / "splits" / f"{split}.csv")
        sp = sp.merge(inv[["rec_id", "n_samples"]], on="rec_id")
        for fold, f in sp.groupby("fold"):
            tr = f[(f.role == "train") & (f.label == "good")]
            k_c = tr.groupby("op").n_samples.min().pipe(kop)
            te = f[f.role == "test"]
            need = te.op.map(k_c) * W + 2 * MARG
            short = te[te.n_samples < need]
            rows.append(dict(split=split, fold=fold, n_op=len(k_c),
                             op_k_diverso=int((k_c != k_glob.reindex(k_c.index)).sum()),
                             k_medio_glob=k_glob.reindex(k_c.index).mean(), k_medio_causale=k_c.mean(),
                             n_test=len(te), test_troppo_corti=len(short),
                             nok_troppo_corti=int((short.label == "bad").sum()),
                             n_nok_test=int((te.label == "bad").sum())))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "k_causale.csv", index=False, float_format="%.3f")
    print(out.groupby("split")[["op_k_diverso", "n_op", "test_troppo_corti", "n_test",
                                "nok_troppo_corti", "n_nok_test"]].sum())
    tot = out[["test_troppo_corti", "n_test", "nok_troppo_corti", "n_nok_test"]].sum()
    print(tot, (out.op_k_diverso > 0).mean())


# ------------------------------------------------------------------ score
def load_scores():
    sc = pd.concat([pd.read_csv(f) for f in sorted(CACHE.glob("scores_*.csv*"))
                    if not any(k in f.name for k in ("lee", "deep2")) and "_b" not in f.stem], ignore_index=True)
    if "seed" not in sc:
        sc["seed"] = 0
    sc["seed"] = sc.seed.fillna(0)
    sc = sc.drop_duplicates(["cond", "split", "fold", "method", "seed", "rec_row"], keep="last")
    sc = sc[(sc.cond == "N1") & sc.split.isin(OOD)
            & ~sc.method.str.contains(r"q90|durata|periodo|\+TN", regex=True)]
    fam = ~sc.method.str.contains("|".join(ESCLUSI)) | sc.method.str.startswith("RMS")
    return sc[fam]


def folds_iter(sc, inv):
    ro = row_of(inv)
    splits = {s: pd.read_csv(ROOT / "splits" / f"{s}.csv") for s in OOD}
    for (split, fold_id, method, seed), g in sc.groupby(["split", "fold", "method", "seed"], sort=False):
        fold = splits[split]
        fold = fold[fold.fold == fold_id]
        fold = fold.set_index(fold.rec_id.map(ro).values).sort_index()
        s = g.set_index("rec_row").score.reindex(fold.index)
        z0 = standardize(s, fold)
        tau = np.quantile(z0[fold.role == "val"].dropna(), 0.99)
        yield split, fold_id, method, seed, fold, s, tau


def robust(v):
    v = v.dropna()
    med = v.median()
    mad = 1.4826 * (v - med).abs().median()
    return med, (mad if mad > 0 else (v.std() if v.std() > 0 else 1.0))


def cmd_lotti():
    inv = inv_()
    rng = np.random.default_rng(0)
    rows = []
    for split, fold_id, method, seed, fold, s, tau in folds_iter(load_scores(), inv):
        t = fold.role == "test"
        if (t & (fold.label == "good")).sum() < 30:
            continue
        for n in [3, 5, 10, 20, None]:
            for draw in range(5 if n else 1):
                z = pd.Series(np.nan, index=fold.index)
                ev = pd.Series(False, index=fold.index)
                for op in fold.op[t].unique():
                    idx = fold.index[t & (fold.op == op)].values
                    if n is None:
                        ref, rest = idx, idx
                    else:
                        perm = rng.permutation(idx)
                        if len(perm) <= n:
                            continue          # OP con troppo poche registrazioni: non valutata
                        ref, rest = perm[:n], perm[n:]
                    med, mad = robust(s[ref])
                    z[rest] = (s[rest] - med) / mad
                    ev[rest] = True
                y = (fold.label[ev] == "bad").astype(int).values
                zz = z[ev].values
                good = y == 0
                rows.append(dict(split=split, fold=fold_id, method=method, seed=seed,
                                 n=n if n else "tutto", draw=draw, n_eval=int(ev.sum()),
                                 fpr_tau=float((zz[good] > tau).mean()),
                                 tpr_tau=float((zz[~good] > tau).mean()) if (~good).any() else np.nan,
                                 auroc=roc_auc_score(y, zz) if 0 < y.sum() < len(y) else np.nan))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "lotti.csv", index=False, float_format="%.4f")
    riep = (out.groupby(["split", "fold", "method", "n"])[["fpr_tau", "tpr_tau", "auroc"]].mean()
            .reset_index())
    riep["fam"] = np.where(riep.method.str.startswith("RMS"), "RMS", "famiglia")
    r = riep.groupby(["fam", "n"])[["fpr_tau", "tpr_tau", "auroc"]].mean()
    r["err_fpr"] = (riep.assign(e=(riep.fpr_tau - 0.01).abs())
                    .groupby(["fam", "n"]).e.mean())
    r.to_csv(OUT / "lotti_riepilogo.csv", float_format="%.4f")
    print(r)


def cmd_soglia():
    inv = inv_()
    rows = []
    for split, fold_id, method, seed, fold, s, tau in folds_iter(load_scores(), inv):
        t = fold.role == "test"
        if (t & (fold.label == "good")).sum() < 30:
            continue
        z = pd.Series(np.nan, index=fold.index)
        for op in fold.op[t].unique():
            o = t & (fold.op == op)
            ref = s[o] if s[o].notna().sum() >= 5 else s[t]
            med, mad = robust(ref)
            z[o] = (s[o] - med) / mad
        y = (fold.label[t] == "bad").astype(int).values
        zz = z[t].values
        good = y == 0
        base = dict(split=split, fold=fold_id, method=method, seed=seed,
                    n_good=int(good.sum()), n_bad=int((~good).sum()))
        rows.append(dict(base, regola="tau_sorgente", fpr=float((zz[good] > tau).mean()),
                         tpr=float((zz[~good] > tau).mean()) if (~good).any() else np.nan))
        for c in [0.02, 0.04]:
            # quantile sull'intero lotto target (gli z sono già standardizzati per OP):
            # un quantile per OP con poche registrazioni segnalerebbe almeno una registrazione per OP
            flag = zz > np.quantile(zz, 1 - c)
            rows.append(dict(base, regola=f"quantile_{int(c * 100)}pct",
                             fpr=float(flag[good].mean()),
                             tpr=float(flag[~good].mean()) if (~good).any() else np.nan))
        if 0 < y.sum() < len(y):
            for f in [0.01, 0.05]:
                thr = np.quantile(zz[good], 1 - f)
                rows.append(dict(base, regola=f"oracolo_fpr{int(f * 100)}", fpr=f,
                                 tpr=float((zz[~good] > thr).mean())))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "soglia.csv", index=False, float_format="%.4f")
    m = out.groupby(["split", "fold", "method", "regola"])[["fpr", "tpr"]].mean().reset_index()
    m["fam"] = np.where(m.method.str.startswith("RMS"), "RMS", "famiglia")
    r = m.groupby(["fam", "regola"])[["fpr", "tpr"]].mean()
    r.to_csv(OUT / "soglia_riepilogo.csv", float_format="%.4f")
    print(r)
    print(m[m.method.isin(["LOF", "kNN", "GANomaly", "RMS (banale)"])]
          .groupby(["method", "regola"])[["fpr", "tpr"]].mean().round(3))


def cmd_spearman():
    inv = inv_()
    ro = row_of(inv)
    sc = pd.read_csv(CACHE / "scores_classici_N1.csv.gz")
    sc = sc[(sc.split == "S0_random") & (sc.method.isin(["RMS (banale)", "LOF", "kNN"]))]
    sp = pd.read_csv(ROOT / "splits" / "S0_random.csv")
    rows = []
    for (fold_id, method), g in sc.groupby(["fold", "method"]):
        f = sp[(sp.fold == fold_id) & (sp.role == "test") & (sp.label == "good")]
        f = f.assign(r=f.rec_id.map(ro).values)
        f = f.merge(g[["rec_row", "score"]], left_on="r", right_on="rec_row")
        f["dur"] = inv.duration_s.values[f.r]
        for livello, keys in [("OP", ["op"]), ("OPxmacchina", ["op", "machine"]),
                              ("OPxmacchinaxperiodo", ["op", "machine", "period"])]:
            rr, ww = [], []
            for _, h in f.groupby(keys):
                if len(h) >= 5 and h.dur.std() > 0 and h.score.std() > 0:
                    rr.append(spearmanr(h.score, h.dur).statistic)
                    ww.append(len(h))
            rows.append(dict(fold=fold_id, method=method, livello=livello, n_gruppi=len(rr),
                             rho_medio=np.average(rr, weights=ww) if rr else np.nan))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "spearman_durata.csv", index=False, float_format="%.4f")
    print(out.groupby(["method", "livello"])[["rho_medio", "n_gruppi"]].mean().round(3))


def cmd_pooling():
    r = pd.read_csv(ROOT / "risultati" / "baseline" / "riepilogo_metodo_split.csv")
    r = r[(r.cond == "N1") & r.split.isin(OOD + ["S4_factorial", "S0_random"])]
    r = r[~r.method.str.contains(r"\+TN|durata|periodo|Lee|RMS", regex=True)]
    r["q90"] = r.method.str.contains("q90")
    r["base"] = r.method.str.replace(" (q90)", "", regex=False)
    p = r.pivot_table(index=["base", "split"], columns="q90", values="auroc").dropna()
    p.columns = ["media", "q90"]
    p["d"] = p.q90 - p.media
    print(p.groupby("split").agg(media=("media", "mean"), q90=("q90", "mean"), d=("d", "mean"),
                                 q90_meglio=("d", lambda v: int((v > 0).sum())), n=("d", "size")))
    p.to_csv(OUT / "pooling.csv", float_format="%.4f")


def cmd_misto():
    """Modello misto di S4: y ~ z*M*T + rotazione, intercetta casuale per OP."""
    import warnings
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    warnings.filterwarnings("ignore")
    inv = inv_()
    ro = row_of(inv)
    sc = pd.concat([pd.read_csv(f) for f in sorted(CACHE.glob("scores_*.csv*"))
                    if not any(k in f.name for k in ("lee", "deep2", "dtw", "erm", "TN", "CORAL"))
                    and "_b" not in f.stem], ignore_index=True)
    sc = sc[(sc.cond == "N1") & (sc.split == "S4_factorial")
            & ~sc.method.str.contains(r"q90|durata|periodo", regex=True)]
    sc = sc[~sc.method.str.contains("|".join(ESCLUSI)) | sc.method.str.startswith("RMS")]
    sc = sc.groupby(["fold", "method", "rec_row"], as_index=False).score.mean()  # media dei seed
    sp = pd.read_csv(ROOT / "splits" / "S4_factorial.csv")
    rows = []
    for method, gm in sc.groupby("method"):
        parts = []
        for fold_id, g in gm.groupby("fold"):
            fold = sp[sp.fold == fold_id]
            fold = fold.set_index(fold.rec_id.map(ro).values).sort_index()
            s = g.set_index("rec_row").score.reindex(fold.index)
            z = standardize(s, fold)
            t = fold.role == "test"
            d = pd.DataFrame({"y": (fold.label[t] == "bad").astype(int),
                              "z": z[t].clip(-20, 20),
                              "M": fold.cell[t].str.contains("macchina").astype(int),
                              "T": fold.cell[t].str.contains("tempo").astype(int),
                              "rot": fold_id, "op": fold.op[t]})
            parts.append(d)
        d = pd.concat(parts, ignore_index=True).dropna()
        m = BinomialBayesMixedGLM.from_formula("y ~ z * M * T + C(rot)", {"op": "0 + C(op)"}, d)
        r = m.fit_vb()
        names = m.exog_names
        for term in ["z", "z:M", "z:T", "z:M:T"]:
            i = names.index(term)
            mu, sd = r.fe_mean[i], r.fe_sd[i]
            rows.append(dict(method=method, term=term, mean=mu, sd=sd,
                             lo=mu - 1.96 * sd, hi=mu + 1.96 * sd))
        print(method, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "misto_S4.csv", index=False, float_format="%.4f")
    fam = out[~out.method.str.startswith("RMS")]
    summ = fam.groupby("term").agg(mediana=("mean", "median"),
                                   neg_credibili=("hi", lambda v: int((v < 0).sum())),
                                   pos_credibili=("lo", lambda v: int((v > 0).sum())),
                                   n=("mean", "size"))
    print(summ)
    print(out[out.method.str.startswith("RMS")])
    summ.to_csv(OUT / "misto_S4_riepilogo.csv", float_format="%.4f")


if __name__ == "__main__":
    {"kcausale": cmd_kcausale, "lotti": cmd_lotti, "soglia": cmd_soglia,
     "spearman": cmd_spearman, "pooling": cmd_pooling, "misto": cmd_misto}[sys.argv[1]]()
