"""Sensibilità pre-specificate.

Sottocomandi:
  feats    feature per finestra delle varianti K3 (N1-K3), N2 (trim simmetrico dei good)
           e N1_500 (decimazione a 500 Hz) -> risultati/sensibilita/cache/feat_<v>.npz
  classic  6 detector classici + RMS su ogni variante, tutti gli split
           (riusa run_classic.run con cartelle di uscita separate)
  compare  confronto con N1: tabella metodo x split e Wilcoxon appaiato
  n3       controllo a posteriori y ~ z + log(durata) + OP e AUROC per terzile di durata
  rumore   NOK segnalati come possibile rumore di etichetta (S0, 6 classici) e H3-H5 senza di loro

Le uscite stanno fuori dai glob di summarize.py e adapt.py: le famiglie confermative non cambiano.
Uso: .venv/Scripts/python -I -X utf8 src/sensitivity.py <sottocomando>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import decimate
from scipy.stats import kurtosis, norm, skew, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_classic as RC  # noqa: E402
from evaluate import standardize  # noqa: E402
from features import MARGIN, SPINDLE_HZ, W, compute_k_op, window_features  # noqa: E402
from loader import DATA_DIR, ROOT, load_signal  # noqa: E402

SENS = ROOT / "risultati" / "sensibilita"
SC = SENS / "cache"
B = ROOT / "risultati" / "baseline"
VARIANTI = {"K3": "N1-K3", "N2": "N2", "N1_500": "500 Hz"}
CLASSICI = list(RC.DETECTORS)
OOD = {"S1_lomo": "macchina", "S2_lopo": "periodo", "S3_forward": "futuro"}


def inv_():
    return pd.read_csv(ROOT / "risultati" / "inventario.csv")


# ---------------------------------------------------------------- feature
def features_500(win: np.ndarray, spindle: float, fs=500) -> np.ndarray:
    """Le feature per asse di features.window_features ricalcolate sotto Nyquist
    (250 Hz): bande 20-250 Hz, senza armoniche (19 per asse)."""
    w = win.shape[1]
    freq = np.fft.rfftfreq(w, 1 / fs)
    hann = np.hanning(w)
    xc = win - win.mean(axis=1, keepdims=True)
    std = xc.std(axis=1)
    eps = 1e-9
    out = [np.log(std + eps), kurtosis(xc, axis=1), skew(xc, axis=1),
           np.abs(xc).max(axis=1) / (std + eps), np.log(xc.max(axis=1) - xc.min(axis=1) + eps)]
    names = ["log_std", "kurt", "skew", "crest", "log_p2p"]
    P = np.abs(np.fft.rfft(xc * hann[None, :, None], axis=1)) ** 2
    # armoniche: la regola h*f + 10 < 240 Hz vale per tutte le OP solo se nessuna OP la viola;
    # con mandrini a 200-250 Hz nessuna armonica resta, quindi le colonne harm si tolgono
    edges = np.geomspace(20, 250, 13)
    for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (freq >= lo) & (freq < hi)
        out.append(np.log(P[:, m].sum(axis=1) + eps))
        names.append(f"band{b:02d}")
    tot = P.sum(axis=1) + eps
    out.append((P * freq[None, :, None]).sum(axis=1) / tot)
    out.append(np.exp(np.log(P + eps).mean(axis=1)) / (P.mean(axis=1) + eps))
    names += ["centroid", "flatness"]
    F = np.stack(out, axis=2)  # (n, 3, f)
    return F.reshape(len(win), -1).astype(np.float32), [f"{a}_{n}" for a in "xyz" for n in names]


def cmd_feats():
    inv = inv_()
    k_op = compute_k_op(inv)
    tr = pd.read_csv(ROOT / "risultati" / "troncamento_per_op.csv").set_index("op").deficit_s_mediano
    SC.mkdir(parents=True, exist_ok=True)
    acc = {v: ([], [], []) for v in VARIANTI}
    names500 = None
    for i, r in inv.iterrows():
        x = load_signal(DATA_DIR / r.relpath)
        n = len(x)
        sp = SPINDLE_HZ[r.op]
        # N1-K3
        a = n // 2 - 3 * W // 2
        assert a >= MARGIN, r.rec_id
        wins = {"K3": np.stack([x[a + j * W: a + (j + 1) * W] for j in range(3)])}
        # N2: trim simmetrico dei soli good, poi tutte le finestre complete centrate
        cut = int(round(tr.get(r.op, 0.0) / 2 * 2000)) if r.label == "good" else 0
        L = n - 2 * cut
        k = L // W
        a = cut + (L - k * W) // 2
        wins["N2"] = np.stack([x[a + j * W: a + (j + 1) * W] for j in range(k)])
        feats = {v: window_features(w, sp) for v, w in wins.items()}
        # 500 Hz: decimazione del segnale intero, poi K_op finestre da 1024 centrate
        xd = decimate(x, 4, ftype="fir", zero_phase=True, axis=0)
        K, w4 = int(k_op[r.op]), W // 4
        a = len(xd) // 2 - K * w4 // 2
        assert a >= MARGIN // 4, r.rec_id
        f5, nm = features_500(np.stack([xd[a + j * w4: a + (j + 1) * w4] for j in range(K)]), sp)
        names500 = nm
        feats["N1_500"] = f5
        for v, F in feats.items():
            X, rr, wi = acc[v]
            X.append(F)
            rr.append(np.full(len(F), i))
            wi.append(np.arange(len(F)))
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(inv)}", flush=True)
    from features import feature_names
    for v, (X, rr, wi) in acc.items():
        names = names500 if v == "N1_500" else feature_names()
        X = np.concatenate(X)
        assert np.isfinite(X).all(), v
        np.savez(SC / f"feat_{v}.npz", X=X, rec_row=np.concatenate(rr),
                 win_idx=np.concatenate(wi), names=np.array(names))
        print(v, X.shape, flush=True)


# ---------------------------------------------------------------- classici
def cmd_classic():
    RC.CACHE, RC.OUT = SC, SENS
    RC.run(list(VARIANTI), RC.SPLITS)


def _load(path, tag):
    d = pd.read_csv(path)
    d = d[(d.cell == "tutto") & ~d.method.str.contains("q90")]
    d = d[~((d.split == "S3_forward") & ~d.fold.str.startswith("all_"))]
    d["method"] = d.method.str.replace(r" \[.*\]", "", regex=True).str.replace(" (banale)", "")
    d = d[d.method.isin(CLASSICI + ["RMS"])]
    return (d.groupby(["method", "split"])[["auroc", "fpr_tau", "auroc_durata_stesso_test"]]
            .mean().add_suffix(f"_{tag}"))


def cmd_compare():
    base = _load(B / "metriche_classici_N1.csv", "N1")
    rows, tabs = [], []
    for v, lab in VARIANTI.items():
        t = base.join(_load(SENS / f"metriche_classici_{v}.csv", v), how="inner")
        t["d_auroc"] = t[f"auroc_{v}"] - t.auroc_N1
        t["d_fpr"] = t[f"fpr_tau_{v}"] - t.fpr_tau_N1
        for name, sub in [("tutti", t), ("classici", t.loc[CLASSICI])]:
            p = wilcoxon(sub.d_auroc).pvalue if (sub.d_auroc != 0).any() else 1.0
            rows.append(dict(variante=lab, metodi=name, coppie=len(sub),
                             d_auroc_medio=sub.d_auroc.mean(), d_auroc_min=sub.d_auroc.min(),
                             d_auroc_max=sub.d_auroc.max(), d_fpr_medio=sub.d_fpr.mean(),
                             p_wilcoxon=p))
        tt = t[[f"auroc_{v}", "auroc_N1", "d_auroc", "d_fpr"]].copy()
        tt.columns = ["auroc_var", "auroc_N1", "d_auroc", "d_fpr"]
        tt["variante"] = lab
        tabs.append(tt.reset_index())
    pd.DataFrame(rows).to_csv(SENS / "confronto_varianti.csv", index=False, float_format="%.4f")
    pd.concat(tabs).to_csv(SENS / "confronto_varianti_dettaglio.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(rows).round(3).to_string())


# ---------------------------------------------------------------- N3
def _logit_wald(X, y, C=100.0):
    m = LogisticRegression(C=C, max_iter=5000).fit(X, y)
    p = m.predict_proba(X)[:, 1]
    Xa = np.column_stack([np.ones(len(X)), X])
    H = Xa.T @ (Xa * (p * (1 - p))[:, None])
    H[1:, 1:] += np.eye(X.shape[1]) / C
    se = np.sqrt(np.diag(np.linalg.pinv(H)))[1:]
    return m.coef_[0], se


def cmd_n3():
    inv = inv_()
    row_of = pd.Series(inv.index, index=inv.rec_id)
    ldur = np.log(inv.duration_s)
    terz = inv.groupby("op").duration_s.transform(
        lambda v: pd.qcut(v.rank(method="first"), 3, labels=False))
    sc = pd.read_csv(ROOT / "risultati" / "cache" / "scores_classici_N1.csv.gz")
    sc = sc[sc.method.isin(CLASSICI + ["RMS (banale)"])]
    coef, terc = [], []
    for (split, fold_id, method), g in sc.groupby(["split", "fold", "method"], sort=False):
        if split == "S3_forward" and not fold_id.startswith("all_"):
            continue
        fold = pd.read_csv(ROOT / "splits" / f"{split}.csv")
        fold = fold[fold.fold == fold_id]
        fold = fold.set_index(fold.rec_id.map(row_of).values).sort_index()
        fold.loc[fold.role.isin(["train", "val"]) & (fold.label == "bad"), "role"] = "unused"
        s = g.set_index("rec_row").score.reindex(fold.index)
        z = standardize(s, fold)
        t = fold.index[(fold.role == "test").values]
        y = (fold.label[t] == "bad").astype(int).values
        if not 0 < y.sum() < len(y):
            continue
        ops = pd.get_dummies(fold.op[t], drop_first=True).astype(float).values
        zt, lt = z[t].values, ldur[t].values
        # log(durata) centrata dentro l'OP, poi predittori standardizzati
        lt = lt - pd.Series(lt).groupby(fold.op[t].values).transform("mean").values
        X = np.column_stack([(zt - zt.mean()) / zt.std(), (lt - lt.mean()) / lt.std(), ops])
        b, se = _logit_wald(X, y)
        m = method.replace(" (banale)", "")
        coef.append(dict(split=split, fold=fold_id, method=m, n_bad=int(y.sum()),
                         beta_z=b[0], se_z=se[0], p_z=2 * norm.sf(abs(b[0] / se[0])),
                         beta_logdur=b[1], auroc=roc_auc_score(y, zt)))
        for k in range(3):
            mk = (terz[t] == k).values
            if 0 < y[mk].sum() < mk.sum():
                terc.append(dict(split=split, fold=fold_id, method=m, terzile=k,
                                 n_bad=int(y[mk].sum()), auroc=roc_auc_score(y[mk], zt[mk])))
    c, tc = pd.DataFrame(coef), pd.DataFrame(terc)
    c.to_csv(SENS / "n3_coefficienti.csv", index=False, float_format="%.4g")
    tc.to_csv(SENS / "n3_terzili.csv", index=False, float_format="%.4g")
    s = c.groupby(["method", "split"]).agg(beta_z=("beta_z", "mean"), beta_logdur=("beta_logdur", "mean"),
                                           quota_p05=("p_z", lambda p: (p < 0.05).mean()),
                                           auroc=("auroc", "mean")).reset_index()
    s.to_csv(SENS / "n3_riepilogo.csv", index=False, float_format="%.4f")
    print(s.round(3).to_string())
    print(tc.groupby(["terzile"]).agg(fold=("auroc", "size"), auroc=("auroc", "mean"),
                                      n_bad=("n_bad", "sum")).round(3))


# ---------------------------------------------------------------- rumore
def cmd_rumore():
    inv = inv_()
    row_of = pd.Series(inv.index, index=inv.rec_id)
    sc = pd.read_csv(ROOT / "risultati" / "cache" / "scores_classici_N1.csv.gz")
    sc = sc[(sc.split == "S0_random") & sc.method.isin(CLASSICI)]
    sp = pd.read_csv(ROOT / "splits" / "S0_random.csv")
    zs, meds = [], []
    for (fold_id, method), g in sc.groupby(["fold", "method"]):
        fold = sp[sp.fold == fold_id]
        fold = fold.set_index(fold.rec_id.map(row_of).values).sort_index()
        z = standardize(g.set_index("rec_row").score.reindex(fold.index), fold)
        t = fold.role == "test"
        zs.append(pd.DataFrame({"rec_row": fold.index[t & (fold.label == "bad")],
                                "method": method, "z": z[t & (fold.label == "bad")].values}))
        meds.append(dict(method=method, fold=fold_id, med=z[t & (fold.label == "good")].median()))
    zn = pd.concat(zs).groupby(["rec_row", "method"]).z.mean().unstack()
    med = pd.DataFrame(meds).groupby("method").med.mean()
    flag = (zn < med[zn.columns]).all(1)
    out = inv.loc[zn.index, ["rec_id", "machine", "op", "period", "duration_s"]].copy()
    out = out.join(zn.add_prefix("z_")).assign(segnalato=flag.values)
    out.to_csv(SENS / "rumore_etichette.csv", index_label="rec_row", float_format="%.3f")
    print(f"NOK segnalati: {flag.sum()} di {len(flag)}")
    print(out[out.segnalato][["rec_id", "duration_s"]].to_string())
    # H3-H5 senza i segnalati: adapt.py con il loro test escluso, poi i test formali
    import adapt
    import tests_formali as TF
    adapt.main(escludi_rec=set(out.index[out.segnalato]), nome="rumore")
    a = pd.read_csv(B / "adattamento_senza_rumore.csv")
    with open(SENS / "rumore_test.md", "w", encoding="utf-8") as f:
        TF.write_sensitivity(f, a, f"senza i {flag.sum()} NOK segnalati come rumore di etichetta")


if __name__ == "__main__":
    {"feats": cmd_feats, "classic": cmd_classic, "compare": cmd_compare,
     "n3": cmd_n3, "rumore": cmd_rumore}[sys.argv[1]]()
