"""Scorciatoia della durata e baseline RMS, per registrazione.

Legge risultati/inventario.csv e produce:
  risultati/shortcut_auroc.csv        AUROC (con IC bootstrap 95%) globali e per OP
  risultati/troncamento_per_op.csv    deficit di durata dei NOK per OP (stima dell'accorciamento)
  risultati/fig_durata_per_op.png     durata relativa good vs NOK per OP (bozza di F1)

Regole fissate prima di guardare i risultati:
- direzione degli score decisa a priori: durata corta = anomalo; RMS alto = anomalo;
  la variante |z| (bilaterale) è riportata a parte;
- normalizzazione dentro l'OP con mediana e MAD di TUTTI i file dell'OP, senza
  etichette (descrittiva: non è un protocollo train/test);
- "per OP" significa AUROC calcolata solo sui file di quell'OP (nessuna normalizzazione serve);
- IC: bootstrap stratificato per etichetta sulle registrazioni, 2000 repliche, seed 0.

Uso: .venv/Scripts/python -I src/scorciatoie.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import OPS, ROOT  # noqa: E402

RES = ROOT / "risultati"
N_BOOT = 2000

# Tnani et al. 2022, Tabella 1: durata tipica (s) per OP ("≈")
NOMINAL_S = {"OP00": 132, "OP01": 29, "OP02": 42, "OP03": 77, "OP04": 64, "OP05": 18,
             "OP06": 91, "OP07": 24, "OP08": 37, "OP09": 102, "OP10": 45, "OP11": 59,
             "OP12": 46, "OP13": 32, "OP14": 34}


def robust_z(s: pd.Series, groups: pd.Series) -> pd.Series:
    def f(v):
        med = v.median()
        mad = 1.4826 * (v - med).abs().median()
        return (v - med) / (mad if mad > 0 else v.std())
    return s.groupby(groups).transform(f)


def classic_z(s: pd.Series, groups: pd.Series) -> pd.Series:
    return s.groupby(groups).transform(lambda v: (v - v.mean()) / v.std())


def auroc_ci(y: np.ndarray, s: np.ndarray, rng: np.random.Generator):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan, np.nan, np.nan
    a = roc_auc_score(y, s)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    sp = s[rng.choice(pos, (N_BOOT, len(pos)))]  # (B, n_pos)
    sn = s[rng.choice(neg, (N_BOOT, len(neg)))]  # (B, n_neg)
    sn.sort(axis=1)
    # AUROC = P(s_pos > s_neg) + 0.5 P(=), via ricerca binaria sui negativi ordinati
    less = np.stack([np.searchsorted(sn[b], sp[b], "left") for b in range(N_BOOT)])
    leq = np.stack([np.searchsorted(sn[b], sp[b], "right") for b in range(N_BOOT)])
    boots = (less + 0.5 * (leq - less)).sum(axis=1) / (len(pos) * len(neg))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return a, lo, hi


def main() -> None:
    d = pd.read_csv(RES / "inventario.csv")
    d["nominal_s"] = d.op.map(NOMINAL_S)
    d["dur_rel_nominal"] = d.duration_s / d.nominal_s
    g_op = d.op
    g_opm = d.op + "_" + d.machine
    d["z_dur_op"] = robust_z(d.duration_s, g_op)
    d["z_dur_opm"] = robust_z(d.duration_s, g_opm)
    d["z_bytes_op_classic"] = classic_z(d.file_bytes.astype(float), g_op)
    d["z_rms_op"] = robust_z(np.log(d.rms_ac), g_op)
    d["z_rms_opm"] = robust_z(np.log(d.rms_ac), g_opm)
    d["z_rmsc_op"] = robust_z(np.log(d.rms_ac_central), g_op)
    d["z_rmsc_opm"] = robust_z(np.log(d.rms_ac_central), g_opm)

    # granularità della lunghezza: i good fuori da Feb_2019 sono quasi sempre multipli
    # di 1024 campioni, quelli di Feb_2019 multipli di 1200; i NOK quasi mai
    d["mult_1024"] = d.n_samples % 1024 == 0
    d["mult_1200"] = d.n_samples % 1200 == 0
    gran_1024 = (~d.mult_1024).astype(float)
    gran_both = (~(d.mult_1024 | d.mult_1200)).astype(float)
    # score: più alto = più anomalo
    scores = {
        "granularità: lunghezza non multipla di 1024": gran_1024,
        "granularità: non multipla né di 1024 né di 1200": gran_both,
        "dimensione_file (z classico per OP)": -d.z_bytes_op_classic,
        "durata (z robusto per OP)": -d.z_dur_op,
        "durata (z robusto per OP x macchina)": -d.z_dur_opm,
        "durata / durata nominale Tab.1": -d.dur_rel_nominal,
        "durata |z| bilaterale (per OP)": d.z_dur_op.abs(),
        "RMS intera registrazione (z per OP)": d.z_rms_op,
        "RMS intera registrazione (z per OP x macchina)": d.z_rms_opm,
        "RMS intera |z| bilaterale (per OP)": d.z_rms_op.abs(),
        "RMS crop centrale 8 s (z per OP)": d.z_rmsc_op,
        "RMS crop centrale 8 s (z per OP x macchina)": d.z_rmsc_opm,
        "RMS crop centrale |z| bilaterale (per OP)": d.z_rmsc_op.abs(),
    }
    rng = np.random.default_rng(0)
    rows = []
    for name, s in scores.items():
        a, lo, hi = auroc_ci(d.y.values, s.values, rng)
        rows.append(dict(score=name, livello="globale", gruppo="tutti", n=len(d),
                         n_bad=int(d.y.sum()), auroc=a, ci_lo=lo, ci_hi=hi))
        for col in ("machine", "period"):
            for k, sub in d.groupby(col):
                a, lo, hi = auroc_ci(sub.y.values, s[sub.index].values, rng)
                rows.append(dict(score=name, livello=col, gruppo=k, n=len(sub),
                                 n_bad=int(sub.y.sum()), auroc=a, ci_lo=lo, ci_hi=hi))
    # per OP: score grezzi (dentro l'OP la normalizzazione non cambia il ranking,
    # salvo per le varianti per macchina e bilaterali)
    per_op = {
        "durata (grezza)": -d.duration_s,
        "durata (z per OP x macchina)": -d.z_dur_opm,
        "granularità (1024 o 1200)": gran_both,
        "RMS intera registrazione": np.log(d.rms_ac),
        "RMS crop centrale 8 s": np.log(d.rms_ac_central),
    }
    for name, s in per_op.items():
        for op in OPS:
            sub = d[d.op == op]
            a, lo, hi = auroc_ci(sub.y.values, s[sub.index].values, rng)
            rows.append(dict(score=name, livello="op", gruppo=op, n=len(sub),
                             n_bad=int(sub.y.sum()), auroc=a, ci_lo=lo, ci_hi=hi))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "shortcut_auroc.csv", index=False, float_format="%.4f")

    # stima dell'accorciamento: deficit dei NOK rispetto alla mediana dei good
    # della stessa OP e macchina
    good_med = d[d.y == 0].groupby(["op", "machine"]).duration_s.median().rename("good_median_s")
    good_q05 = d[d.y == 0].groupby(["op", "machine"]).duration_s.quantile(0.05).rename("good_q05_s")
    bad = d[d.y == 1].join(good_med, on=["op", "machine"]).join(good_q05, on=["op", "machine"])
    bad["deficit_s"] = bad.good_median_s - bad.duration_s
    bad["deficit_frac"] = bad.deficit_s / bad.good_median_s
    bad["sotto_q05_good"] = bad.duration_s < bad.good_q05_s
    trunc = bad.groupby("op").agg(
        n_bad=("y", "size"), deficit_s_mediano=("deficit_s", "median"),
        deficit_s_min=("deficit_s", "min"), deficit_s_max=("deficit_s", "max"),
        deficit_frac_mediana=("deficit_frac", "median"),
        quota_nok_sotto_q05_good=("sotto_q05_good", "mean"),
    ).reset_index()
    trunc["durata_nominale_s"] = trunc.op.map(NOMINAL_S)
    trunc.to_csv(RES / "troncamento_per_op.csv", index=False, float_format="%.3f")
    bad[["rec_id", "machine", "op", "period", "duration_s", "good_median_s",
         "deficit_s", "deficit_frac", "sotto_q05_good"]].to_csv(
        RES / "troncamento_per_nok.csv", index=False, float_format="%.3f")

    # figura F1 (bozza)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    rng_j = np.random.default_rng(1)
    for i, op in enumerate(OPS):
        sub = d[d.op == op]
        rel = sub.duration_s / sub[sub.y == 0].duration_s.median()
        g, b = rel[sub.y == 0], rel[sub.y == 1]
        ax.scatter(i + rng_j.uniform(-.25, .25, len(g)), g, s=4, c="#8a8a8a", alpha=.5,
                   label="good" if i == 0 else None)
        ax.scatter(i + rng_j.uniform(-.12, .12, len(b)), b, s=18, c="#c0392b", marker="x",
                   label="NOK" if i == 0 else None)
    ax.axhline(1, lw=.6, c="k")
    ax.set_xticks(range(len(OPS)), OPS, rotation=45)
    ax.set_ylabel("durata / mediana dei good dell'OP")
    ax.set_title("Durata delle registrazioni per OP: good contro NOK")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RES / "fig_durata_per_op.png", dpi=160)

    pd.set_option("display.width", 200)
    print(out[out.livello == "globale"][["score", "auroc", "ci_lo", "ci_hi"]].round(3).to_string(index=False))
    print()
    piv = out[out.livello == "op"].pivot(index="gruppo", columns="score", values="auroc").round(3)
    piv["n_bad"] = out[(out.livello == "op") & (out.score == "durata (grezza)")].set_index("gruppo").n_bad
    print(piv.to_string())
    print()
    print(out[out.livello.isin(["machine", "period"]) & out.score.isin([
        "durata (z robusto per OP)", "RMS crop centrale 8 s (z per OP)"])].round(3).to_string(index=False))
    print()
    print(trunc.round(2).to_string(index=False))
    gran = d.groupby(["period", "label"]).agg(
        n=("y", "size"), quota_mult_1024=("mult_1024", "mean"), quota_mult_1200=("mult_1200", "mean"))
    gran.to_csv(RES / "granularita_lunghezze.csv", float_format="%.3f")
    print(gran.round(2).to_string())
    r = np.corrcoef(d.z_dur_op, d.z_rms_op)[0, 1], np.corrcoef(d.z_dur_op, d.z_rmsc_op)[0, 1]
    print(f"\ncorr(z durata, z RMS intera) = {r[0]:.3f}; corr(z durata, z RMS centrale) = {r[1]:.3f}")


if __name__ == "__main__":
    main()
