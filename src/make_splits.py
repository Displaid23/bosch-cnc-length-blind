"""Genera e congela gli split in splits/.

Ogni file splits/<id>.csv elenca, per ogni fold, TUTTE le 1702 registrazioni con
un ruolo:
  train       good del sorgente usati per addestrare
  val         good del sorgente tenuti fuori per model selection / soglia
  test        registrazioni valutate (good e NOK)
  source_nok  NOK dei domini sorgente: mai nel training one-class; disponibili
              solo per il riferimento supervisionato
  unused      fuori dal fold
Negli split S5 (Tnani) i NOK possono avere ruolo train/val perché gli split
originali sono pensati per classificatori supervisionati; un metodo one-class
deve ignorare i NOK con ruolo train.

Unità: la registrazione (rec_id). Nessuna finestra attraversa uno split.
Seed fisso; genera anche splits/MANIFEST.csv con gli hash SHA-256.

Uso: .venv/Scripts/python -I src/make_splits.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import MACHINES, PERIODS, ROOT  # noqa: E402

SEED = 20261207
OUT = ROOT / "splits"
COLS = ["rec_id", "machine", "op", "period", "label"]
VAL_FRAC = 0.2  # quota dei good del sorgente tenuta in validazione


def strat_assign(df: pd.DataFrame, fracs: dict[str, float], strata: list[str],
                 rng: np.random.Generator) -> pd.Series:
    """Assegna ruoli in proporzione `fracs` dentro ogni strato (arrotondamento
    con resto più grande; strati piccoli finiscono nel primo ruolo)."""
    roles = pd.Series(index=df.index, dtype=object)
    names = list(fracs)
    for _, g in df.groupby(strata, sort=True):
        idx = g.index.to_numpy().copy()
        rng.shuffle(idx)
        n = len(idx)
        raw = np.array([fracs[k] * n for k in names])
        cnt = np.floor(raw).astype(int)
        for k in np.argsort(-(raw - cnt))[: n - cnt.sum()]:
            cnt[k] += 1
        start = 0
        for k, c in zip(names, cnt):
            roles[idx[start:start + c]] = k
            start += c
    return roles


def one_class_fold(inv: pd.DataFrame, src: pd.Series, tgt: pd.Series,
                   rng: np.random.Generator) -> pd.Series:
    """Sorgente: good -> train/val (stratificato macchina x periodo x OP),
    NOK -> source_nok. Target: tutto test. Il resto: unused."""
    assert not (src & tgt).any()
    role = pd.Series("unused", index=inv.index, dtype=object)
    sg = src & (inv.y == 0)
    role[sg] = strat_assign(inv[sg], {"train": 1 - VAL_FRAC, "val": VAL_FRAC},
                            ["machine", "period", "op"], rng)
    role[src & (inv.y == 1)] = "source_nok"
    role[tgt] = "test"
    return role


def frame(inv, split, fold, role, **extra):
    f = inv[COLS].copy()
    f.insert(0, "fold", fold)
    f.insert(0, "split", split)
    f["role"] = role.values
    for k, v in extra.items():
        f[k] = v.values if isinstance(v, pd.Series) else v
    return f


def s0_random(inv, rng):
    """ID: per ogni rep, good 60/10/30 train/val/test stratificati per
    macchina x periodo x OP; tutti i NOK in test."""
    out = []
    for rep in range(5):
        role = pd.Series("test", index=inv.index, dtype=object)
        g = inv.y == 0
        role[g] = strat_assign(inv[g], {"train": .6, "val": .1, "test": .3},
                               ["machine", "period", "op"], rng)
        out.append(frame(inv, "S0_random", f"rep{rep}", role))
    return out


def s1_lomo(inv, rng):
    out = []
    for m in MACHINES:
        tgt = inv.machine == m
        out.append(frame(inv, "S1_lomo", f"target_{m}", one_class_fold(inv, ~tgt, tgt, rng)))
    return out


def s2_lopo(inv, rng):
    out = []
    for p in PERIODS:
        tgt = inv.period == p
        out.append(frame(inv, "S2_lopo", f"target_{p}", one_class_fold(inv, ~tgt, tgt, rng)))
    return out


def s3_forward(inv, rng):
    """Forward-chaining a finestra espandibile: train periodi <= t, test t+1.
    Aggregato (tutte le macchine) e per macchina (train e test stessa macchina).
    Fold con train o test vuoti vengono saltati."""
    out = []
    for scope in ["all"] + MACHINES:
        mm = pd.Series(True, index=inv.index) if scope == "all" else inv.machine == scope
        for t in range(1, len(PERIODS)):
            src = mm & (inv.period_idx < t)
            tgt = mm & (inv.period_idx == t)
            if (src & (inv.y == 0)).sum() == 0 or tgt.sum() == 0:
                continue
            out.append(frame(inv, "S3_forward", f"{scope}_to_{PERIODS[t]}",
                             one_class_fold(inv, src, tgt, rng)))
    return out


def s4_factorial(inv, rng):
    """2x2 macchina x tempo, ruotando la macchina tenuta fuori.
    Sorgente: le altre due macchine nei periodi Feb_2019-Feb_2020 (idx 0-2).
    Celle di test: ID (good tenuti fuori, 30%, + NOK del sorgente),
    tempo (stesse macchine, periodi Aug_2020-Aug_2021),
    macchina (macchina tenuta fuori, periodi 0-2), macchina+tempo."""
    out = []
    early = inv.period_idx <= 2
    for m in MACHINES:
        tm = inv.machine == m
        src_dom = ~tm & early
        role = pd.Series("unused", index=inv.index, dtype=object)
        cell = pd.Series("", index=inv.index, dtype=object)
        sg = src_dom & (inv.y == 0)
        role[sg] = strat_assign(inv[sg], {"train": .56, "val": .14, "test": .30},
                                ["machine", "period", "op"], rng)
        role[src_dom & (inv.y == 1)] = "test"
        cell[src_dom & (role == "test")] = "ID"
        for name, mask in {"tempo": ~tm & ~early, "macchina": tm & early,
                           "macchina+tempo": tm & ~early}.items():
            role[mask] = "test"
            cell[mask] = name
        out.append(frame(inv, "S4_factorial", f"heldout_{m}", role, cell=cell))
    return out


def s5_tnani(inv, rng):
    """Approssimazione degli split di Tnani 2022, Fig. 10 (proporzioni non
    leggibili con precisione: si usa 70/10/20 per i domini misti).
    I NOK dei domini misti sono divisi come i good (split pensati per il
    supervisionato)."""
    out = []
    mixed = {"train": .7, "val": .1, "test": .2}

    def assign_mixed(sub):
        # good stratificati per macchina x periodo x OP; NOK solo per macchina
        # (strati più fini da 1-2 NOK finirebbero tutti in train)
        r = pd.Series(index=sub.index, dtype=object)
        g, b = sub.y == 0, sub.y == 1
        r[g] = strat_assign(sub[g], mixed, ["machine", "period", "op"], rng)
        if b.any():
            r[b] = strat_assign(sub[b], mixed, ["machine"], rng)
        return r

    # (a) per macchina: M03 tutta in test
    role = pd.Series("test", index=inv.index, dtype=object)
    mix = inv.machine != "M03"
    role[mix] = assign_mixed(inv[mix])
    out.append(frame(inv, "S5_tnani", "a_machine", role))
    # (b) per periodo: Feb_2019 test, Aug_2020 val
    role = pd.Series("", index=inv.index, dtype=object)
    role[inv.period == "Feb_2019"] = "test"
    role[inv.period == "Aug_2020"] = "val"
    mix = ~inv.period.isin(["Feb_2019", "Aug_2020"])
    role[mix] = assign_mixed(inv[mix])
    out.append(frame(inv, "S5_tnani", "b_time", role))
    # (c) per OP: OP02, OP06, OP12 test; OP03 val
    role = pd.Series("", index=inv.index, dtype=object)
    role[inv.op.isin(["OP02", "OP06", "OP12"])] = "test"
    role[inv.op == "OP03"] = "val"
    mix = ~inv.op.isin(["OP02", "OP06", "OP12", "OP03"])
    role[mix] = assign_mixed(inv[mix])
    out.append(frame(inv, "S5_tnani", "c_operation", role))
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv").sort_values("rec_id").reset_index(drop=True)
    assert len(inv) == 1702 and inv.rec_id.is_unique
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    gens = {"S0_random": s0_random, "S1_lomo": s1_lomo, "S2_lopo": s2_lopo,
            "S3_forward": s3_forward, "S4_factorial": s4_factorial, "S5_tnani": s5_tnani}
    manifest, summary = [], []
    for name, gen in gens.items():
        df = pd.concat(gen(inv, rng), ignore_index=True)
        # controlli
        assert df.role.isin(["train", "val", "test", "source_nok", "unused"]).all()
        for fold, f in df.groupby("fold"):
            assert len(f) == 1702 and f.rec_id.is_unique, (name, fold)
            if name != "S5_tnani":
                assert (f[f.role.isin(["train", "val"])].label == "good").all(), (name, fold)
        path = OUT / f"{name}.csv"
        df.to_csv(path, index=False, lineterminator="\n")
        manifest.append(dict(file=path.name, sha256=sha256(path), n_rows=len(df),
                             n_folds=df.fold.nunique()))
        s = df.assign(bad=df.label == "bad").groupby(["split", "fold", "role"] + (
            ["cell"] if "cell" in df else [])).agg(n=("rec_id", "size"), n_bad=("bad", "sum")).reset_index()
        summary.append(s)
    inv_path = ROOT / "risultati" / "inventario.csv"
    manifest.append(dict(file="../risultati/inventario.csv", sha256=sha256(inv_path),
                         n_rows=len(inv), n_folds=0))
    pd.DataFrame(manifest).to_csv(OUT / "MANIFEST.csv", index=False, lineterminator="\n")
    summ = pd.concat(summary, ignore_index=True)
    summ["cell"] = summ.get("cell", pd.Series(dtype=object)).fillna("")
    summ.to_csv(OUT / "riepilogo_split.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 200)
    print(summ[summ.role != "unused"].to_string(index=False))


if __name__ == "__main__":
    main()
