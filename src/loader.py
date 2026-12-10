"""Loader indipendente per il Bosch CNC Machining Dataset.

Non usa né importa codice del repository `dati/CNC_Machining`: legge i file
.h5 con h5py e ricava i metadati dal percorso
`data/<Mxx>/<OPxx>/<good|bad>/<Mxx>_<Mese>_<Anno>_<OPxx>_<nnn>.h5`.

Attenzione: la numerazione `nnn` riparte da 000 sia in `good/` sia in `bad/`,
quindi il nome del file da solo NON identifica una registrazione. L'identificativo
univoco (`rec_id`) include l'etichetta: `M01_Aug_2019_OP01_good_000`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dati" / "CNC_Machining" / "data"
FS = 2000  # Hz, accelerometro Bosch CISS (Tnani et al. 2022)

# Ordine cronologico dei periodi (ogni etichetta copre i 6 mesi precedenti)
PERIODS = ["Feb_2019", "Aug_2019", "Feb_2020", "Aug_2020", "Feb_2021", "Aug_2021"]
PERIOD_INDEX = {p: i for i, p in enumerate(PERIODS)}
MACHINES = ["M01", "M02", "M03"]
OPS = [f"OP{i:02d}" for i in range(15)]

_NAME_RE = re.compile(r"^(M0\d)_(Feb|Aug)_(\d{4})_(OP\d{2})_(\d{3})\.h5$")


@dataclass(frozen=True)
class Record:
    rec_id: str
    machine: str
    op: str
    period: str
    label: str  # "good" | "bad"
    idx: int
    path: Path

    @property
    def y(self) -> int:
        return int(self.label == "bad")

    @property
    def relpath(self) -> str:
        return self.path.relative_to(DATA_DIR).as_posix()


def list_records(data_dir: Path = DATA_DIR) -> list[Record]:
    """Elenca tutte le registrazioni, controllando la coerenza percorso/nome."""
    recs = []
    for p in sorted(data_dir.glob("M0*/OP*/*/*.h5")):
        machine_dir, op_dir, label = p.parts[-4], p.parts[-3], p.parts[-2]
        m = _NAME_RE.match(p.name)
        if m is None:
            raise ValueError(f"Nome file inatteso: {p}")
        machine, mon, year, op, idx = m.groups()
        if machine != machine_dir or op != op_dir or label not in ("good", "bad"):
            raise ValueError(f"Percorso incoerente con il nome: {p}")
        period = f"{mon}_{year}"
        recs.append(Record(
            rec_id=f"{machine}_{period}_{op}_{label}_{idx}",
            machine=machine, op=op, period=period, label=label,
            idx=int(idx), path=p,
        ))
    ids = [r.rec_id for r in recs]
    if len(set(ids)) != len(ids):
        raise ValueError("rec_id non univoci")
    return recs


def h5_structure(path: Path) -> dict:
    """Descrive dataset e attributi presenti nel file (per cercare metadati)."""
    out = {"datasets": {}, "attrs": {}}
    with h5py.File(path, "r") as f:
        out["attrs"] = {k: f.attrs[k] for k in f.attrs}

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                out["datasets"][name] = (obj.shape, str(obj.dtype), dict(obj.attrs))
            else:
                out["attrs"][name] = dict(obj.attrs)
        f.visititems(visit)
    return out


def load_signal(path: Path | Record) -> np.ndarray:
    """Restituisce l'array (n_campioni, 3) float64: assi X, Y, Z."""
    if isinstance(path, Record):
        path = path.path
    with h5py.File(path, "r") as f:
        keys = list(f.keys())
        if len(keys) != 1:
            raise ValueError(f"{path}: attesi 1 dataset, trovati {keys}")
        x = np.asarray(f[keys[0]][()], dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError(f"{path}: forma inattesa {x.shape}")
    return x
