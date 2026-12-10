"""Ri-implementazione di Lee et al., IEEE TIM 2025 (contrastive learning + multiview
augmentation per la domain generalization di serie temporali), semi-supervisionata.

Scelte fissate prima di eseguire.
  viste   x_DI = x + eps_DI * sign(grad_x CE(LSTM_dominio(x), dominio))       eps_DI = 0,001
          x_R  = x + N(0, (eps_R * sigma)^2)  (jitter, sigma per asse)         eps_R  = 0,0005
          x_TA = x - eps_TA * sign(grad_x MSE(TCNAE_i(x), x)), i = dominio di x eps_TA = 0,005
  encoder TCN a 10 blocchi residui (dilatazioni 1..512) con pesi condivisi, predittore
          MLP 64-32-64, stop-gradient; L = L_RDI + L_RTA (coseno negativo, simmetrizzato)
  score   distanza euclidea dal centroide delle rappresentazioni delle finestre `train`
  dominio macchina se il sorgente ne ha almeno due, altrimenti periodo; con un solo
          dominio la vista DI coincide con x (nessun classificatore possibile)

Due modalità:
  --modo N1     protocollo principale: 8 sotto-finestre da 60 campioni equispaziate in
                ciascuna delle K_op finestre N1; scala per asse e per OP; score della
                registrazione = media; z per OP, tau e metriche come gli altri metodi.
                Uscita: metriche_lee_N1.csv, cache/scores_lee_N1.csv
  --modo lee    protocollo dell'articolo, solo S1: finestre da 60 campioni ogni 600
                lungo tutta la registrazione (bordi inclusi), scala globale per asse,
                AUROC per finestra sugli score grezzi; in più AUROC per registrazione.
                Uscita: lee_protocollo_S1.csv

Uso: .venv/Scripts/python -I src/run_lee.py --modo N1 --seeds 0 1 2 3 4 [--splits ...]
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
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import fold_metrics, standardize  # noqa: E402
from features import CACHE  # noqa: E402
from loader import DATA_DIR, ROOT, load_signal  # noqa: E402
from run_classic import SPLITS, expand_cells  # noqa: E402
from run_deep import METRIC_COLS  # noqa: E402

DEV = "cuda"
OUT = ROOT / "risultati" / "baseline"
L = 60
EPOCHS, BATCH, MAX_TRAIN = 50, 64, 25000
PRE_EPOCHS, PRE_BATCH = 5, 256
EPS_DI, EPS_R, EPS_TA = 0.001, 0.0005, 0.005
REV = ROOT / "risultati" / "revisione"
NAME = "Lee2025 (reimpl.)"
torch.backends.cudnn.benchmark = False  # batch di dimensione variabile


class Block(nn.Module):
    def __init__(self, cin, cout, d):
        super().__init__()
        # con d >= L le prese laterali cadono sempre nel padding di zeri: limitare d a L
        # dà un'uscita identica e evita tensori lunghi L + 2d (solo efficienza)
        d = min(d, L)
        self.c1 = nn.Conv1d(cin, cout, 3, padding=d, dilation=d)
        self.c2 = nn.Conv1d(cout, cout, 3, padding=d, dilation=d)
        self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        return F.relu(self.c2(F.relu(self.c1(x))) + self.res(x))


class TCNEnc(nn.Module):
    def __init__(self, ch=64, n=10):
        super().__init__()
        self.f = nn.Sequential(*[Block(3 if i == 0 else ch, ch, 2 ** i) for i in range(n)])

    def forward(self, x):
        return self.f(x).mean(2)


class TCNAE(nn.Module):
    def __init__(self, ch=32, zc=8):
        super().__init__()
        self.enc = nn.Sequential(*[Block(3 if i == 0 else ch, ch, 2 ** i) for i in range(4)],
                                 nn.Conv1d(ch, zc, 1))
        self.dec = nn.Sequential(nn.Conv1d(zc, ch, 1),
                                 *[Block(ch, ch, 2 ** i) for i in range(4)], nn.Conv1d(ch, 3, 1))

    def forward(self, x):
        return self.dec(self.enc(x))


class LSTMClf(nn.Module):
    def __init__(self, n_dom, h=64):
        super().__init__()
        self.lstm = nn.LSTM(3, h, batch_first=True)
        self.out = nn.Linear(h, n_dom)

    def forward(self, x):
        _, (hn, _) = self.lstm(x.transpose(1, 2))
        return self.out(hn[-1])


def batches(n, bs, gen):
    idx = torch.randperm(n, generator=gen)
    for s in range(0, n, bs):
        yield idx[s:s + bs].to(DEV)


def fit(model, Xd, loss_fn, gen, y=None):
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(PRE_EPOCHS):
        for b in batches(len(Xd), PRE_BATCH, gen):
            loss = loss_fn(model(Xd[b]), Xd[b] if y is None else y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def fgsm(model, X, target, loss_fn, bs=4096):
    """sign del gradiente della perdita rispetto all'ingresso, a blocchi."""
    out = torch.empty_like(X)
    # il backward della LSTM cuDNN richiede il modo train: per la LSTM si usa l'implementazione nativa
    with torch.backends.cudnn.flags(enabled=not isinstance(model, LSTMClf)):
        for s in range(0, len(X), bs):
            x = X[s:s + bs].clone().requires_grad_(True)
            loss = loss_fn(model(x), x.detach() if target is None else target[s:s + bs])
            (g,) = torch.autograd.grad(loss, x)
            out[s:s + bs] = g.sign()
    return out


def ncs(p, z):
    return -F.cosine_similarity(p, z.detach(), dim=1).mean()


def train_lee(Xtr, dom, gen):
    """Xtr (n, 3, 60) su GPU, dom (n,) interi su GPU. Restituisce la funzione di score."""
    doms = torch.unique(dom)
    if len(doms) >= 2:
        y = torch.searchsorted(doms, dom)
        clf = fit(LSTMClf(len(doms)).to(DEV), Xtr, F.cross_entropy, gen, y)
        x_di = Xtr + EPS_DI * fgsm(clf, Xtr, y, F.cross_entropy)
    else:
        x_di = Xtr.clone()
    x_ta = torch.empty_like(Xtr)
    for d in doms:
        m = dom == d
        ae = fit(TCNAE().to(DEV), Xtr[m], F.mse_loss, gen)
        x_ta[m] = Xtr[m] - EPS_TA * fgsm(ae, Xtr[m], None, F.mse_loss)
    sigma = Xtr.std((0, 2)).view(1, 3, 1)
    enc, pred = TCNEnc().to(DEV), nn.Sequential(
        nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, 64)).to(DEV)
    opt = torch.optim.Adam([*enc.parameters(), *pred.parameters()], 1e-3, capturable=True)
    # passo di training catturato in un CUDA graph (solo efficienza: stesso calcolo);
    # batch di dimensione fissa, l'ultimo batch incompleto di ogni epoca è scartato
    s_di, s_x, s_ta = (torch.zeros(BATCH, 3, L, device=DEV) for _ in range(3))

    def step():
        xr = s_x + EPS_R * sigma * torch.randn_like(s_x)
        z = enc(torch.cat([s_di, xr, s_ta]))
        p = pred(z)
        zdi, zr, zta = z.chunk(3)
        pdi, pr, pta = p.chunk(3)
        loss = (0.5 * (ncs(pr, zdi) + ncs(pdi, zr))
                + 0.5 * (ncs(pr, zta) + ncs(pta, zr)))
        loss.backward()
        opt.step()

    def load(b):
        s_di.copy_(x_di[b])
        s_x.copy_(Xtr[b])
        s_ta.copy_(x_ta[b])

    it = (b for _ in range(EPOCHS) for b in batches(len(Xtr), BATCH, gen) if len(b) == BATCH)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):  # riscaldamento (3 passi veri) prima della cattura
        for _ in range(3):
            load(next(it))
            opt.zero_grad(set_to_none=True)
            step()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph):
        step()
    for b in it:
        load(b)
        graph.replay()
    torch.cuda.synchronize()
    enc.eval()
    with torch.no_grad():
        c = torch.cat([enc(Xtr[s:s + 8192]) for s in range(0, len(Xtr), 8192)]).mean(0)
    return lambda x: (enc(x) - c).norm(dim=1)


@torch.no_grad()
def score_all(fn, X, idx, bs=8192):
    out = torch.empty(len(idx), device=DEV)
    for s in range(0, len(idx), bs):
        out[s:s + bs] = fn(X[idx[s:s + bs]])
    return out.cpu().numpy()


def dominio(inv_rows: pd.DataFrame) -> np.ndarray:
    key = "machine" if inv_rows.machine.nunique() >= 2 else "period"
    return inv_rows[key].astype("category").cat.codes.values


def prepara_fold(fold_df, row_of):
    fold = fold_df.set_index(fold_df.rec_id.map(row_of).values).sort_index()
    fold.loc[fold.role.isin(["train", "val"]) & (fold.label == "bad"), "role"] = "unused"
    return fold


def modo_n1(seeds, splits, scala="op", tag=""):
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    row_of = pd.Series(inv.index, index=inv.rec_id)
    dur = inv.groupby('op').duration_s.transform(
        lambda v: (v - v.median()) / (1.4826 * (v - v.median()).abs().median()))
    rr4 = np.load(CACHE / "win_N1_rec_row.npy")
    X4 = torch.from_numpy(np.load(CACHE / "win_N1.npy")).to(DEV)
    starts = np.linspace(0, X4.shape[2] - L, 8).astype(int)
    X = torch.stack([X4[:, :, s:s + L] for s in starts], 1).reshape(-1, 3, L)  # 8 per finestra
    w4 = np.repeat(np.arange(len(X4)), 8)
    del X4
    rec_row = rr4[w4]
    op_w = inv.op.values[rec_row]
    out_path, raw_path = OUT / "metriche_lee_N1.csv", CACHE / "scores_lee_N1.csv"
    if tag:   # ablazione (revisione): uscite separate, nessuno score in cache
        out_path, raw_path = REV / f"lee_N1_{tag}.csv", None
    done = set()
    if out_path.exists():
        prev = pd.read_csv(out_path)
        done = set(zip(prev.split, prev.fold, prev.seed))
    for seed in seeds:
        for split in splits:
            sp = pd.read_csv(ROOT / "splits" / f"{split}.csv")
            for fold_id, fold_df in sp.groupby("fold", sort=False):
                if (split, fold_id, seed) in done:
                    continue
                t0 = time.time()
                fold = prepara_fold(fold_df, row_of)
                role_w = fold.role.reindex(rec_row).values
                tr = np.flatnonzero(role_w == "train")
                assert (inv.label.values[rec_row[tr]] == "good").all()
                scale = torch.ones(len(X), 3, 1, device=DEV)
                glob = X[torch.from_numpy(tr).to(DEV)].std((0, 2))
                for op in np.unique(op_w):
                    m = op_w == op
                    ref = np.flatnonzero(m & (role_w == "train"))
                    sd = (X[torch.from_numpy(ref).to(DEV)].std((0, 2))
                          if len(ref) >= 80 and scala == "op" else glob)
                    scale[torch.from_numpy(np.flatnonzero(m)).to(DEV)] = sd.view(1, 3, 1)
                Xn = X / scale
                del scale
                rng = np.random.default_rng(seed)
                tr_fit = tr if len(tr) <= MAX_TRAIN else np.sort(rng.choice(tr, MAX_TRAIN, False))
                dom = torch.from_numpy(dominio(inv.iloc[rec_row[tr_fit]]).astype(np.int64)).to(DEV)
                torch.manual_seed(seed)
                gen = torch.Generator().manual_seed(seed)
                fn = train_lee(Xn[torch.from_numpy(tr_fit).to(DEV)], dom, gen)
                used = np.flatnonzero(np.isin(role_w, ["train", "val", "test"]))
                sw = score_all(fn, Xn, torch.from_numpy(used).to(DEV))
                del Xn
                s = pd.Series(sw).groupby(rec_row[used]).mean().reindex(fold.index)
                keep = fold.role.isin(["val", "test"])
                if raw_path is not None:
                    pd.DataFrame({"cond": "N1", "split": split, "fold": fold_id, "method": NAME,
                                  "seed": seed, "rec_row": fold.index[keep],
                                  "score": s[keep].values}).to_csv(
                        raw_path, mode="a", header=not raw_path.exists(), index=False,
                        float_format="%.6g")
                z = standardize(s, fold)
                rows = [dict(cond="N1", split=split, fold=fold_id, cell=cell, method=NAME,
                             seed=seed, **fold_metrics(z, fv, dur))
                        for cell, fv in expand_cells(split, fold)]
                pd.DataFrame(rows).reindex(columns=METRIC_COLS).to_csv(
                    out_path, mode="a", header=not out_path.exists(), index=False,
                    float_format="%.4f")
                print(f"seed{seed} {split} {fold_id}: AUROC {rows[0].get('auroc', np.nan):.3f} "
                      f"FPR {rows[0]['fpr_tau']:.3f} ({time.time() - t0:.0f}s)", flush=True)
                torch.cuda.empty_cache()


def finestre_intere(passo=600):
    """Finestre da 60 campioni ogni `passo` lungo tutta la registrazione (cache)."""
    suf = "" if passo == 600 else f"_p{passo}"
    p, pr = CACHE / f"win60_full{suf}.npy", CACHE / f"win60_full{suf}_rec_row.npy"
    if p.exists():
        return np.load(p), np.load(pr)
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    ws, rr = [], []
    for i, r in inv.iterrows():
        x = load_signal(DATA_DIR / r.relpath).astype(np.float32)   # (n, 3)
        st = np.arange(0, len(x) - L + 1, passo)
        ws.append(np.stack([x[s:s + L].T for s in st]))
        rr.append(np.full(len(st), i, np.int32))
    W, R = np.concatenate(ws), np.concatenate(rr)
    np.save(p, W)
    np.save(pr, R)
    return W, R


def modo_lee(seeds, scala="glob", passo=600, tag=""):
    inv = pd.read_csv(ROOT / "risultati" / "inventario.csv")
    row_of = pd.Series(inv.index, index=inv.rec_id)
    W, rec_row = finestre_intere(passo)
    X = torch.from_numpy(W).to(DEV)
    del W
    sp = pd.read_csv(ROOT / "splits" / "S1_lomo.csv")
    out = OUT / "lee_protocollo_S1.csv" if not tag else REV / f"lee_protocollo_{tag}.csv"
    rows = []
    for seed in seeds:
        for fold_id, fold_df in sp.groupby("fold", sort=False):
            t0 = time.time()
            fold = prepara_fold(fold_df, row_of)
            role_w = fold.role.reindex(rec_row).values
            tr = np.flatnonzero(role_w == "train")
            mu = X[torch.from_numpy(tr).to(DEV)].mean((0, 2)).view(1, 3, 1)
            sd = X[torch.from_numpy(tr).to(DEV)].std((0, 2)).view(1, 3, 1)
            Xn = (X - mu) / sd
            if scala == "op":   # ablazione: scala per asse e per OP dai train
                op_w = inv.op.values[rec_row]
                for op in np.unique(op_w):
                    m = op_w == op
                    ref = np.flatnonzero(m & (role_w == "train"))
                    if len(ref) >= 80:
                        idx = torch.from_numpy(np.flatnonzero(m)).to(DEV)
                        r_ = torch.from_numpy(ref).to(DEV)
                        Xn[idx] = (X[idx] - X[r_].mean((0, 2)).view(1, 3, 1)) / X[r_].std((0, 2)).view(1, 3, 1)
            rng = np.random.default_rng(seed)
            tr_fit = tr if len(tr) <= MAX_TRAIN else np.sort(rng.choice(tr, MAX_TRAIN, False))
            dom = torch.from_numpy(dominio(inv.iloc[rec_row[tr_fit]]).astype(np.int64)).to(DEV)
            torch.manual_seed(seed)
            gen = torch.Generator().manual_seed(seed)
            fn = train_lee(Xn[torch.from_numpy(tr_fit).to(DEV)], dom, gen)
            te = np.flatnonzero(role_w == "test")
            sw = score_all(fn, Xn, torch.from_numpy(te).to(DEV))
            yw = (inv.label.values[rec_row[te]] == "bad").astype(int)
            df = pd.DataFrame({"r": rec_row[te], "s": sw, "y": yw})
            g = df.groupby("r").agg(s=("s", "mean"), y=("y", "first"))
            rows.append(dict(seed=seed, fold=fold_id, n_win=len(te),
                             auroc_finestra=roc_auc_score(yw, sw),
                             auroc_registrazione=roc_auc_score(g.y, g.s),
                             auroc_durata_registrazione=roc_auc_score(
                                 g.y, -inv.duration_s.values[g.index])))
            print(rows[-1], f"({time.time() - t0:.0f}s)", flush=True)
            del Xn
            torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.4f")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=["N1", "lee"], default="N1")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--scala", choices=["op", "glob"], default=None, help="ablazione")
    ap.add_argument("--eps-mult", type=float, default=1.0, help="ablazione: moltiplica i tre eps")
    ap.add_argument("--passo", type=int, default=600, help="ablazione, modo lee")
    ap.add_argument("--tag", default="", help="ablazione: uscite in risultati/revisione/")
    a = ap.parse_args()
    EPOCHS = a.epochs
    EPS_DI, EPS_R, EPS_TA = EPS_DI * a.eps_mult, EPS_R * a.eps_mult, EPS_TA * a.eps_mult
    if a.modo == "N1":
        modo_n1(a.seeds, a.splits, a.scala or "op", a.tag)
    else:
        modo_lee(a.seeds, a.scala or "glob", a.passo, a.tag)
