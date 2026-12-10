# Length-blind evaluation on the Bosch CNC Machining Dataset

Code, frozen splits and results for the paper

> F. M. Bono, S. Cinquemani. *Shortcuts, Shifts and False Alarms in Semi-Supervised Vibration Anomaly Detection on the Bosch CNC Machining Dataset.* Submitted to the International Journal of Prognostics and Health Management.

Recording length is a near-perfect label shortcut in the Bosch CNC Machining Dataset (duration alone reaches AUROC 0.985). This repository provides a length-blind, recording-level protocol, the frozen splits for in-distribution, cross-machine, cross-period and factorial (machine × time) evaluation, and the code that produces every number, table and figure in the paper.

## Contents

```
splits/            frozen splits S0–S5 and MANIFEST.csv with SHA-256 hashes
src/               loader, features, detectors, adaptation, tests, tables and figures
scripts/           helper shell script for the exploratory analyses
risultati/         aggregated results behind the tables and figures
paper/latex, fig/  output folders for the generated tables and figures
```

File, folder and column names and code comments are in Italian; they are kept as they were when the analyses were run. The main terms are: `risultati` = results, `metriche` = metrics, `riepilogo` = summary, `adattamento` = adaptation, `sensibilita` = sensitivity, `esplorative` = exploratory, `revisione` = additional analyses, `scorciatoie` = shortcuts, `inventario` = inventory, `macchina` / `tempo` = machine / time.

## Data

The dataset is not included. Download it from its authors (CC-BY-4.0) and place it so that the `.h5` files are under `dati/CNC_Machining/data/<M01|M02|M03>/<OPxx>/<good|bad>/`:

```
git clone https://github.com/boschresearch/CNC_Machining dati/CNC_Machining
```

`src/inventario.py` rebuilds `risultati/inventario.csv`; its SHA-256 must match the last line of `splits/MANIFEST.csv` (the inventory was written on Windows, so the hash refers to the file with CRLF line endings; compare after converting line endings if you regenerate it elsewhere).

## Environment

Python 3.11; a CUDA GPU is needed for the deep models and the GPU implementation of VMD.

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Linux/macOS: .venv/bin/python
```

## Splits

Every split file contains, for each fold, all 1702 recordings with columns `split, fold, rec_id, machine, op, period, label, role` (plus `cell` in S4). The unit is the recording; `rec_id` includes the label because file numbering restarts in `good/` and `bad/`. Roles: `train` and `val` (source goods only), `test`, `source_nok` (source anomalies, used only by the supervised reference) and `unused`.

| Id | File | Folds | Purpose |
|---|---|---|---|
| S0 | `S0_random.csv` | 5 repetitions | in-distribution reference |
| S1 | `S1_lomo.csv` | leave one machine out | cross-machine |
| S2 | `S2_lopo.csv` | leave one period out | cross-period |
| S3 | `S3_forward.csv` | expanding window, all machines and per machine | forward in time |
| S4 | `S4_factorial.csv` | one held-out machine per fold, cells `ID`, `tempo`, `macchina`, `macchina+tempo` | machine × time decomposition |
| S5 | `S5_tnani.csv` | machine, time and operation folds | approximation of the splits of the dataset paper (Tnani et al., 2022) |

`src/make_splits.py` regenerates the files from the inventory (seed `20261207`); the hashes in `MANIFEST.csv` must match.

## Reproducing the results

Run from the repository root, one GPU job at a time. Each script documents its inputs and outputs in its docstring; large intermediate files (windows, features, raw scores) go to `risultati/cache/`, which is not tracked.

1. **Inventory, splits and shortcuts:** `src/inventario.py`, `src/make_splits.py`, `src/scorciatoie.py`.
2. **Features and windows:** `src/features.py`, `src/windows_cache.py`, `src/vmd_torch.py` (or the CPU version `src/vmd_features.py`).
3. **Detectors:**
   - classical: `src/run_classic.py --cond N1 N0`, then `--cond VMD N1+VMD`; `--tn` and `--coral` for feature-level adaptation;
   - deep (five seeds each): `src/run_deep.py --seeds 0 1 2 3 4`, `src/run_deep2.py --seeds 0 1 2 3 4` (USAD, PatchCore), `src/run_dtw_erm.py dtw|erm --seeds 0 1 2 3 4`;
   - AdaBN variant of the deep models: `src/run_adabn.py`, then `--riepilogo`.
   - spectral-shape detector with within-unit covariance (SWC, `OBR` in the code): `src/run_obr.py feat`, `dev` (S2 and S3 only), then `final --lam 0.5`;
4. **Adaptation and summaries:** `src/adapt.py`, `src/summarize.py`.
5. **Confirmatory tests H2–H5:** `src/tests_formali.py`.
6. **Sensitivity analyses:** `src/sensitivity.py feats|classic|compare|n3|rumore`.
7. **Exploratory analyses with confirmation splits:** `scripts/run_e1.sh`, `src/explore.py`, `src/explore_ens.py`, `src/explore_e2.py`, `src/deep_epochs.py`, `src/deep_e2.py`.
8. **Additional analyses:** `src/revisione.py kcausale|lotti|soglia|spearman|pooling|misto`.
9. **Tables and figures:** `src/paper_tables.py`, `src/figures.py`, `src/audit_table.py`.

Deep-model results vary slightly across GPUs and library versions; the paper reports means over seeds.

## License

Code: MIT (see `LICENSE`). Splits and results: CC-BY-4.0 (see `LICENSE-DATA`), like the dataset they derive from.

## Citation

If you use the splits or the protocol, please cite the paper above and the dataset:

> M.-A. Tnani, M. Feil, K. Diepold. Smart Data Collection System for Brownfield CNC Milling Machines: A New Benchmark Dataset for Data-Driven Machine Monitoring. *Procedia CIRP* 107, 131–136, 2022.
