# Frozen splits

Generated on 7 December 2026 by `src/make_splits.py` (seed `20261207`) from `risultati/inventario.csv`, and frozen before any detector was run. `MANIFEST.csv` gives the SHA-256 hash of every split file and of the inventory; a new run of `make_splits.py` produces identical files. Counts per fold, role and cell are in `riepilogo_split.csv`.

## Common rules

- **Unit = recording** (`rec_id`, 1702 in total). All windows of a recording keep the role of the recording.
- **Identifier.** File numbering restarts at `000` in both `good/` and `bad/` (`M01_Aug_2019_OP01_000.h5` exists in both), so `rec_id` includes the label, e.g. `M01_Aug_2019_OP01_good_000`.
- **Format.** Each file lists, for each fold, all 1702 recordings with columns `split, fold, rec_id, machine, op, period, label, role` (plus `cell` in S4).
- **Roles:** `train` (source goods for training), `val` (held-out source goods for model selection and for the threshold), `test`, `source_nok` (source anomalies, never used by one-class training; only for the supervised reference) and `unused`.
- **Validation:** 20% of the source goods, stratified by machine × period × operation; strata with a single file go to `train`.
- **No anomalies in one-class training:** in S0–S4, `train` and `val` contain only goods.
- **Test cells without anomalies stay in the test** and measure only the false-alarm rate (Feb_2020, Aug_2020, and the operations of M03 without anomalies).

## Splits

| Id | File | Folds | Train / val | Test |
|---|---|---|---|---|
| S0 | `S0_random.csv` | 5 repetitions (`rep0..4`) | 60% / 10% of the goods, stratified by machine × period × operation | 30% of the goods and all 70 anomalies |
| S1 | `S1_lomo.csv` | `target_M01/M02/M03` | goods of the other two machines (80/20) | the whole target machine |
| S2 | `S2_lopo.csv` | 6 target periods | goods of the other five periods | the whole target period |
| S3 | `S3_forward.csv` | 18 folds `<scope>_to_<period>` | goods of the periods up to t (expanding window) | period t+1; `scope` is `all` or a single machine; folds with an empty train or test set are skipped |
| S4 | `S4_factorial.csv` | `heldout_M01/M02/M03` | goods of the two source machines, Feb_2019–Feb_2020 (56% train, 14% val) | four cells in `cell` |
| S5 | `S5_tnani.csv` | `a_machine`, `b_time`, `c_operation` | see below | see below |

**S4 cells.** The time boundary lies between Feb_2020 and Aug_2020.

| Cell | Content |
|---|---|
| `ID` | 30% of the source goods held out, plus the source anomalies |
| `tempo` | same machines, Aug_2020–Aug_2021 |
| `macchina` | held-out machine, Feb_2019–Feb_2020 |
| `macchina+tempo` | held-out machine, Aug_2020–Aug_2021 |

Anomalies per cell (ID / tempo / macchina / macchina+tempo): `heldout_M01` 27 / 9 / 26 / 8, `heldout_M02` 29 / 14 / 24 / 3, `heldout_M03` 50 / 11 / 3 / 6. Cells with three anomalies should not be read alone.

**S5** approximates Fig. 10 of the dataset paper (Tnani et al., 2022). The figure does not give exact proportions, so the "mixed" domains are split 70/10/20 (train/val/test), with anomalies split like the goods (stratified by machine only); one-class methods ignore anomalies with role `train`.

| Fold | Test | Val | Mixed (70/10/20) |
|---|---|---|---|
| `a_machine` | all of M03 | — | M01, M02 |
| `b_time` | all of Feb_2019 | all of Aug_2020 | Aug_2019, Feb_2020, Feb_2021, Aug_2021 |
| `c_operation` | OP02, OP06, OP12 | OP03 | the other operations |
