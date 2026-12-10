#!/usr/bin/env bash
# Esplorative E1, in sequenza (un solo processo alla volta: niente carichi GPU sovrapposti).
# Ogni passo riprende dai fold già salvati in risultati/cache/explore*_<split>.pkl.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python -I"
LOG=risultati/baseline
$PY src/deep_epochs.py --splits S2_lopo S3_forward        >> $LOG/log_deep_epochs.txt 2>&1
$PY src/explore.py scores --splits S2_lopo S3_forward     >> $LOG/log_explore.txt 2>&1
$PY src/explore.py pos --splits S2_lopo S3_forward        >> $LOG/log_explore_pos.txt 2>&1
$PY src/explore.py eval --splits S2_lopo S3_forward       >  $LOG/log_explore_eval.txt 2>&1
echo "E1 sviluppo completato"
