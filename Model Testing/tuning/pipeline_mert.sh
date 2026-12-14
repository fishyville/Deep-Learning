#!/bin/bash
# MERT-v1-95M: waits for the EfficientAT pipeline to finish (one GPU job at a time), then
# 1) probe 5-fold CV, 2) Optuna fine-tune search, 3) best fine-tune 5-fold CV, 4) locked test set
cd "/d/Deep Learning/Model Testing"
until grep -q "all done" tuning/pipeline_eat_log.txt; do
    if grep -q "Traceback\|CalledProcessError" tuning/pipeline_eat_log.txt; then
        echo "EfficientAT pipeline failed - MERT not started"; exit 1
    fi
    sleep 60
done
set -e
PY=.venv/Scripts/python
echo "[$(date '+%H:%M')] step 1: MERT probe 5-fold CV"
$PY src/run_cv.py configs/m5_mert_probe.yaml
echo "[$(date '+%H:%M')] step 2: MERT fine-tune Optuna search"
$PY src/tune.py configs/tune_mert_ft.yaml --trials 10 --hours 3
echo "[$(date '+%H:%M')] step 3: MERT best fine-tune 5-fold CV"
$PY src/run_cv.py tuning/mert_ft_v1/best_config.yaml
echo "[$(date '+%H:%M')] step 4: locked test set"
$PY src/test_eval.py m5_mert_probe mert_ft_v1_best
echo "[$(date '+%H:%M')] all done"
