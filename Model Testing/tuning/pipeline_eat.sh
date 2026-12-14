#!/bin/bash
# EfficientAT mn10: 1) probe 5-fold CV, 2) Optuna fine-tune search, 3) best fine-tune 5-fold CV, 4) locked test
set -e
cd "/d/Deep Learning/Model Testing"
PY=.venv/Scripts/python
echo "[$(date '+%H:%M')] step 1: EfficientAT probe 5-fold CV"
$PY src/run_cv.py configs/m4_eat_probe.yaml
echo "[$(date '+%H:%M')] step 2: EfficientAT fine-tune Optuna search"
$PY src/tune.py configs/tune_eat_ft.yaml --trials 25 --hours 2.5
echo "[$(date '+%H:%M')] step 3: EfficientAT best fine-tune 5-fold CV"
$PY src/run_cv.py tuning/eat_ft_v1/best_config.yaml
echo "[$(date '+%H:%M')] step 4: locked test set"
$PY src/test_eval.py m4_eat_probe eat_ft_v1_best
echo "[$(date '+%H:%M')] all done"
