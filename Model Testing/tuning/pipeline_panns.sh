#!/bin/bash
# PANNs CNN14: 1) linear probe 5-fold CV, 2) Optuna fine-tune search (fixed split; trains the fixed-split
# probe first), 3) best fine-tune 5-fold CV, 4) one-time locked test-set evaluation of both
set -e
cd "/d/Deep Learning/Model Testing"
PY=.venv/Scripts/python
echo "[$(date '+%H:%M')] step 1: PANNs probe 5-fold CV"
$PY src/run_cv.py configs/m3_panns_probe.yaml
echo "[$(date '+%H:%M')] step 2: PANNs fine-tune Optuna search"
$PY src/tune.py configs/tune_panns_ft.yaml --trials 15 --hours 3
echo "[$(date '+%H:%M')] step 3: PANNs best fine-tune 5-fold CV"
$PY src/run_cv.py tuning/panns_ft_v1/best_config.yaml
echo "[$(date '+%H:%M')] step 4: locked test set"
$PY src/test_eval.py m3_panns_probe panns_ft_v1_best
echo "[$(date '+%H:%M')] all done"
