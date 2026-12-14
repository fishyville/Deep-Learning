#!/bin/bash
# 1) AST tuned config -> 5-fold CV, 2) CNN Optuna search (30 trials), 3) CNN best config -> 5-fold CV
set -e
cd "/d/Deep Learning/Model Testing"
PY=.venv/Scripts/python
echo "[$(date '+%H:%M')] step 1: AST 5-fold CV"
$PY src/run_cv.py tuning/ast_ft_v1/best_config.yaml
echo "[$(date '+%H:%M')] step 2: CNN Optuna search"
$PY src/tune.py configs/tune_cnn.yaml --trials 30 --hours 3
echo "[$(date '+%H:%M')] step 3: CNN best 5-fold CV"
$PY src/run_cv.py tuning/cnn_v1/best_config.yaml
echo "[$(date '+%H:%M')] all done"
