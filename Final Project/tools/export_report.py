"""Copy the experiment results the app shows in its "Results" tab into models/report.json.

  python tools/export_report.py ["D:/Deep Learning/Model Testing"]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINAL = "cnn_v1_best"
ROLE = {"m0_mlp": ("Baseline MLP", "hand-crafted features", "M0"),
        "m1_cnn_noaug": ("CNN, hand-tuned", "from scratch", "M1"),
        "m1_cnn_aug": ("CNN + augmentation, hand-tuned", "from scratch", "M1"),
        "cnn_v1_best": ("CNN, Optuna-tuned", "from scratch", "M1"),
        "m2_ast_probe": ("AST, frozen + linear head", "pretrained", "M2"),
        "m2_ast_ft": ("AST fine-tuned, first settings", "pretrained", "M2"),
        "ast_ft_v1_best": ("AST fine-tuned, Optuna-tuned", "pretrained", "M2"),
        "m3_panns_probe": ("PANNs CNN14, frozen + linear head", "pretrained", "M3"),
        "panns_ft_v1_best": ("PANNs CNN14 fine-tuned, Optuna-tuned", "pretrained", "M3"),
        "m4_eat_probe": ("EfficientAT, frozen + linear head", "pretrained", "M4"),
        "eat_ft_v1_best": ("EfficientAT fine-tuned, Optuna-tuned", "pretrained", "M4"),
        "m5_mert_probe": ("MERT, frozen + linear head", "pretrained", "M5"),
        "mert_ft_v1_best": ("MERT fine-tuned, Optuna-tuned", "pretrained", "M5")}


def main():
    mt = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / "Model Testing")
    cv = pd.read_csv(mt / "reports" / "cv_summary.csv", index_col=0)
    te = pd.read_csv(mt / "reports" / "test" / "test_summary.csv", index_col=0)
    pc = pd.read_csv(mt / "reports" / "test" / "test_per_class_f1.csv", index_col=0)
    models = []
    for exp, (name, kind, group) in ROLE.items():
        c, t = cv.loc[exp], te.loc[exp]
        models.append({"experiment": exp, "name": name, "kind": kind, "group": group, "final": exp == FINAL,
                       "trainable_params": int(c.params), "minutes_per_fold": round(float(c.train_min_per_fold), 1),
                       "cv_f1": round(float(c.val_f1_mean), 4), "cv_f1_std": round(float(c.val_f1_std), 4),
                       "cv_gap": round(float(c.gap_f1_mean), 4),
                       "test_f1_single": round(float(t.test_f1_single_mean), 4),
                       "test_f1_ensemble": round(float(t.test_f1_ensemble), 4),
                       "test_f1_ci": [round(float(t.test_f1_ci_low), 4), round(float(t.test_f1_ci_high), 4)]})
    report = {"models": models,
              "final_per_class_test_f1": {g: round(float(v), 4) for g, v in pc.loc[FINAL].items()},
              "final_test_confusion": json.loads((mt / "reports" / "test" / f"confusion_{FINAL}.json").read_text())}
    (ROOT / "models" / "report.json").write_text(json.dumps(report, indent=2))
    print(f"wrote models/report.json ({len(models)} models)")


if __name__ == "__main__":
    main()
