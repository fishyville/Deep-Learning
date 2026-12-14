"""Copy the final model out of the experiment folder (run once, from the Model Testing environment).

  python tools/export_models.py ["D:/Deep Learning/Model Testing"]

Writes to models/:
  cnn_fold{0..4}.safetensors   the 5 CNN members (weights + the mel-band mean/std of each member's own
                               training songs, computed with the training code itself), ~2.3 MB each
  model_info.json              genres, preprocessing, architecture, training settings, per-member and final scores
(The demo songs in samples/ come from tools/make_samples.py.)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
EXP = "cnn_v1_best"


def main():
    mt = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / "Model Testing")
    sys.path.insert(0, str(mt / "src"))
    import gpu                                    # Model Testing/src: the training code
    from dataset import MelData, load_split

    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    device = gpu.setup(42)
    split = pd.read_csv(mt / "splits" / "protocol_A.csv")
    pool = split[split.split != "test"]
    folds = pd.read_csv(mt / "reports" / "test" / "test_folds.csv")
    members = []
    for k in range(5):
        run = mt / "runs" / f"{EXP}_fold{k}_s42"
        ck = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        cfg = ck["config"]
        assert cfg["fold"] == k and cfg["model"] == "cnn"
        data = MelData(load_split(cfg.get("protocol", "A"), k), device, crop=cfg["crop_frames"],
                       crops_per_clip=cfg["crops_per_clip"])          # exactly as in training / test_eval.py
        sd = {n: t.contiguous() for n, t in ck["state_dict"].items()}
        sd["mel_mean"] = data.mean.reshape(-1, 1).float().cpu().contiguous()
        sd["mel_std"] = data.std.reshape(-1, 1).float().cpu().contiguous()
        save_file(sd, out / f"cnn_fold{k}.safetensors", metadata={"experiment": EXP, "fold": str(k)})
        del data
        s = json.loads((run / "summary.json").read_text())
        t = folds[(folds.experiment == EXP) & (folds.fold == k)].iloc[0]
        members.append({"file": f"cnn_fold{k}.safetensors", "fold": k,
                        "train_clips": int((pool.cv_fold != k).sum()), "val_clips": int((pool.cv_fold == k).sum()),
                        "best_epoch": s["best_epoch"], "val_f1": round(s["val_f1"], 4),
                        "test_f1": round(float(t.test_f1), 4)})
        print(f"fold {k}: exported ({members[-1]})")

    cv = pd.read_csv(mt / "reports" / "cv_summary.csv", index_col=0).loc[EXP]
    te = pd.read_csv(mt / "reports" / "test" / "test_summary.csv", index_col=0).loc[EXP]
    hp = yaml.safe_load((mt / "tuning" / "cnn_v1" / "best_config.yaml").read_text())
    info = {
        "name": "Own CNN, 5-model ensemble (GTZAN genre classifier)",
        "genres": ["blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock"],
        "preprocessing": {"sample_rate": 22050, "loudness_rms_db": -20.0,
                          "features": "128-band log-mel spectrogram (librosa, n_fft 2048, hop 512, power_to_db)",
                          "window_frames": hp["crop_frames"], "window_seconds": round(hp["crop_frames"] * 512 / 22050, 2),
                          "window_hop_frames": 64, "normalisation": "per mel band, mean/std of each member's training songs"},
        "architecture": {"base_channels": hp["cnn"]["base"], "conv_dropout": hp["cnn"]["conv_dropout"],
                         "head_dropout": hp["cnn"]["head_dropout"], "trainable_params": int(cv.params),
                         "layers": "4 conv blocks (32, 64, 128, 256 channels; 3x3 conv, BatchNorm, ReLU, 2x2 max-pool, "
                                   "dropout), global average + max pooling, dropout, linear"},
        "training": {k: hp[k] for k in ("epochs", "batch", "lr", "weight_decay", "label_smoothing", "patience",
                                        "crops_per_clip")}
                    | {"augmentation": hp["aug"], "init": "random (trained from scratch)",
                       "hyperparameter_search": "Optuna TPE, study cnn_v1 (fixed tuning split), confirmed with 5-fold CV"},
        "data": {"dataset": "GTZAN genres_original (.wav only)", "train_val_clips": int(len(pool)),
                 "test_clips": int((split.split == "test").sum()), "cv_folds": 5},
        "members": members,
        "results": {"cv_val_macro_f1_mean": round(float(cv.val_f1_mean), 4),
                    "cv_val_macro_f1_std": round(float(cv.val_f1_std), 4),
                    "test_macro_f1_single_mean": round(float(te.test_f1_single_mean), 4),
                    "test_macro_f1_single_std": round(float(te.test_f1_single_std), 4),
                    "test_macro_f1_ensemble": round(float(te.test_f1_ensemble), 4),
                    "test_macro_f1_ensemble_ci95": [round(float(te.test_f1_ci_low), 4),
                                                    round(float(te.test_f1_ci_high), 4)],
                    "test_accuracy_ensemble": round(float(te.test_acc_ensemble), 4)},
    }
    (out / "model_info.json").write_text(json.dumps(info, indent=2))
    print("wrote models/model_info.json")


if __name__ == "__main__":
    main()
