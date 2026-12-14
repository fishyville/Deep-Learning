"""Hyperparameter search with Optuna (TPE sampler + median pruning). The test set is never used.

  .venv/Scripts/python src/tune.py configs/tune_cnn.yaml --trials 30            # run / resume a study
  .venv/Scripts/python src/tune.py configs/tune_cnn.yaml --trials 30 --hours 2  # stop after 2 h
  .venv/Scripts/python src/tune.py configs/tune_cnn.yaml --report               # only rebuild the report

How it works
  * Every trial trains the base config with some settings changed (the `space` in the tune YAML) on the
    fixed train/val split, and scores it by the best clip-level val macro-F1 (early stopping as usual).
  * TPE picks each new trial's settings from the results so far. The median pruner stops a trial early
    when its val F1 is below the median of earlier trials at the same epoch.
  * The study lives in tuning/optuna.db (SQLite), so an interrupted search can be resumed.
  * Output in tuning/<study>/: trials.csv, best_config.yaml (ready for run_cv.py), history/importance
    plots, log.txt. Afterwards confirm the winner with 5-fold CV:
        .venv/Scripts/python src/run_cv.py tuning/<study>/best_config.yaml

Tune YAML keys: study, base (config path), fold (-1 = fixed split), seed, overrides (fixed changes),
prepare (config to train first if base.init_from is missing), pruner {startup_trials, warmup_epochs},
space {param: spec}, presets {param: {choice: {cfg changes}}}.
Space spec: {type: float|int, low, high, log} or {type: categorical, choices: [...]}. Dotted names
(cnn.base) set nested keys; a categorical param listed under `presets` merges that preset's dict instead.
"""
from __future__ import annotations

import argparse
import copy
import gc
import math
import sys
import time
import warnings
from pathlib import Path

import optuna
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import train  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TUNING = ROOT / "tuning"
STORAGE = f"sqlite:///{(TUNING / 'optuna.db').as_posix()}"


def set_path(cfg: dict, dotted: str, value):
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def merge(cfg: dict, changes: dict):
    for k, v in changes.items():
        if isinstance(v, dict) and v and isinstance(cfg.get(k), dict):
            merge(cfg[k], v)
        else:
            cfg[k] = copy.deepcopy(v)


def suggest(trial: optuna.Trial, name: str, spec: dict):
    t = spec["type"]
    if t == "float":
        return trial.suggest_float(name, float(spec["low"]), float(spec["high"]), log=spec.get("log", False))
    if t == "int":
        return trial.suggest_int(name, int(spec["low"]), int(spec["high"]), log=spec.get("log", False))
    if t == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    raise ValueError(f"unknown type {t} for {name}")


def build_cfg(tcfg: dict, params: dict) -> dict:
    """Base config + fixed overrides + the trial's parameters."""
    cfg = yaml.safe_load((ROOT / tcfg["base"]).read_text())
    merge(cfg, tcfg.get("overrides", {}) or {})
    presets = tcfg.get("presets", {}) or {}
    for name, value in params.items():
        if name in presets:
            merge(cfg, presets[name][value])
        else:
            set_path(cfg, name, value)
    return cfg


def ensure_prepared(tcfg: dict, log):
    """Fine-tune configs start from a linear probe of the same split: train it once if it is missing."""
    base = yaml.safe_load((ROOT / tcfg["base"]).read_text())
    if not base.get("init_from"):
        return
    fold, seed = tcfg.get("fold", -1), tcfg.get("seed", 42)
    tag = f"_fold{fold}" if fold >= 0 else ""
    ck = ROOT / base["init_from"].format(fold_tag=tag, seed=seed)
    if ck.exists():
        return
    log(f"{ck.relative_to(ROOT)} missing -> training {tcfg['prepare']} first")
    train(yaml.safe_load((ROOT / tcfg["prepare"]).read_text()), fold, seed, log=log)
    gc.collect()
    torch.cuda.empty_cache()


def objective(tcfg: dict, log):
    space = tcfg["space"]
    fold, seed = tcfg.get("fold", -1), tcfg.get("seed", 42)

    def run(trial: optuna.Trial) -> float:
        params = {name: suggest(trial, name, spec) for name, spec in space.items()}
        cfg = build_cfg(tcfg, params)
        log(f"\n--- trial {trial.number}: {params}")
        t0 = time.perf_counter()

        def on_epoch(epoch, best_f1):
            trial.report(best_f1, epoch)
            if trial.should_prune():
                log(f"    pruned at epoch {epoch} (best val F1 so far {best_f1:.3f})")
                raise optuna.TrialPruned()

        try:
            s = train(cfg, fold, seed, name=f"{tcfg['study']}_t{trial.number}", on_epoch=on_epoch,
                      save=False, log=lambda *_: None)
        finally:
            gc.collect()
            torch.cuda.empty_cache()
        minutes = (time.perf_counter() - t0) / 60
        for k in ("train_f1", "val_acc", "val_loss", "gap_f1", "best_epoch", "epochs_run"):
            trial.set_user_attr(k, s[k])
        trial.set_user_attr("minutes", round(minutes, 2))
        log(f"    val F1 {s['val_f1']:.3f} | acc {s['val_acc']:.3f} | train F1 {s['train_f1']:.3f} | "
            f"gap {s['gap_f1']:.3f} | best ep {s['best_epoch']}/{s['epochs_run']} | {minutes:.1f} min")
        return s["val_f1"]

    return run


def report(tcfg: dict, study: optuna.Study, log):
    out = TUNING / tcfg["study"]
    out.mkdir(parents=True, exist_ok=True)
    df = study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs", "duration"))
    df = df.rename(columns=lambda c: c.replace("params_", "").replace("user_attrs_", ""))
    df.sort_values("value", ascending=False).to_csv(out / "trials.csv", index=False)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    states = df.state.value_counts().to_dict()
    log(f"\n{tcfg['study']}: {len(study.trials)} trials {states}")
    if not done:
        return
    best = study.best_trial
    cfg = build_cfg(tcfg, best.params)
    cfg["name"] = f"{tcfg['study']}_best"
    cfg.pop("eval_train_every_epoch", None)                # full runs log train metrics every epoch
    (out / "best_config.yaml").write_text(
        f"# Best of {len(done)} completed Optuna trials (study {tcfg['study']}, trial {best.number}).\n"
        f"# Tuning split: fold {tcfg.get('fold', -1)}, val macro-F1 {best.value:.4f}, "
        f"gap {best.user_attrs.get('gap_f1', math.nan):.3f}\n"
        f"# Params: {best.params}\n" + yaml.safe_dump(cfg, sort_keys=False))
    cols = ["number", "value"] + list(tcfg["space"]) + ["gap_f1", "best_epoch", "minutes"]
    top = df[df.state == "COMPLETE"].sort_values("value", ascending=False)[[c for c in cols if c in df]]
    log("top trials:\n" + top.head(8).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    log(f"best: trial {best.number}, val F1 {best.value:.4f} -> {(out / 'best_config.yaml').relative_to(ROOT)}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from optuna.visualization import matplotlib as ovm
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fname, fn in (("history.png", ovm.plot_optimization_history),
                          ("importance.png", ovm.plot_param_importances),
                          ("slices.png", ovm.plot_slice)):
            try:
                ax = fn(study)
                fig = (ax.flat[0] if hasattr(ax, "flat") else ax).figure
                fig.set_size_inches(max(fig.get_size_inches()[0], 10), max(fig.get_size_inches()[1], 4.5))
                fig.tight_layout()
                fig.savefig(out / fname, dpi=90)
                plt.close("all")
            except Exception as e:                       # e.g. importance needs >1 completed trial
                log(f"(skipped {fname}: {type(e).__name__}: {e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tune_config")
    ap.add_argument("--trials", type=int, default=20, help="total completed+pruned trials wanted")
    ap.add_argument("--hours", type=float, default=None, help="stop starting new trials after this long")
    ap.add_argument("--report", action="store_true", help="only rebuild the report")
    a = ap.parse_args()

    tcfg = yaml.safe_load(Path(a.tune_config).read_text())
    (TUNING / tcfg["study"]).mkdir(parents=True, exist_ok=True)
    logf = open(TUNING / tcfg["study"] / "log.txt", "a", encoding="utf-8")

    def log(msg=""):
        print(msg, flush=True)
        logf.write(f"{msg}\n")
        logf.flush()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    pr = tcfg.get("pruner", {}) or {}
    study = optuna.create_study(
        study_name=tcfg["study"], storage=STORAGE, load_if_exists=True, direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=tcfg.get("seed", 42), multivariate=True,
                                           n_startup_trials=pr.get("random_trials", 8)),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=pr.get("startup_trials", 5),
                                           n_warmup_steps=pr.get("warmup_epochs", 10)))
    if not a.report:
        finished = len([t for t in study.trials if t.state.is_finished()])
        todo = max(a.trials - finished, 0)
        log(f"study {tcfg['study']}: {finished} trials already done, running {todo} more "
            f"(base {tcfg['base']}, fold {tcfg.get('fold', -1)}, {time.strftime('%Y-%m-%d %H:%M')})")
        if todo:
            ensure_prepared(tcfg, log)
            study.optimize(objective(tcfg, log), n_trials=todo,
                           timeout=a.hours * 3600 if a.hours else None,
                           catch=(torch.cuda.OutOfMemoryError,), gc_after_trial=True)
    report(tcfg, study, log)


if __name__ == "__main__":
    main()
