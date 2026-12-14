# Model Plan: Music Genre Classification (GTZAN, raw .wav only)

Status: **data ready** (venv, cleaning, Protocol A split, mel cache, baseline features, GPU setup done). No model trained yet.
Model line-up (agreed): **M0 MLP baseline → M1 CNN from scratch → M2 AST (main, pretrained)**, then other
pretrained models (§3.4) for comparison.
Setup: `.venv` (Python 3.11, torch 2.11+cu128, librosa 0.11). Rerun prep with `.venv/Scripts/python src/prepare_data.py`.
Workspace: `Model Testing/` (experiments). The exported model goes to `Final Project/` later.
Rule from lecturer: use only `Data/genres_original/*.wav`; every feature/spectrogram is computed by us.

---

## 1. What the data actually looks like (from `inspect_dataset.py`)

Full output: `reports/dataset_summary.txt`, per-file table: `reports/dataset_inventory.csv`.

| Check | Result | Consequence for the plan |
|---|---|---|
| Files | 1,000 found, **999 readable**. `jazz.00054.wav` is not a valid WAV ("does not start with RIFF id") | Drop it |
| Format | All 22,050 Hz, mono, 16-bit | No resampling needed. The app must resample user uploads to 22,050 Hz mono |
| Duration | 29.93 s – 30.65 s | Use the first 29.9 s of every clip so all inputs have the same length |
| **Exact duplicates** | 14 byte-identical pairs (mostly metal, plus hiphop, pop, disco, reggae) | Keep one copy of each |
| **Label conflict** | `metal.00058.wav` and `rock.00016.wav` are the **same audio** with different labels | Remove both |
| **Near-duplicates** | 38 pairs with fingerprint correlation > 0.95 (13 jazz pairs ≈ 1.000, many pop pairs 0.97–0.99) | Treat as one "song group" so they never land in different splits |
| **Loudness bias** | Classical averages −28 dB RMS vs. pop −14 dB. 69/100 pop clips clip, 0 classical clips do | The model could learn "quiet = classical" instead of musical content. Normalise loudness and add random gain |
| Silence | Only `classical.00080` has >10% near-silent frames | No action needed |

**Biggest overfitting risk is leakage, not model size.** If duplicates, or 3-s segments of the same
song, end up in both train and test, test accuracy is inflated, sometimes by 10–20 points.
Most GTZAN tutorials that report ~90%+ make this mistake.

---

## 2. Data pipeline

### 2.1 Cleaning → `clean_index.csv`
1. Drop unreadable files (`jazz.00054`).
2. Drop both copies of cross-genre duplicates (`metal.00058`, `rock.00016`).
3. Pairs with fingerprint corr ≥ 0.99: keep one copy, drop the other.
4. Pairs with corr 0.95–0.99: keep both, but join them into one **group id** (union-find, so chains like
   disco 50–51–70 become one group).
5. Expected result: roughly 965 clips, still about 96 per genre, so the classes stay balanced.

### 2.2 Splits: one split per protocol, created once and saved to `splits/`
- **Protocol A (main, used for tuning):** stratified **group** split 70 / 15 / 15 (train / val / test) on
  `group id`, with a fixed seed. Splitting is done at **clip level, before any segmentation**.
- **Protocol B (honest benchmark, reported in the paper):** the artist-filtered "fault-filtered" split
  of Kereliuk, Sturm & Larsen (2015). Same artist never appears in two splits. Needs three small
  `.txt` file lists from a public GitHub repo (ask before downloading). Expect lower accuracy here. That's
  normal and is a good Discussion point (LO4).
- For tuning: 5-fold `StratifiedGroupKFold` on train+val. The **test set is locked** and used once at the
  end.

### 2.3 Our own feature extraction (cached once)
| Step | Setting | Why |
|---|---|---|
| Load | 22,050 Hz mono, float32 | Native rate of the data |
| Loudness normalisation | Scale each clip to −20 dBFS RMS (float, so no clipping) | Removes the loudness shortcut found in §1 |
| STFT | `n_fft=2048`, `hop=512`, Hann window | Standard music setting, about 23 ms per frame |
| Mel | 128 bands, 0–11,025 Hz | Enough frequency detail for timbre |
| Scale | `power_to_db(ref=1.0)` (dB) | Compresses dynamic range |
| Cache | Full 29.9-s log-mel per clip → `cache/mels/<file>.npy` (128 × 1288, float16, ≈330 KB) | Compute once, then train fast |
| Standardise | Per-mel-band mean/std from **training clips only** | No statistics leak from val/test |

Baseline features (also computed by us, with librosa): mean + std of 20 MFCCs, Δ-MFCCs, chroma,
spectral centroid / bandwidth / roll-off / contrast, ZCR, RMS, tempo → 129-d vector per 3-s segment.

### 2.4 Segments
- **Training:** each step takes a **random 3-s window** (129 frames) from each clip. This works like infinite
  random cropping, which is stronger than fixed 10 × 3 s cuts and is the first defence against overfitting.
- **Validation/Test:** sliding 3-s windows with 50% overlap (19 windows per clip). Average the softmax
  outputs to get the **clip prediction**. Metrics are reported at clip level (segment level shown only for reference).

### 2.5 Second cache for AST (pretrained models need their own input format)
A pretrained model only works well if it gets the same kind of input it was pretrained on. We still compute
it ourselves from the .wav files, just with AST's settings:

| Step | AST setting |
|---|---|
| Resample | 22,050 → **16,000 Hz** mono, same loudness normalisation as §2.3 |
| Features | Kaldi-style log-mel filterbank: **128 mel bins**, 25 ms window, 10 ms hop (`torchaudio.compliance.kaldi.fbank` or the `ASTFeatureExtractor`) |
| Window | **10.24 s = 1024 frames** (AST's pretraining length) |
| Normalise | AST's AudioSet mean/std (−4.27 / 4.57), as used in pretraining |
| Cache | Full 29.9-s fbank per clip → `cache/ast_fbank/<file>.npy` (≈ 2990 × 128) |

Training: random 10.24-s window per clip per step. Val/test: 3 windows (start, middle, end) averaged.
Each pretrained model added later (§3.4) gets its own cache in the same way.

---

## 3. Model architecture

Three model families, each answering one question for the report (LO4):

| Model | Family | Question it answers |
|---|---|---|
| **M0** MLP | Hand-crafted features | How far do classic, hand-designed audio features get? |
| **M1** CNN | Learned from scratch | What can a network learn from only ~690 training clips? |
| **M2** AST | Pretrained + fine-tuned (**main / exported model**) | How much does large-scale pretraining help on a small dataset? |
| M3+ | Other pretrained models | Which pretrained approach suits music genre best? (later) |

All models use the same split (Protocol A), the same clip-level evaluation and the same locked test set,
so the comparison is fair.

### M0: Baseline MLP on hand-crafted features
`Input(129) → Dense 256 → BN → ReLU → Dropout 0.4 → Dense 128 → BN → ReLU → Dropout 0.4 → Dense 10`
≈ 60 k params. Sanity reference. Also run logistic regression as a floor.

### M1: From-scratch model: compact 2D CNN on log-mel (≈ 0.6 M params)
```
Input 1 × 128 mel × 129 frames  (3 s)
│
├─ Block1  Conv3×3(32)  → BN → ReLU → Conv3×3(32)  → BN → ReLU → MaxPool 2×2 → Dropout2d 0.1   → 32 × 64 × 64
├─ Block2  Conv3×3(64)  → BN → ReLU → Conv3×3(64)  → BN → ReLU → MaxPool 2×2 → Dropout2d 0.1   → 64 × 32 × 32
├─ Block3  Conv3×3(128) → BN → ReLU → Conv3×3(128) → BN → ReLU → MaxPool 2×2 → Dropout2d 0.2   → 128 × 16 × 16
├─ Block4  Conv3×3(256) → BN → ReLU → MaxPool 2×2 → Dropout2d 0.2                              → 256 × 8 × 8
│
├─ Global pooling: concat[ GlobalAvgPool , GlobalMaxPool ]  → 512
├─ Dropout 0.5
└─ Linear 512 → 10   (softmax)
```
Design choices that matter for overfitting:
- **No big fully-connected layer.** Global pooling replaces the usual `Flatten → Dense(1024)` that holds
  most parameters in tutorial models and overfits badly on 1,000 clips.
- BatchNorm in every block, spatial dropout, weight decay.
- Small enough (~0.6 M params) to train in minutes on the RTX 4060 (8 GB) with batch 64 + mixed precision.

Optional variant if time allows: **CRNN**: same Blocks 1–3, average over frequency → **BiGRU(128)** →
attention pooling → Linear 10 (≈ 0.5 M params), to test whether modelling rhythm over time helps.

### M2: Main model: AST (Audio Spectrogram Transformer), pretrained on AudioSet (≈ 87 M params)
Weights: `MIT/ast-finetuned-audioset-10-10-0.4593` (Hugging Face `transformers`, ≈ 350 MB download).
```
Input 128 mel × 1024 frames (10.24 s, §2.5)
│
├─ Split into 16×16 patches (stride 10) → 1212 patches → linear patch embedding (768-d)
├─ + [CLS] + [DIST] tokens + positional embeddings
├─ 12 Transformer encoder layers (12 heads, 768-d)        ← pretrained on AudioSet (~2 M clips, 527 classes,
│                                                           including Rock, Jazz, Hip hop, Reggae, … music)
├─ mean of [CLS] and [DIST] outputs → 768-d clip embedding
└─ NEW head: LayerNorm → Dropout 0.3 → Linear 768 → 10   (replaces the 527-class AudioSet head)
```
Why AST: it already "knows" music genres from AudioSet, its input is a spectrogram we compute ourselves,
and it gives a Transformer to compare against the CNN.

Training in two stages (big model + small data → must be careful):
1. **Linear probe:** freeze the whole Transformer, train only the new head (lr 1e-3, ~10–20 epochs).
   Fast, almost impossible to overfit, and a reference number.
2. **Fine-tune:** unfreeze the top 4 layers first, then all layers if validation still improves.
   lr 1e-5–5e-5 for the encoder with **layer-wise lr decay** (≈ 0.75 per layer down), 1e-3 for the head,
   warm-up 1 epoch, cosine decay, **≤ 25 epochs**, early stopping (patience 5), batch 8–16 with bf16
   (gradient accumulation to an effective 32 if memory is tight).
Augmentation: random 10.24-s window, SpecAugment (freq ≤ 24 bins, time ≤ 96 frames), mixup α 0.2–0.5.

### §3.4 Later: other pretrained models for comparison
Same split, same evaluation, each with its own input cache. Planned in this order:

| Model | Pretrained on | Input | Size | Why compare |
|---|---|---|---|---|
| **PANNs CNN14** | AudioSet | 32 kHz, 64-mel log-mel | ≈ 80 M | Pretrained **CNN** vs. pretrained **Transformer** (AST) |
| **EfficientAT MobileNet (mn10_as)** | AudioSet (distilled from AST) | 32 kHz, 128-mel | ≈ 5 M | Small/fast model: accuracy vs. speed for the app |
| **MERT-v1-95M** | Music only (self-supervised) | raw waveform, 24 kHz | ≈ 95 M | Music-specific vs. general-audio pretraining |

For each: linear probe first, then fine-tune with the same recipe as AST. Note for the report: MERT takes
the raw waveform, so the model does its own feature extraction. Mention this when discussing the
"process it yourself" requirement.

---

## 4. Anti-overfitting checklist

| # | Technique | Setting |
|---|---|---|
| 1 | Leakage-free group split (§2.2) | Mandatory |
| 2 | Random 3-s cropping | Every batch |
| 3 | Random gain | ±6 dB (additive in dB-mel space) |
| 4 | SpecAugment | 2 freq masks ≤ 15 bins, 2 time masks ≤ 20 frames |
| 5 | Mixup | α = 0.2–0.4 (tuned) |
| 6 | Label smoothing | 0.1 |
| 7 | Weight decay (AdamW) | 1e-3 (tuned) |
| 8 | Dropout | 0.1–0.2 conv, 0.5 head |
| 9 | Small model + global pooling (CNN) / freeze + small lr + layer-wise decay (AST) | CNN ≤ 1 M params; AST linear probe before fine-tune |
| 10 | Early stopping | On **val clip-level macro-F1**, patience 15 epochs, restore best weights |
| 11 | Monitoring | Plot train vs. val loss/F1 every run. A train–val F1 gap > 10 pts means overfitting: add regularisation, not epochs |
| 12 | Repeat seeds | Final configs run with 3 seeds, report mean ± std |

Optional, only if still overfitting: offline pitch-shift (±2 semitones) and time-stretch (0.9–1.1×)
copies of the training clips. Never apply these to val/test.

---

## 5. Training setup
- Framework: **PyTorch**, librosa for features, scikit-learn for splits/metrics, Hugging Face `transformers`
  for AST (installed when we reach M2).
- GPU (`src/gpu.py`, verified with `check_gpu.py`): data kept in VRAM, bf16 autocast, channels_last, cudnn.benchmark, TF32. Measured ~1,930 samples/s on the RTX 4060 (92× CPU, 2.4× a naive GPU setup), about 5 min per 100 epochs, peak 1.2 GB VRAM.
- Optimizer (M0/M1): AdamW, lr 1e-3, OneCycle (or cosine) schedule, batch 64, max 100 epochs, bf16 autocast.
- Optimizer (M2 AST): see §3 M2 (two-stage, small lr, layer-wise decay, ≤ 25 epochs).
- Loss: cross-entropy with label smoothing (mixup-aware).
- Logging: CSV/TensorBoard per run in `runs/<exp_name>/` with config, curves, confusion matrix, best checkpoint.
- Reproducibility: fixed seeds, split files committed, config saved with each run.

## 6. Hyper-parameter tuning (5-fold grouped CV on train+val, test untouched)
| Param | Search space |
|---|---|
| learning rate | 3e-4, 1e-3, 3e-3 |
| weight decay | 1e-4, 1e-3, 1e-2 |
| head dropout | 0.3, 0.5 |
| mixup α | 0, 0.2, 0.4 |
| base channels | 16, 32 |
| segment length | 3 s, 5 s |
Start with a coarse random search (~20 configs, short runs), then refine the best 3 with full runs.

AST is too slow for a big search; tune only a few settings on the fixed train/val split, then confirm the
best one with 5-fold CV:

| Param (AST) | Search space |
|---|---|
| encoder lr | 1e-5, 3e-5, 5e-5 |
| layers unfrozen | top 4, all 12 |
| mixup α | 0.2, 0.5 |

## 7. Evaluation
- Clip-level accuracy, macro precision / recall / **F1** (main metric), per-genre F1, confusion matrix.
- Both protocols (A: group split; B: artist-filtered).
- Ablation table for the report (LO3): M1 with vs. without augmentation, with vs. without loudness
  normalisation, **leaky random segment split vs. our group split** (shows how much leakage inflates scores),
  AST linear probe vs. fine-tune.
- Final comparison table: every model → clip accuracy, macro-F1 (mean ± std over 3 seeds), parameters,
  training time, inference time per clip, train–val gap (overfitting indicator).
- Success criteria (from proposal): CNN > MLP baseline; ≥ 75% clip accuracy and macro-F1 ≥ 0.75 on
  Protocol A (expected from AST, stretch goal for the CNN). Protocol B is reported and analysed separately.

## 8. Export (later → `Final Project/`)
Best model (expected: fine-tuned AST) → saved weights (`save_pretrained` / TorchScript) + `preprocess.json`
(sample rate, filterbank params, normalisation, loudness target, window length, label list). The app recomputes the exact same log-mel, so preprocessing must live in one
shared function.

## 9. Planned folder layout
```
Model Testing/
├─ Data/genres_original/        raw .wav (read-only)
├─ inspect_dataset.py           done: data audit
├─ reports/                     audit + experiment summaries
├─ splits/                      clean_index.csv, protocol A/B split files
├─ cache/mels/                  cached log-mels for MLP/CNN (.npy)
├─ cache/ast_fbank/             cached AST filterbanks (.npy)
├─ check_gpu.py                 done: GPU speed test
├─ src/
│  ├─ prepare_data.py           done: cleaning, grouping, splits, mel cache
│  ├─ features.py               done: shared log-mel + hand-crafted features
│  ├─ gpu.py                    done: shared CUDA settings
│  ├─ prepare_ast.py            AST input cache (16 kHz fbank)
│  ├─ dataset.py                random-crop dataset + augmentations
│  ├─ models.py                 MLP, CNN, (CRNN), AST wrapper
│  ├─ train.py                  training loop, early stopping, logging
│  └─ evaluate.py               clip-level metrics, confusion matrix
├─ configs/                     one YAML per experiment
└─ runs/                        logs, curves, checkpoints
```

## 10. Order of work
1. ✅ venv (torch CUDA, librosa, …), GPU setup + speed test.
2. ✅ `prepare_data.py`: cleaning, groups, splits, mel cache, baseline features.
3. Write training code (`dataset.py`, `models.py`, `train.py`, `evaluate.py`).
4. **M0** MLP baseline.
5. **M1** CNN: no augmentation → with augmentation → tuning (5-fold CV). *(Pause: review results together.)*
6. **M2** AST: install `transformers` + download weights (ask first) → `prepare_ast.py` → linear probe →
   fine-tune → small tuning. *(Pause: review results together.)*
7. Final runs (3 seeds) of M0, M1, M2 on the locked test set → comparison table + plots.
8. Export the best model + preprocessing config to `Final Project/`.
9. Later: other pretrained models (PANNs CNN14, EfficientAT, MERT) → add to the comparison table.
