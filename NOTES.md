# Caught Slacking — Baseline Notes

The model "RedHanded" is built on a timm models ( using their code ), and was also made using code sippets from billion parameter models on huggingface.

## 2026-12-13 upgrade audit

The pipeline now uses no duration cap in metadata selection and defaults to
400 positive plus 400 negative distinct-person videos for the 800-video run.
Feature extraction uses one 160x160 frame per second, a batched
`timm/mobilenetv3_small_050.lamb_in1k` embedding pass, cosine/L2 temporal
features, and an eight-worker download pool. Training uses 5-fold
`GroupKFold` by person and fits a 24-component PCA inside each training fold;
the final PCA and LightGBM are retrained on all available videos. Post-processing
tunes threshold, merge gap, and minimum run length on out-of-fold predictions.
`model.joblib` contains the PCA, LightGBM, tuned thresholds, visual feature
metadata, and backbone `state_dict`; inference recreates the backbone with
`pretrained=False` and makes no network calls.

The existing `features_cache.pkl` predates visual-embedding extraction, so
this workspace run was retrained on its 250 available videos/130 people/7,234
rows without fabricated visual features:

| validation | F1 | Temporal IoU |
|---|---:|---:|
| Before: single grouped split | 0.5912 | 0.3527 positive |
| After: 5-fold GroupKFold OOF | 0.3386 | 0.2928 positive |

The 5-fold result is from 200/50 videos in each fold, 104/26 distinct people
per train/validation split. The stricter result should replace the earlier
single-split reporting. The tuned OOF post-processing configuration was
threshold `0.30`, merge gap `2` seconds, and minimum length `1` second.
`model.joblib` is 2.93 MB.

Offline smoke checks passed for an existing 18.38-second video and a temporary
152-second 160x160 clip. `train.json` was not available in the workspace, so
the 800-video and visual-PCA cache stages are implemented but could not be
downloaded/executed to completion in this turn.

Cheap per-second visual/temporal baseline for the *Caught Slacking* segment
detection challenge.

## Pipeline

- `extract_features.py` samples a balanced subset from `train.json`, downloads
  each video into `videos/` (skipping existing files), reads one frame per
  second with OpenCV, and caches per-second features in `features_cache.pkl`.
- `train.py` splits by `person` with `GroupShuffleSplit`, trains a balanced
  LightGBM classifier, and searches thresholds `0.30`–`0.80` plus minimum
  segment-length filters.
- `predict.py` loads `model.joblib` once at import, smooths per-second
  probabilities over a centered 3-second window, thresholds, merges runs,
  clamps to duration, and returns `[]` when nothing is detected.

## Data and run constraints

The workspace had limited free disk, so the full run used videos up to 60
seconds and deleted each source after its features were extracted. The final
cache contains exactly 250 videos: 125 with slacking segments and 125 without,
covering 130 people and 7,234 one-second rows. Videos and `train.json` are
never committed.

## Model selection

An initial 31-leaf LightGBM reached validation F1 0.4805 and temporal IoU
0.2400 on positive videos. A small regularization sweep on the same
person-grouped split showed that a shallow model generalized better. The final
configuration uses 200 trees, 4 leaves, learning rate 0.04, and
`min_child_samples=100`. Threshold and minimum-length selection are still done
on the grouped validation split, so the reported metrics are mildly optimistic;
a nested person split is the stricter next step.

## Training run: 2026-12-13 10:48:40

- Rows: **7234** (250 videos, 130 people)
- Train: **5724 rows**, 198 videos, 104 people, 796 positive seconds
- Validation: **1510 rows**, 52 videos, 26 people, 186 positive seconds
- Positive videos in validation: **28/52**
- Split: GroupShuffleSplit by person, test_size=0.20, seed=42
- Model: LightGBM, n_estimators=200, learning_rate=0.040, num_leaves=4, min_child_samples=100, class_weight='balanced'
- Smoothing window: 3 seconds (centered)
- Search grid: thresholds [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8], min segment lengths [1, 2, 3, 4, 5, 6] seconds
- Runtime: 0.3 seconds

### Top post-processing configurations

| threshold | min_len | F1 | precision | recall | tIoU (positive videos) | tIoU (all) | selection score |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.55 | 2 | 0.5912 | 0.6080 | 0.5753 | 0.3527 | 0.5745 | 0.9438 |
| 0.55 | 1 | 0.5806 | 0.5806 | 0.5806 | 0.3579 | 0.5196 | 0.9385 |
| 0.60 | 2 | 0.5778 | 0.7054 | 0.4892 | 0.3120 | 0.5911 | 0.8898 |
| 0.60 | 1 | 0.5671 | 0.6549 | 0.5000 | 0.3091 | 0.5126 | 0.8762 |
| 0.55 | 3 | 0.5698 | 0.6203 | 0.5269 | 0.3038 | 0.5867 | 0.8736 |
| 0.60 | 3 | 0.5733 | 0.7273 | 0.4731 | 0.2971 | 0.6023 | 0.8704 |
| 0.50 | 2 | 0.5089 | 0.4351 | 0.6129 | 0.3552 | 0.5182 | 0.8641 |
| 0.55 | 4 | 0.5775 | 0.6643 | 0.5108 | 0.2829 | 0.5947 | 0.8604 |
| 0.55 | 5 | 0.5775 | 0.6643 | 0.5108 | 0.2829 | 0.5947 | 0.8604 |
| 0.60 | 4 | 0.5763 | 0.7798 | 0.4570 | 0.2769 | 0.5914 | 0.8532 |
| 0.50 | 1 | 0.4989 | 0.4182 | 0.6183 | 0.3438 | 0.4351 | 0.8427 |
| 0.40 | 2 | 0.4402 | 0.2957 | 0.8602 | 0.3940 | 0.4044 | 0.8341 |

### Selected configuration

- Threshold: **0.55**
- Minimum segment length: **2 s**
- Validation F1: **0.5912**
- Validation precision / recall: **0.6080 / 0.5753**
- Temporal IoU on positive videos: **0.3527**
- Temporal IoU over all videos: **0.5745**

### Feature importance (split gain)

- duration: 127
- brightness_mean: 83
- motion: 70
- saturation_mean: 67
- brightness_std: 49
- edge_density: 45
- rel_pos: 45
- motion_roll3_mean: 34
- motion_roll3_std: 25
- motion_roll7_std: 24
- saturation_std: 19
- motion_roll7_mean: 12

### Observations

- The person-grouped split is the important guardrail here: random row splits would leak the same person's screen and idle patterns into validation.
- The selected rule balances frame-level F1 with temporal overlap; the selection score is F1 + tIoU(positive videos).
- Recall is reasonable at the selected point, which matters because a missed slacking segment costs recall directly.
- Features are deliberately cheap and global (brightness, motion, edges, saturation). They separate code editors from video/browser content, but cannot read window titles, so some idle-looking activity will be ambiguous.
- Threshold and minimum-length selection used the same person-grouped validation split that produced the reported metrics, so those numbers are mildly optimistic. A nested person split would be the stricter next step.
- Training videos were capped at 60 seconds to fit the available disk while keeping a broad duration range; longer test videos rely on the per-second features and relative-position signal.

## End-to-end held-out check

After training, six validation videos were re-downloaded and passed through
`predict.py` (not just the cached probabilities). Three had slacking segments
and three were empty. Temporal IoU was 0.557, 1.000, and 0.397 on the positive
videos; all three empty videos correctly returned `[]`. Mean IoU over the six
videos was 0.826. The command path is:

    python predict.py path/to/video.mp4
    python predict.py test.json --output predictions.json

Reproduce the final run with:

    python extract_features.py --limit 250 --max-duration 60 --workers 12 --delete-videos
    python train.py --max-duration 60
    python predict.py videos/example.mp4

## Review audit and hardening

A review sub-agent audited the committed pipeline after the final run. The
model itself was unchanged, but the following robustness fixes were applied:

- `predict.py` now takes the smoothing window from the model bundle instead of
  silently relying on the global constant, so train/serve parity is preserved.
- The bundle records `feature_version`, and `predict.py` refuses a mismatched
  feature definition.
- Temporal IoU now merges overlapping intervals before intersection, so
  overlapping ground-truth segments cannot double-count overlap.
- Training now rejects validation splits with no positive seconds or with only
  one class, and rejects caches whose per-video seconds are not contiguous.
- Feature-cache resume drops cached videos that are outside the current
  selection instead of silently training on a union of old and new samples.
- Downloads check `Content-Length`, clean partial files, and retry; decoding
  aborts a video if too many frame reads fail; `cap.release()` is in `finally`.
- The single-video CLI accepts `--duration`, batch failures are summarized on
  stderr, and the default video directory is resolved from the repo root.
- Requirements are pinned to the tested Python 3.14 environment, and
  `run_manifest.json` records the 250 selected IDs, split summary, model
  configuration, package versions, and feature version.

Validation was recomputed after the IoU change: F1 0.5912, precision 0.6080,
recall 0.5753, positive-video temporal IoU 0.3527, all-video IoU 0.5745. No
overlapping ground-truth segments exist in the cache, so the metric did not
move.

Remaining risks that were not removed:

- Training videos were capped at 60 seconds while test videos can exceed 1,400
  seconds. LightGBM routes longer durations to its highest duration bin; the
  relative-position feature still generalizes, but retraining on longer videos
  is the best next improvement.
- Model hyperparameters and the threshold/min-length rule were both selected on
  the same 26-person validation split. The reported numbers are therefore
  optimistic; nested grouped cross-validation is the correct next step.
- One `CAP_PROP_POS_MSEC` seek per second is expensive for very long videos, and
  batch prediction is sequential. A sequential-decode sampler and parallel
  batch workers would speed up the 1,555-video test run.
- No `test.json` was present in the repository, so the actual 1,555-video batch
  was not executed; only the video-path and JSON-batch code paths were tested.
- Predictions are on a one-second grid with a 3-second smoother, so short
  events and exact boundaries remain coarse.

## 2026-12-14 fast streaming, gate and decoder upgrade

Streaming, extraction, training and prediction were rebuilt around a custom
engine. `engine/stream.py` now does one `requests.Session` GET with a 32-slot
pool and a strict `(4, 12)` timeout, decodes from `io.BytesIO` with
`thread_type = "AUTO"` and `skip_frame = "NONKEY"`, resizes natively in C to
96x96 RGB, and holds frames on an exact 1-second grid. A normal 1 FPS decode
runs only when fewer than two keyframes are decoded.

`extract_features.py` selects 1,500 videos stratified over all 424 people
(all positive videos up to 800, then negatives that cover every remaining
person and every duration, no duration cap), extracts the 16 `color_light`
features, caches 48x48 screen thumbnails, checkpoints every 250 videos, and
prints live `videos/sec` with a 32-worker `ThreadPoolExecutor`.

`train.py` trains `ScreenNet` + `TemporalFlowNet` (focal loss + soft temporal
dice), a Stage 0 early-exit gate (`engine/router.py`), and LightGBM/CatBoost
experts per fold, then tunes `(gate_threshold, alpha, high_thresh, low_thresh,
switch_cost, min_len)` on out-of-fold probabilities with Haggle's
duration-weighted `engine.metrics.competition_f1` and the
`@numba.njit` hysteresis Viterbi in `engine/decoder.py`. `predict.py` loads the
bundle once, runs fully offline (`pretrained=False` is no longer needed because
the engine is from scratch), and returns `[]` on gated videos and bad inputs.

### Measured on this machine (12 CPU cores)

| item | value |
|---|---:|
| 32-worker extraction, 120 HTTP-served clips (mean 50 s) | 21.6 videos/sec |
| same run extrapolated to 1,500 videos | 69 s |
| offline frame-cache extraction speed (250 videos) | 75.0 videos/sec |
| 5-fold `competition_f1` out of fold (248 videos, 130 people) | 0.2952 |
| same score with Stage 0 gate | 0.2963 |
| Stage 0 compute savings (negative videos gated out) | 15.3% |
| bundle size `model.joblib` + `redhanded_engine.pt` | 2.46 MB |

Stress tests: a 4 s clip returns `[]` in 0.22 s, a 305 s clip returns
segments in 0.55 s, a clean 20 s clip returns `[]` in 0.04 s, and a corrupt
file returns `[]` in 0.00 s. A 50-video run costs 0.033 s/video with the gate
forced open, so 1,555 videos need about 0.9 min of compute after download.

### Limits found in this environment

- The CDN (`lookout.hackclub.com`) refused or timed out every request during
  this session, including single requests after the first parallel burst. The
  1,500-video network run therefore could not be executed here. The 250-video
  run used the local frame cache `cache/redhanded_frames.pkl` (130 people,
  videos up to 60 s), so the 424-person coverage is implemented and untested
  on real downloads.
- `catboost` could not be installed (network blocked). Training detects this
  and uses LightGBM alone; `CatBoostClassifier` is wired in and used when the
  package is present.
- With the gate on, the model gets 0.2963 versus 0.3386 for the older
  MobileNet-embedding pipeline on a different sample. The neural branch loses
  to the tabular expert on 125 positive videos (tuned `alpha` is 0.0), so the
  visual models need more positive data before they add score.

## 2026-12-14 polite downloader, temporal context, stacked expert

### What changed

- `engine/stream.py`: 6 workers by default, `(10, 60)` timeout, browser
  `User-Agent`, `Retry-After` handling on `429`/`503` with 1/2/4/8 s jittered
  backoff, and payloads written to `<path>.part` before the rename.
- `engine/color_light.py` + `extract_features.py`: rolling 5 s and 15 s means
  and spreads of motion, spatial sparsity and center-vs-border ratio, plus
  within-video brightness and saturation offsets (median-subtracted) with their
  own 5 s and 15 s rolls. Feature count 16 -> 38.
- `train.py`: 10 epochs with a cosine LR schedule, neural out-of-fold
  probabilities (with 3 s and 9 s rolls) as expert features, `oof_cache.pkl`
  for tuning, and a 5-model neural ensemble deployed from the folds.
- `engine/decoder.py`: `score_grid` scores every parameter combination in one
  compiled pass, which removes the Python sweep.

### Measured results

| item | value |
|---|---:|
| videos extracted from the live host | 1,500 (811 positive, 689 negative) |
| people covered | 424 of 424 |
| download success rate | 100.0% (1,500 ok, 0 failed) |
| extraction speed, 6 workers | 0.24 videos/sec (6,317 s total) |
| rows cached | 107,752 |
| videos with screen thumbnails (400 MB budget) | 856 |
| 5-fold `competition_f1` out of fold | 0.4604 |
| decoder sweep on `oof_cache.pkl` (1,452 videos, 72 combinations) | 0.24 s |
| Stage 0 compute savings | 6.6% of negative videos |
| fold training time | about 510 s per fold |
| bundle size `model.joblib` + `redhanded_engine.pt` | 11.14 MB |

Tuned values: gate 0.05, high 0.50, low 0.40, switch 0.50, min_len 1.

Stress tests: a 4 s clip returns segments in 0.25 s, a 305 s clip in 2.41 s,
a 20 s clip in 0.10 s, and a corrupt file returns `[]` in 0.00 s. Fifty
videos cost 0.10 s/video, so 1,555 videos need about 2.6 min of compute after
download.

### Limits

- `catboost` is still not installable here, so the expert is LightGBM only.
- Screen thumbnails are capped at 400 MB on disk, so the neural models train
  on 824 videos while the expert uses all 1,452 usable videos with a zero
  filled neural feature where thumbnails are missing.
- Videos longer than 300 s are cut to 300 s for training and scoring, while
  `predict.py` still scores the full video.
- Memory stayed near 1.4 GB during training; screen tensors are now built per
  window and thumbnails are memory mapped.

## 2026-12-14 ten-engine unified ensemble

`engine/ensemble10.py` trains ten different model families on the same 5-fold
`GroupKFold` person splits of the 1,500-video cache: LightGBM, LightGBM-DART,
XGBoost, CatBoost, HistGradientBoosting, ExtraTrees, RandomForest, a residual
tabular MLP (`ResTabNet`), a calibrated L2 logistic model, and the custom
`ScreenNet + TemporalFlowNet` vision net. `catboost` and `xgboost` now install
from PyPI, so both run for real; the earlier fallback path stays in the code.

Per-second tabular features grew from 38 to 62: rolling 5 s, 15 s and 30 s
means and standard deviations of motion, spatial sparsity and center-border
ratio, plus median-offset deltas of brightness, saturation, saturation spread
and 10 s burstiness. Old caches are upgraded on load by `enrich_context`, so no
video was downloaded again.

Cross-engine amplification: for every second the ten probabilities become a
31-column meta view (ten raw probabilities, weighted consensus, median,
disagreement std, spread, top-3 mean, vote share, 3 s and 11 s consensus rolls,
the vision stream with its 3 s and 11 s rolls, and per-video percentile ranks
of every engine). A level-2 `MetaAmplifier` (logistic + shallow LightGBM blend,
weights 0.15/0.85) is trained strictly out-of-fold over the same person folds.
The tuned Numba Viterbi grid now covers gate 3 x high 5 x low 5 x switch 4 x
min length 4 = 1,200 combinations.

Out-of-fold `competition_f1` on 1,452 videos and 419 people:

| engine | F1 |
|---|---:|
| lgbm | 0.4752 |
| lgbm_dart | 0.4886 |
| xgboost | 0.4793 |
| catboost | 0.4650 |
| histgb | 0.4747 |
| extratrees | 0.4210 |
| randomforest | 0.4948 |
| restabnet | 0.3473 |
| linear | 0.3667 |
| vision | 0.0623 |
| **ensemble10 (meta)** | **0.5003** |

Tuned decoder: gate 0.03, high 0.30, low 0.70, switch 0.10, min length 4.
Stage 0 saves 4.4% of negative videos. Tuning all eleven models on the cached
out-of-fold probabilities takes 3.5 s for the meta model and about 3 s per
single engine; `train.py --refresh-meta` rebuilds only the meta layer in 71 s.

Latency after warm-up: 0.16 s for a 4 s clip, 0.40 s for a 20 s clip, 3.43 s
for a 305 s clip. At the 45 s median video that is about 0.9 s per video, or
23 min for 1,555 videos. `model.joblib` is 12.4 MB and `redhanded_engine.pt` is
5.9 MB, 17.4 MB together, and `predict.py` still runs fully offline.

### Limits

- The vision net alone scores 0.0623 out-of-fold; it adds little beyond the
  tabular engines and only covers the 824 videos with cached thumbnails.
- Truncation at 300 s stays for training. `predict.py` scores full videos.
- The decoder grid is tuned on out-of-fold data, so the reported 0.5003 is an
  estimate, not a holdout score.

## 2026-12-16 ensemble perfection pass

### Changes

- `engine/decoder.py`: the hysteresis search now skips any pair with
  `high < low + 0.05`, so the inverted `high=0.30, low=0.70` case cannot win.
  The search grid widens to high `0.2..0.9` and low `0.1..0.8`.
- Engine #10 is now `VisionSequenceEngine` (`engine/ensemble10.py`): a dilated
  `Conv1d` stack (dilations 1, 2, 4, 8, 16) plus a BiGRU over per-second
  `mobilenetv3_small_050.lamb_in1k` embeddings (1024-d), projected by a
  fold-fitted `PCA(24)`. Inputs also carry cosine drift at lags 1, 3, 7, L2
  velocity and the scalar features, all scaled by a fold-fitted robust centre
  and scale, and the logits get fold-fitted Platt calibration. Training uses
  12 epochs with focal plus soft temporal dice loss. `ScreenNet` stays in the
  repo but is no longer part of engine #10; 48 px thumbnails were dropped.
- Engines #8 and #9 (`ResTabNet`, `CalibratedLinearEngine`) now use a
  fold-fitted `RobustScaler` then `QuantileTransformer(output_distribution=
  "normal")`; the linear engine picks `alpha = 1/C` from a small inner
  holdout sweep over C in (0.05, 0.2, 1.0).
- `extract_features.py`: four interaction columns (`motion * vibrant_sat_ratio`,
  `center_border_ratio * spatial_sparsity`, `dark_ui_fraction -
  bright_screen_fraction`, `burstiness_10s / burstiness_30s`) bring the feature
  set to 66. Videos are decoded at 160 px; embeddings are cached in
  `embed_cache.pkl` (gitignored).
- Dataset: 811 positive + 2,189 negative videos across 424 people (3,000
  total, 1:2.7). 2,952 videos survive the two-second minimum.
- Stage 0 gate is a shallow LightGBM on video summaries. `tune_flat` only
  accepts decoder settings whose gate skips at least 50% of negative videos.
- Meta-amplifier defaults: 63 leaves, 700 trees, blend 0.15.

### Out-of-fold results (GroupKFold by person, 5 folds, tuned on competition F1)

| engine | F1 |
|---|---:|
| lgbm | 0.4405 |
| lgbm_dart | 0.4414 |
| xgboost | 0.4439 |
| catboost | 0.4357 |
| histgb | 0.4399 |
| extratrees | 0.4360 |
| randomforest | 0.4491 |
| restabnet | 0.4188 |
| linear | 0.4160 |
| vision | 0.2657 |
| **ensemble10 (meta)** | **0.4511** |

Tuned decoder: gate 0.45, high 0.80, low 0.60, switch 0.00, min length 2.
Stage 0 skips 66.9% of negative videos. The vision engine per-second AUC is
about 0.75 on fold 1. `model.joblib` is 9.4 MB and `redhanded_engine.pt` is
9.0 MB (18.3 MB total). Inference is about 0.67 s per video, or about 17 min
for 1,555 videos, and works offline with `pretrained=False`.

### Limits

- Vision F1 (0.2657) and the boosted engines #8/#9 (~0.42) stay below the
  0.45/0.44 targets, and the ensemble (0.4511) is lower than the earlier
  0.5003. The negative pool grew from 689 to 2,189 videos, so all engines face
  a harder prior; numbers from the two datasets are not comparable.
- The decoder and the 50% skip constraint are tuned on the same out-of-fold
  data, so 0.4511 is an estimate, not a fresh holdout score.
- Training truncates videos at 300 s; `predict.py` scores full videos.
