# Cardiac-Phase-Synchronised State-Space Temporal Modelling for EF Estimation (EchoNet-Dynamic)

Course project, **AI512 Artificial Intelligence**, Department of Artificial Intelligence and Data Engineering,
Indian Institute of Technology Ropar.

| Member | Entry number |
|---|---|
| Himanshu Patel | 2024AIB1007 |
| Sonu | 2024AIB1017 |
| Shlok Vaidya | 2024AIB1016 |

We estimate left-ventricular **ejection fraction (EF)** from echocardiography videos. A frozen, pretrained echo image
encoder (PanEcho, ConvNeXt-Tiny) turns every frame into a feature vector; a small **temporal model** reads 32 frames of
features and outputs one EF value. Every temporal model runs on the same cached features with the same clip protocol,
training recipe and evaluation, so **only the temporal block differs**.

The proposed block, **Sync**, is a bidirectional selective state-space layer (Mamba-2 style, exact matrix form) in which
part of the state **rotates once per heartbeat** (a learned "cardiac clock"). Two frames then interact through the cosine
of their *phase difference*, so end-diastole → end-systole is the same angle for every patient, whatever the heart rate.

```
h_t = A_t h_{t-1} + R(ω t) B_t x_t ,   y_t = C_tᵀ R(ω t)ᵀ h_t ,   ω = 2π / P   (P learned, ≈ 25 sampled frames ≈ 1 beat)
```

---

## Contents

1. [Results](#1-results)
2. [Models compared](#2-models-compared)
3. [Repository layout](#3-repository-layout)
4. [Requirements](#4-requirements)
5. [Step-by-step: set up, train and evaluate](#5-step-by-step-set-up-train-and-evaluate)
6. [Demo interface (EchoSync)](#6-demo-interface-echosync)
7. [Where the outputs go](#7-where-the-outputs-go)
8. [Troubleshooting](#8-troubleshooting)
9. [Data, weights and licences](#9-data-weights-and-licences)

---

## 1. Results

MAE is in EF points (lower is better). Final configuration: multi-rate input, Huber loss, 20-epoch cosine schedule,
**end-of-training EMA weights** (no epoch is picked on any evaluation set).

**Primary evaluation: 5-fold cross-validation inside TRAIN** (n = 7,465, out of fold, analysis fixed before any run)

| Comparison | ΔMAE | 95% CI | p |
|---|---|---|---|
| Sync − tuned BiGRU | **−0.159** | [−0.195, −0.123] | < 0.0001 |
| Sync − tuned BiMamba | **−0.063** | [−0.092, −0.034] | < 0.0001 |

**Official TEST set** (n = 1,277, ten seeds per model, evaluated once at the end)

| Metric | **Sync (proposed)** | BiGRU (baseline) | BiMamba |
|---|---|---|---|
| MAE ↓ | **3.862** | 3.941 | 3.933 |
| RMSE ↓ | **5.133** | 5.228 | 5.231 |
| R² ↑ | **0.824** | 0.817 | 0.817 |
| Pearson / Spearman ↑ | **0.911 / 0.833** | 0.905 / 0.827 | 0.904 / 0.828 |
| Within ±5 / ±10 EF points (%) ↑ | **73.0 / 94.6** | 72.3 / 93.6 | 72.2 / 94.0 |
| AUROC, EF < 40% / < 50% ↑ | **0.983 / 0.970** | 0.979 / 0.967 | 0.981 / 0.968 |
| Parameters (trainable) | 2.29 M | 1.74 M | 1.73 M |
| Inference, ms per video | 2.8 | **1.0** | – |

- Sync − BiGRU on TEST: −0.079 (95% CI [−0.151, −0.007], p = 0.031); Sync − BiMamba: −0.071 ([−0.123, −0.019], p = 0.008).
- Validation set (ten-seed mean): Sync 3.85.
- **Motion checks (TEST):** ED/ES located within ≈ 2 frames by a linear probe (Sync 2.05 / 2.09, BiGRU 2.17 / 2.36);
  shuffling the frames raises Sync's MAE from 3.8 to 11.4, so the model really uses the order of motion.
- **Caveats:** the gains are small (< 0.2 EF points); the size of the Sync − BiGRU gap moves by 0.10 depending on the
  checkpoint rule; whether the rotation itself causes the gain has not yet been tested under the final protocol.

The full report and slides are in the project submission; `architecture/1_final_model_vs_bigru.pdf` shows the final
architecture next to the BiGRU baseline.

## 2. Models compared

| Name in code | Role | Temporal block | Params |
|---|---|---|---|
| `sync_fx_l3s32` | **proposed** | 3 Sync layers, fixed (learned) clock, state size 32 | 2,287,090 |
| `bigru_drop1` | **baseline** (required) | 3-layer bidirectional GRU, dropout 0.1 | 1,742,593 |
| `mamba_ind2` | intermediate step | 2-layer bidirectional Mamba, input dropout 0.2 | 1,729,025 |
| `uvt` | additional baseline | 2-layer UVT-style Transformer (single-rate runs only) | 1,186,689 |

All share: frozen PanEcho features (4 streams × 768 = 3,072-d per frame), a linear projection to 256-d, mean pooling over
real frames, a linear EF head, the loss and the training recipe.

## 3. Repository layout

```
README.md                  this file
architecture/              1_final_model_vs_bigru.pdf (final model and BiGRU baseline, side by side)
commands/evaluate_only.md  copy-paste commands to evaluate already-trained runs
work/                      all code
  py.cmd                   Windows launcher: sets ECHO_DATA etc. and runs the project venv's python
  analysis_plan.md         pre-registered analysis plan (all decisions, in order)
  cardiac/                 importable package
    config.py              paths (dataset, outputs, caches), EF standardisation constants
    dataset.py             EchoNet-Dynamic loading, clip sampling, cached-feature datasets, CV folds
    panecho.py             frozen PanEcho ConvNeXt-T encoder (loads tensors only)
    sync.py                the proposed Sync block (cardiac clock + bidirectional selective SSM)
    models.py              BiGRU, Mamba, identity blocks; FeatModel (projection + block + pooling + head)
    uvt.py, uvt_data.py    UVT re-implementation (Reynaud et al., MICCAI 2021)
    metrics.py             MAE/RMSE/R²/AUROC/Bland-Altman, ED/ES probe, periodicity, smoothness
    mfm.py                 masked feature modelling (exploratory pretraining)
  scripts/                 training, evaluation, statistics and figure scripts (main ones listed in Section 5)
  tests/                   unittest suites
  app/                     EchoSync local demo interface (Section 6)
```

## 4. Requirements

- **OS:** developed on Windows 10/11 with PowerShell. Linux also works (call `python` directly instead of `py.cmd`,
  see Step 2).
- **GPU:** one NVIDIA GPU with ≥ 6 GB memory (developed on an RTX 3050 Laptop, 6 GB). Feature caching needs the GPU;
  training on cached features is light (about 15 minutes per run on that GPU).
- **Disk:** the dataset (~7 GB) plus four feature caches (roughly 3 GB each in float16) plus runs/results.
- **Python:** 3.10 or newer, with:
  `torch` + `torchvision` (CUDA build), `numpy`, `pandas`, `scipy`, `opencv-python`, `matplotlib`.
  No `mamba-ssm`, `sklearn` or `pytest` is needed: the state-space layers are pure PyTorch and the tests use `unittest`.

## 5. Step-by-step: set up, train and evaluate

All commands below are **PowerShell, run from the `work` folder**. On Linux replace `.\py.cmd` with `python` (after
exporting the environment variables of Step 2).

### Step 0: Get the data and the encoder weights

1. **EchoNet-Dynamic:** request access from Stanford AIMI (research use agreement), download and unzip it. You need
   `FileList.csv`, `VolumeTracings.csv` and the `Videos/` folder.
2. **PanEcho weights:** download `panecho.pt` from the PanEcho v1.0 release
   (https://github.com/CarDS-Yale/PanEcho/releases/v1.0) and place it at
   `<ECHO_DATA>\third_party\panecho_weights\panecho.pt` (ECHO_DATA is chosen in Step 2).

### Step 1: Clone and create the environment

```powershell
git clone https://github.com/shlok165/echonet_dynamic_mamba_temporal_model.git
cd echonet_dynamic_mamba_temporal_model\work

# virtual environment inside the output root (py.cmd expects <ECHO_DATA>\venv)
python -m venv E:\echo_project\venv
E:\echo_project\venv\Scripts\python.exe -m pip install --upgrade pip
E:\echo_project\venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
E:\echo_project\venv\Scripts\python.exe -m pip install numpy pandas scipy opencv-python matplotlib
```

Pick the PyTorch CUDA wheel that matches your driver (see pytorch.org). Check the GPU is visible:

```powershell
.\py.cmd -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### Step 2: Set your paths

Three places hold paths; edit them once:

| File / variable | What to set | Default |
|---|---|---|
| `work/cardiac/config.py` → `PROJECT` | folder that contains `EchoNet-Dynamic\` (dataset) and `work\` | `C:\Users\SHLOK\Desktop\AI\project` |
| `work/py.cmd` → `ECHO_DATA` | output root: venv, caches, runs, results, logs, PanEcho weights | `E:\echo_project` |
| environment variable `ECHO_CACHE2` | second cache folder for the extra feature caches (can be the same disk) | `F:\echo_project_cache` |

Expected dataset layout: `<PROJECT>\EchoNet-Dynamic\FileList.csv`, `VolumeTracings.csv`, `Videos\*.avi`.

If you have only one disk, point `ECHO_CACHE2` into the output root, e.g. add this line to `py.cmd`:

```bat
set "ECHO_CACHE2=%ECHO_DATA%\cache2"
```

On Linux:

```bash
export ECHO_DATA=/data/echo_project ECHO_CACHE2=/data/echo_project/cache2 TORCH_HOME=/data/echo_project/torch-cache
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

### Step 3: Sanity checks (2 minutes)

```powershell
.\py.cmd -m unittest discover -s tests -v      # unit tests (models, Sync block, metrics, dataset)
.\py.cmd scripts\make_ed_es.py                  # derives ED/ES frames from the tracings -> cache\ed_es_frames.csv
```

`make_ed_es.py` is needed by the ED/ES probe in the full evaluation. It also checks the data: EF recomputed from the
tracings should match `FileList.csv` with MAE ≈ 1.07.

### Step 4: Cache the frozen PanEcho features (run once, slowest step)

The final model reads **four feature streams per frame** ("multi-rate input"): three 3-frame stacks with spacing 1, 2
and 4, plus the single frame. Each command writes one float16 `.npy` per video and is resumable (finished videos are
skipped if you stop and restart).

```powershell
.\py.cmd scripts\cache_features.py --stack 3                 # -> feats_panecho_s3    (frames t-1, t, t+1)
.\py.cmd scripts\cache_features.py --stack 3 --dilation 2    # -> feats_panecho_s3d2  (t-2, t, t+2)   on ECHO_CACHE2
.\py.cmd scripts\cache_features.py --stack 3 --dilation 4    # -> feats_panecho_s3d4  (t-4, t, t+4)   on ECHO_CACHE2
.\py.cmd scripts\cache_features.py --stack 1                 # -> feats_panecho       (single frame)
```

Options: `--workers 3` (video-decoding processes), `--chunk 128` (frames per GPU batch; lower it if you run out of GPU
memory).

### Step 5: Smoke test (1–2 minutes)

```powershell
.\py.cmd scripts\train.py --run smoke_sync --temporal sync --n-layers 3 `
  --temporal-kw "clock=fixed,conv_pad=replicate,d_state=32" `
  --features panecho_s3 --aux-features "panecho_s3d2+panecho_s3d4+panecho" `
  --T 32 --stride 2 --pad loop --pool-valid --batch 16 --epochs 1 --subset-frac 0.05 --workers 2 --val-workers 1
```

If this finishes and prints a VAL MAE, everything is wired correctly.

### Step 6: Train the final models

The three models use **exactly the same recipe**; only `--temporal`, `--n-layers` and `--temporal-kw` differ.
Run names follow `pe3xd24x1_<model>_ema20_hub_s<seed>`; the analysis scripts look for these names.

Recipe (all models): Huber loss (δ = 0.25) on standardised EF, AdamW (lr 1e-3, weight decay 1e-4), batch 16,
20-epoch cosine schedule with 5% warm-up, EMA of the weights (decay 0.999), clips of T = 32 frames at stride 2.

```powershell
$common = @('--features','panecho_s3','--aux-features','panecho_s3d2+panecho_s3d4+panecho',
            '--T','32','--stride','2','--pad','loop','--pool-valid','--batch','16',
            '--epochs','20','--lr','1e-3','--wd','1e-4','--warmup-frac','0.05',
            '--loss','huber','--huber-delta','0.25','--ema','0.999',
            '--workers','2','--val-workers','1')

$seed = 0
# Proposed: Sync (3 layers, fixed learned clock, state size 32)
.\py.cmd scripts\train.py --run "pe3xd24x1_sync_fx_l3s32_ema20_hub_s$seed" --temporal sync --n-layers 3 `
  --temporal-kw "clock=fixed,conv_pad=replicate,d_state=32" @common --seed $seed
# Baseline: BiGRU (3 layers, dropout 0.1)
.\py.cmd scripts\train.py --run "pe3xd24x1_bigru_drop1_ema20_hub_s$seed" --temporal bigru --n-layers 3 `
  --temporal-kw "dropout=0.1" @common --seed $seed
# Intermediate step: BiMamba (2 layers, input dropout 0.2)
.\py.cmd scripts\train.py --run "pe3xd24x1_mamba_ind2_ema20_hub_s$seed" --temporal mamba --n-layers 2 `
  --temporal-kw "expand=1,in_drop=0.2" @common --seed $seed
```

To reproduce the paper numbers, repeat for **seeds 0–9**:

```powershell
foreach ($seed in 0..9) {
  .\py.cmd scripts\train.py --run "pe3xd24x1_sync_fx_l3s32_ema20_hub_s$seed" --temporal sync  --n-layers 3 --temporal-kw "clock=fixed,conv_pad=replicate,d_state=32" @common --seed $seed
  .\py.cmd scripts\train.py --run "pe3xd24x1_bigru_drop1_ema20_hub_s$seed"   --temporal bigru --n-layers 3 --temporal-kw "dropout=0.1" @common --seed $seed
  .\py.cmd scripts\train.py --run "pe3xd24x1_mamba_ind2_ema20_hub_s$seed"    --temporal mamba --n-layers 2 --temporal-kw "expand=1,in_drop=0.2" @common --seed $seed
}
```

Notes:
- Training is **resumable**: re-running the same command continues from `runs/<run>/last.pt`.
- VAL MAE is logged every epoch for monitoring only; the reported model is the **end-of-training EMA** weights
  (`--ckpt last` below), never the best VAL epoch. Add `--val-every 0` to validate only at the end (faster).
- On a GPU with more memory, raise `--cap-gib` (default 5.5 GiB) and `--workers`.

### Step 7: Evaluate on the validation set

```powershell
foreach ($m in 'sync_fx_l3s32','bigru_drop1','mamba_ind2') {
  foreach ($seed in 0..9) {
    .\py.cmd scripts\evaluate.py --run "pe3xd24x1_${m}_ema20_hub_s$seed" --split VAL --ckpt last --tag last_c4 --Ts 32 --fast
  }
}
.\py.cmd scripts\r20_primary.py            # seeds 0-4: per-seed MAE, paired bootstrap Sync vs BiGRU / BiMamba
.\py.cmd scripts\r20_seeds10.py --final    # all ten seeds -> results\r20_seeds10_val.json
```

`--fast` gives EF metrics and predictions only; drop it for the full protocol (clip lengths 8–128, frame shuffle,
smoothness, periodicity, ED/ES probe, Bland-Altman plot).

### Step 8 (optional): 5-fold cross-validation inside TRAIN (primary result)

Each fold model trains on four folds (5,972 videos) and is evaluated once on the held-out fold. VAL and TEST are not
used. 3 models × 5 folds × 2 seeds = 30 runs.

```powershell
foreach ($seed in 0,1) { foreach ($f in 0..4) {
  .\py.cmd scripts\train.py --run "pe3xd24x1_sync_fx_l3s32_cv20_f${f}_s$seed" --temporal sync  --n-layers 3 --temporal-kw "clock=fixed,conv_pad=replicate,d_state=32" @common --seed $seed --fold $f --val-every -1
  .\py.cmd scripts\train.py --run "pe3xd24x1_bigru_drop1_cv20_f${f}_s$seed"   --temporal bigru --n-layers 3 --temporal-kw "dropout=0.1" @common --seed $seed --fold $f --val-every -1
  .\py.cmd scripts\train.py --run "pe3xd24x1_mamba_ind2_cv20_f${f}_s$seed"    --temporal mamba --n-layers 2 --temporal-kw "expand=1,in_drop=0.2" @common --seed $seed --fold $f --val-every -1
  foreach ($m in 'sync_fx_l3s32','bigru_drop1','mamba_ind2') {
    .\py.cmd scripts\evaluate.py --run "pe3xd24x1_${m}_cv20_f${f}_s$seed" --split CVHELD --ckpt last --tag last_c4 --Ts 32 --fast
  }
} }
.\py.cmd scripts\cv_r20.py --final         # out-of-fold paired comparison -> results\cv_r20.json
```

### Step 9: Final evaluation on the official TEST set (do this once, at the end)

```powershell
foreach ($m in 'sync_fx_l3s32','bigru_drop1','mamba_ind2') {
  foreach ($seed in 0..2) {   # full protocol: all clip lengths, frame shuffle, ED/ES probe, periodicity
    .\py.cmd scripts\evaluate.py --run "pe3xd24x1_${m}_ema20_hub_s$seed" --split TEST --ckpt last --tag last
  }
  foreach ($seed in 3..9) {   # EF predictions only
    .\py.cmd scripts\evaluate.py --run "pe3xd24x1_${m}_ema20_hub_s$seed" --split TEST --ckpt last --tag last --Ts 32 --fast
  }
}
.\py.cmd scripts\test_final.py --final     # main table, paired tests, temporal metrics -> results\test_final.json
```

All design choices were made on VAL / cross-validation; the TEST set should be read only once, after everything is
fixed.

### Step 10 (optional): Other experiments

| Script | What it does |
|---|---|
| `scripts/benchmark.py`, `scripts/bench_feat.py` | speed and memory against clip length |
| `scripts/capacity_match.py` | size-matched BiGRU / Mamba comparison |
| `scripts/feature_attribution.py`, `scripts/temporal_attribution.py` | which pixels / frames drive the prediction |
| `scripts/train_uvt.py`, `scripts/eval_uvt.py` | UVT external reference (Reynaud et al.) |
| `scripts/panecho_probe.py`, `scripts/panecho_zeroshot.py` | PanEcho's own video model as a reference |
| `scripts/pretrain_mfm.py` | masked feature pretraining of the temporal block (exploratory) |
| `scripts/run_feat_seeds.ps1` | queue many block/ablation configurations × seeds (see the config list inside) |

## 6. Demo interface (EchoSync)

A local web page: upload an apical four-chamber echo video and get the predicted EF (mean of the ten final Sync seeds ×
4 clips), a pixel heat map over the video and a frame-attribution timeline. Needs the ten trained Sync runs
(`pe3xd24x1_sync_fx_l3s32_ema20_hub_s0..9`) and the PanEcho weights. To get the trained runs without training them,
download them from the weights link in Section 9 and put the `checkpoints/` folders in `<ECHO_DATA>\runs\`.

```powershell
cd work
.\py.cmd app\server.py          # then open http://127.0.0.1:8765
.\py.cmd app\selftest.py        # optional: checks the live pipeline against the feature cache
```

Or double-click `work\app\start_echosync.bat` (edit the python path inside if your ECHO_DATA is not `E:\echo_project`).
The server binds to 127.0.0.1 only. Research prototype, not a medical device. Details: `work/app/README.md`.

## 7. Where the outputs go

```
<ECHO_DATA>\cache\feats_panecho_s3\, feats_panecho\   cached features (+ index.csv), ed_es_frames.csv
<ECHO_CACHE2>\feats_panecho_s3d2\, feats_panecho_s3d4\ extra feature caches
<ECHO_DATA>\runs\<run>\        args.json, log.jsonl (per-epoch loss / VAL MAE), last.pt (+ EMA weights), best.pt
<ECHO_DATA>\results\<run>\     eval_*.json (all metrics), *_preds_T*.npz (per-clip predictions), figures
<ECHO_DATA>\results\*.json     aggregated statistics (r20_seeds10_val, cv_r20, test_final, ...)
```

Data-derived files (features, predictions, CSVs) are git-ignored and must not be published (EchoNet-Dynamic research
use agreement). Checkpoints are also git-ignored. The final Sync weights are shared separately (see Section 9).

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `FileNotFoundError` for `FileList.csv` or a video | set `PROJECT` in `work/cardiac/config.py` (Step 2) |
| `FileNotFoundError ... feats_panecho_s3d2` | run Step 4, and check `ECHO_CACHE2` points to where those caches were written |
| `FileNotFoundError ... panecho.pt` | put the weights at `<ECHO_DATA>\third_party\panecho_weights\panecho.pt` |
| CUDA out of memory | lower `--batch` (training) or `--chunk` (caching); `--cap-gib` limits memory on purpose |
| `MemoryError` / "OpenBLAS memory allocation failed" with many workers | keep `OPENBLAS_NUM_THREADS=1` (set in `py.cmd`) or lower `--workers` |
| `Cannot load symbol cudnnGetVersion` (conda env) | launch through `py.cmd`, or `conda activate` the environment first |
| Analysis script says a run is missing | check the run name matches `pe3xd24x1_<model>_ema20_hub_s<seed>` exactly |

## 9. Data, weights and licences

- **EchoNet-Dynamic** is not redistributed here. Request access from Stanford AIMI and follow its research use
  agreement. Please acknowledge Stanford AIMI and cite the dataset (https://doi.org/10.71718/yqp5-y078):

  ```bibtex
  @misc{stanford_aimi_echonet_dynamic_2026,
    url = {https://stanford.redivis.com/datasets/66s1-2hsmzj5rn?v=1.0},
    author = {{Stanford AIMI}},
    title = {EchoNet-Dynamic},
    publisher = {{Redivis (DOI:10.71778/V2DW-7A53)}},
    year = 2026, month = apr
  }
  ```

- **Trained Sync weights and checkpoints** (final configuration, 10 seeds) are available, view only, at
  https://drive.google.com/drive/folders/1M6dnMBT8s6IUVGJjRTb2WPV950Ya23zT. The folder holds:
  - `weights/sync_s0..9.pt`: end-of-training EMA weights only;
  - `checkpoints/<run>/`: the full training run folders.

  For non-commercial research use only. The files contain no videos, labels or per-video predictions. SHA-256 sums
  are in `weights and checkpoints.txt`.
- **PanEcho** (Holste et al., JAMA 2025; https://github.com/CarDS-Yale/PanEcho, CC BY-NC-SA 4.0): weights are not
  included. The code rebuilds the encoder and loads tensors only; it does not run PanEcho's hub code.
- **UVT** (`work/cardiac/uvt.py`) is a re-implementation of https://github.com/HReynaud/UVT (MIT licence, © the UVT
  authors).
- Key references: Ouyang et al., *Nature* 2020 (EchoNet-Dynamic); Gu & Dao, Mamba (2023); Dao & Gu, Mamba-2 (ICML 2024);
  Cho et al., GRU (2014); Reynaud et al., UVT (MICCAI 2021).
