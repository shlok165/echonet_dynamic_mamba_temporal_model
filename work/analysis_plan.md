# Analysis plan (v1, frozen 2026-11-24, before any run of Tasks 2–5)

This plan fixes in advance how the final comparison of the multi-rate sync model against the tuned baselines is made and reported. Any change after this point is logged in the amendments section with its date and reason. No change is made after the relevant data exist.

## Power basis (Task 0, `scripts/power_analysis.py` → `results/power_analysis_val.json`)
These numbers come from the saved VAL predictions: multi-rate input, 3 seeds per model, 4 evaluation clips, T=32, n = 1288 videos.

| Paired ΔMAE (sync − comparator) | Δ | bootstrap SE | 95% CI | 90% CI | p | SD of per-video Δ\|err\| |
|---|---|---|---|---|---|---|
| vs tuned BiGRU, seed-averaged errors | −0.040 | 0.0343 | [−0.107, +0.028] | [−0.097, +0.016] | 0.231 | 1.221 |
| vs tuned Mamba, seed-averaged errors | +0.003 | 0.0282 | [−0.053, +0.057] | [−0.044, +0.049] | 0.910 | 1.009 |
| vs tuned BiGRU, single seed paired by seed (mean of 3) | −0.040 | 0.046 | — | — | 0.24–0.61 | 1.636 |
| vs tuned Mamba, single seed paired by seed (mean of 3) | +0.003 | 0.038 | — | — | 0.34–0.97 | 1.377 |

The variance of the per-video difference splits into two parts, a between-video part and seed noise. Fitting var(k seeds) = c + e/k for the BiGRU comparison gives c = 0.90 and e = 1.78. Seed noise is therefore about two thirds of the single-seed variance.

### Minimum detectable effect
- MDE_sig = 1.96·SE: the smallest observed effect that reaches p < 0.05.
- MDE_80 = 2.80·SE: the smallest true effect detected with 80% power.
- Each cell is MDE_sig / MDE_80.
- The 16 and 32 clip columns are extrapolated from 1, 2 and 4 clips. They assume independent clip noise, so they are optimistic.

| sync vs tuned BiGRU | n = 1288 | 2576 | 5000 | 7465 |
|---|---|---|---|---|
| 3-seed average, 4 clips | 0.067 / 0.095 | 0.047 / 0.067 | 0.034 / 0.048 | 0.028 / 0.040 |
| 3-seed average, 16 clips (extrap.) | 0.063 / 0.091 | 0.045 / 0.064 | 0.032 / 0.046 | 0.026 / 0.038 |
| 3-seed average, 32 clips (extrap.) | 0.063 / 0.090 | 0.045 / 0.064 | 0.032 / 0.046 | 0.026 / 0.037 |
| 1 seed, 4 clips | 0.089 / 0.128 | 0.063 / 0.090 | 0.045 / 0.065 | 0.037 / 0.053 |
| 1 seed, 16 clips (extrap.) | 0.085 / 0.121 | 0.060 / 0.086 | 0.043 / 0.062 | 0.035 / 0.050 |

## Endpoints
- **Primary endpoint:** VAL MAE (EF points). The difference is sync − tuned BiGRU (multi-rate, BiGRU dropout 0.1).
  - Each model's error is the per-video absolute error averaged over its seeds.
  - Test: paired bootstrap over videos, 10,000 resamples, two-sided, α = 0.05 (`compare_vs_bigru.paired`).
- **Key secondary endpoint:** the same contrast on out-of-fold predictions of a 5-fold cross-validation inside TRAIN (Task 2, n = 7465).
  - Folds are made by video ID with seed 0. The official VAL and TEST splits are not used for training or for folds.
  - Each CV model is trained on about 5972 videos, so CV MAE is not compared with official-split MAE.
  - The checkpoint rule for CV runs is the Task 3 rule. It never uses the held-out fold.
- **Secondary comparator:** tuned Mamba (multi-rate, input dropout 0.2), with the same tests.
- **Multiplicity:** the primary and key secondary endpoints are reported with a Holm correction over the two. Everything else is descriptive.

## Protocol matching
- Every change to training, evaluation or checkpoint selection is applied identically to sync, tuned BiGRU and tuned Mamba.
- A change counts as a result only if it is measured for all three.
- Seeds are paired across models: same seed index, same fold split.

## Evaluation setting
- Default: 4 evenly spaced clips at T = 32.
- Task 1 may replace this with 16 or 32 clips and/or a covariate-adjusted (CUPED) bootstrap. The rule is to pick the setting with the smallest SE of the primary contrast, provided the SE falls by at least 15%.
- The choice and its SE are recorded in the amendments section before Task 6.
- Allowed CUPED covariates are model-independent only:
  - the per-video absolute error of the identity model (on the same input);
  - the label EF.

## Averaged (ensemble) models
- **Membership rule:** every completed multi-rate sync run with the locked recipe, seeds 0 to K−1, with no selection by score.
  - Locked recipe: `sync_novol_fixed`, EMA 0.999, MSE, lr 1e-3, T = 32, stride 2, loop padding, mean pool over valid frames, and the Task 3 schedule and checkpoint rule.
- **Baselines:** the tuned BiGRU and tuned Mamba ensembles use the same K and the same recipe and budget.
- **K:** the largest seed count completed for all three models. The target is K = 5.
- An ensemble is compared only with an ensemble of the same size.
- **Excluded:** runs with architecture or loss variants from Phase 5 (fusion, attention pooling, speed augmentation, mixup, L1/Huber, weight decay, T64, 3 layers) are never ensemble members.
  - The "8 of 14 runs with MAE < 3.95" average (3.842) was selected on VAL. It is reported, if at all, only labelled as selection-biased.

## Equivalence (Task 5)
- **Method:** two one-sided tests (TOST) at α = 0.05 each. This is equivalent to the 90% CI of ΔMAE lying inside ±δ.
- **Margin:** δ = 0.10 EF points.
- **Why 0.10:** EF recomputed from the expert tracings (method of disks) differs from the FileList EF label by MAE 1.07 EF points (work/README.md). A margin of 0.10 is under one tenth of that label uncertainty, and about 2.5% of the models' MAE (~3.9). It is also below the 0.13 MDE_80 of a single-seed VAL comparison, so the margin is not trivially wide.
- **Scope:** applied to sync vs tuned Mamba, and to sync vs tuned BiGRU if the primary and key secondary tests are not significant.

## Test split
- TEST was evaluated once, on 2026-10-31, for the pe3 lineup (sync fixed 4.043, BiGRU 4.105, Mamba 4.020).
- Exactly one further look is allowed. It is a declared second look, after Tasks 0–5 are complete and this plan is final.
- It contains only the final locked lineup at the frozen evaluation setting:
  - the K-member ensembles of sync, tuned BiGRU and tuned Mamba;
  - the seed-averaged single-model results of the same members.
- It is reported next to the first look's numbers.
- No model, setting or checkpoint is changed after it.

## Amendments

### A1 (2026-11-24, before any Task 1–5 run): primary endpoint switched to the TRAIN cross-validation
- **What changes:**
  - The **primary** endpoint is now the 5-fold cross-validated paired ΔMAE (sync − tuned BiGRU) on out-of-fold TRAIN predictions, n = 7465.
  - The official VAL comparison becomes the **key secondary** endpoint. The Holm correction over the two is kept.
- **Reason:** every design choice in Phases 1–5 was made on VAL. VAL is therefore a tuned-on set for sync and biased in its favour. The TRAIN folds were never used for any choice.
- **Reporting:** the official-split numbers (VAL now, TEST at the declared second look) stay the reported headline accuracy. CV models train on about 5972 videos, so CV MAE is not comparable to official-split MAE. This is stated wherever both appear.
- **CV design:**
  - 5 folds by video ID, seed 0.
  - **2 seeds per fold** for each of the three models (30 runs, ~35 h).
  - The seed predictions are averaged within each fold before forming the out-of-fold prediction vector.
  - Expected SE ≈ 0.0155, giving ~73% power for a true gap of 0.040.
- **Order:** Task 3 (schedule and checkpoint rule) runs before Task 2. Nothing that feeds Task 2 is decided after Task 2 starts.

### A2 (2026-11-24, before the extra seeds exist): rule for adopting Huber loss
- **Candidate:** 3 layers, d_state 32, Huber loss. Seed 0 gave 3.836, against 3.899 for the same model with MSE. Seeds 1 and 2 of the Huber run are trained next.
- **Adoption rule:** Huber is adopted only if both conditions hold:
  - the 3-seed mean VAL MAE (4 clips) of 3 layers + Huber is at least 0.03 lower than the 3-seed mean of the same model with MSE (3.935);
  - and it is at least 0.03 lower than the locked 2-layer MSE reference (3.927).
- **If adopted:** tuned BiGRU and tuned Mamba also train with Huber (δ = 0.25 in standardised units).
- **Otherwise:** all three models stay on MSE, and sync stays the 2-layer locked model.

### A3 (2026-11-24): Task 1 result, evaluation setting frozen
Same 9 checkpoints, VAL (`scripts/task1_variance.py` → `results/task1_val.json`):

| Setting | SE sync−BiGRU | Δ sync−BiGRU | SE sync−Mamba | Δ sync−Mamba |
|---|---|---|---|---|
| 4 clips | 0.0343 | −0.040 (p 0.23) | 0.0282 | +0.003 |
| 16 clips | 0.0343 (−0.3%) | −0.026 (p 0.43) | 0.0278 (−1.2%) | −0.001 |
| 32 clips | 0.0343 (−0.1%) | −0.027 (p 0.41) | 0.0278 (−1.5%) | −0.006 |
| 4 clips + CUPED, identity error | −0.4% | | −0.3% | |
| 4 clips + CUPED, label EF | −0.5% | | −0.6% | |

- **Correlations:** the per-video difference correlates only weakly with the covariates (|r| ≤ 0.14).
- **Negative result:** no setting reaches the required 15% SE reduction.
- **Frozen setting:** 4 evenly spaced clips at T = 32, with the plain paired bootstrap (no CUPED).
- **Side note:** more clips shrink the sync − BiGRU gap from −0.040 to about −0.027.

### A4 (2026-11-24, before any Task 3 run finished): Task 3 design and decision rule
- **Checkpoint rule (fixed now):** the EMA weights at the end of the schedule (`--ckpt last`). No checkpoint or epoch is ever selected on VAL or on a held-out fold.
  - Under this rule the existing 40-epoch runs give, for seeds 0–2 and 4 clips:

  | Model | Best-epoch rule | End-of-training rule | Selection bias |
  |---|---|---|---|
  | sync | 3.927 | 4.058 | 0.131 |
  | tuned BiGRU | 3.967 | 3.997 | 0.030 |
  | tuned Mamba | 3.924 | 4.040 | 0.116 |

  - The paired gaps under the end-of-training rule are sync − BiGRU +0.061 (95% CI [−0.044, +0.165], p 0.26) and sync − Mamba +0.018 (p 0.60).
- **Arms:** run for all three models, seeds 0–2, with the loss from A2.

  | Arm | Schedule | Prediction |
  |---|---|---|
  | R40-last | existing 40-epoch cosine | end-of-schedule weights |
  | R20-last | 20-epoch cosine | end-of-schedule weights |
  | CYC-snap | 21 epochs, 3 cosine cycles of 7 | mean prediction of the 3 cycle-end EMA snapshots (3× inference cost, 1× training) |
  | CYC-last | the same runs | last snapshot only |

  - Per-epoch VAL is switched off (`--val-every 0`), since VAL plays no part in training under this rule.
- **Decision rule (model-neutral):**
  - The recipe is the arm with the lowest **average over the three models** of the seed-mean VAL MAE.
  - A new arm replaces R40-last only if it is at least 0.03 better than R40-last on that average **and** better for each of the three models.
  - Otherwise R40-last stays.
  - The chosen arm and checkpoint rule are used unchanged in Task 2 and Task 6.

### A5 (2026-11-24, before any Task 3 arm result was read): corrections to A3, A4 and the power section
No decision rule changes. These correct how earlier entries were described.
- **A4's "Selection bias" column is mislabelled.** Best-epoch minus end-of-training mixes two things: optimism from picking the epoch on VAL, and real overtraining (the model gets worse after its best epoch).
  - From the per-epoch single-clip VAL logs of the 40-epoch MSE runs (mean over seeds 0–2): the gap from the best epoch to the last epoch is 0.218 (sync), 0.053 (BiGRU) and 0.092 (Mamba).
  - Replacing the minimum by the minimum of a 5-epoch moving average, and the last epoch by the mean of the last 5, leaves 0.199, 0.037 and 0.081. Most of the gap is therefore a sustained rise, i.e. overtraining, not single-epoch luck.
  - This does not measure the optimism itself (the minimum is still chosen on VAL, and EMA makes neighbouring epochs correlated). Measuring it needs an epoch chosen on data not used for scoring.
  - So R40-last is a late stopping point that penalises sync and Mamba more than BiGRU, and it must not be read as "the unbiased ranking". R20-last and CYC test schedules whose low-lr end falls near the best epoch.
- **Equivalence:** an earlier report said TOST at ±0.10 holds for both comparators. That used best-epoch checkpoints. Under R40-last the 90% CI of sync − BiGRU is [−0.027, +0.148], outside the margin; sync − Mamba is [−0.042, +0.078], inside. TOST is decided on the recipe frozen for Task 2, not on either of these.
- **CUPED covariate deviation in A3:** the plan specified the identity model on the same (multi-rate) input. No such run exists, so `pe3_identity_ema` (3-frame-stack input) was used, and the script wrongly called it pre-specified. The result (|r| ≤ 0.14, SE change below 1% for sync − BiGRU) is therefore for that substitute.
- **A2 was decided on best-epoch VAL scores**, as A2 is written, after A4 had fixed the end-of-training rule. Its 0.071 gain (0.075 on seeds 1–2 alone, without the seed that triggered it) has not been confirmed under the end-of-training rule.

### A6 (2026-11-25, before any CV run): Task 3 result and the recipe the frozen rules give
Sources: `scripts/task3_schedule.py --loss huber` → `results/task3_val_huber.json`; `scripts/task3_decide.py` → `results/task3_decision.json`. All VAL, 4 clips, T = 32, seeds 0–2, Huber loss (from A2). All 27 runs reached their last epoch. sync = 3 layers, d_state 32.

| Arm | sync | BiGRU | Mamba | average | sync − BiGRU (95% CI, p) | sync − Mamba (95% CI, p) |
|---|---|---|---|---|---|---|
| R40-best (old rule, epoch picked on VAL) | 3.864 | 3.995 | 3.874 | — | −0.132 [−0.210, −0.056] 0.001 | −0.011 [−0.064, +0.041] 0.69 |
| R40-last | 4.092 | 3.996 | 4.020 | 4.036 | +0.096 [−0.008, +0.199] 0.072 | +0.072 [−0.000, +0.143] 0.050 |
| R20-last | 3.930 | 4.014 | 3.900 | 3.948 | −0.084 [−0.162, −0.005] 0.037 | +0.030 [−0.023, +0.083] 0.26 |
| CYC-snap | 3.973 | 4.106 | 3.967 | 4.016 | −0.132 [−0.202, −0.064] <0.001 | +0.006 [−0.031, +0.044] 0.74 |
| CYC-last | 3.961 | 4.084 | 3.922 | 3.989 | −0.123 [−0.209, −0.038] 0.005 | +0.039 [−0.008, +0.087] 0.11 |

- **A4 decision: R40-last stays.** No new arm passes, because tuned BiGRU is worse under each of them (R20-last +0.018, CYC-snap +0.110, CYC-last +0.088), so the "better for each model" condition fails. R20-last has the lowest average (−0.088 vs R40-last).
- **Consequence on VAL:** under the frozen recipe sync is worse than both baselines (+0.096 vs BiGRU, +0.072 vs Mamba). The −0.132 best-epoch gap does not hold under the end-of-training rule.
- **Contradiction with A2:** the Huber adoption rule is met on best-epoch scores (3-layer Huber 3.864 vs 3-layer MSE 3.935 and 2-layer MSE 3.927), but not on end-of-training weights (4.092 vs 4.121, p 0.41, and vs 2-layer MSE 4.058, +0.034, p 0.33). A2 is not undone here.
- **Equivalence (±0.10, 90% CI of seed-averaged errors):** sync vs Mamba holds under R40-best, R20-last, CYC-snap and CYC-last, and fails under R40-last ([+0.012, +0.131]). sync vs BiGRU fails under every arm. This replaces A5's statement about Mamba (which was for the 2-layer MSE models).
- **Task 2 power, recomputed on the statistic Task 2 uses** (k = 2 seeds, predictions averaged per video, n = 7465; CV models train on 5972 videos, so this is approximate):

  | Arm | gap vs BiGRU | SE | power at that gap (α 0.05 / Holm 0.025) | power at half the gap |
  |---|---|---|---|---|
  | R40-last | +0.046 | 0.0239 | 0.49 / 0.38 | 0.16 |
  | R20-last | −0.110 | 0.0181 | 1.00 / 1.00 | 0.86 |
  | R40-best | −0.140 | 0.0176 | 1.00 / 1.00 | 0.98 |

  - 2 seeds per fold are enough against BiGRU under R20-last or R40-best, and not under R40-last, where 3 seeds (gap +0.027, power 0.22) do not help either.
  - Against Mamba the power is 0.35–0.60 at the observed gaps under these three arms, so a difference from Mamba is not a target; Task 5 (TOST) covers it.
- **Recipe as the frozen rules give it:** 40-epoch cosine, Huber δ = 0.25, EMA 0.999, lr 1e-3, batch 16, T = 32, stride 2, loop pad, pool-valid, multi-rate input; sync 3 layers d_state 32, tuned BiGRU dropout 0.1, tuned Mamba input dropout 0.2; end-of-training EMA weights; 4 evenly spaced clips; plain paired bootstrap; 5-fold CV on TRAIN as primary endpoint, official VAL as key secondary, 2 seeds per fold.
- **Task 6 ensembles:** the locked recipe in "Averaged models" is replaced by this recipe (members are seeds 0 to K−1, no selection). The exclusion of "L1/Huber" and "3 layers" there applied to the Phase 5 search and is superseded by A2 for the locked recipe only.
- **Open, for the user to decide before Task 2 starts (nothing changed yet):**
  1. **Checkpoint rule.** `--fold` runs pick `best.pt` on the official VAL split, which is disjoint from the held-out TRAIN folds. Scoring CV with the VAL-selected epoch is therefore not selection-biased on the primary endpoint, unlike on VAL itself. A4 forbids this rule; using it would be a post-hoc amendment, made after seeing VAL results and before any CV result.
  2. **Parameter count.** sync has 2.287M parameters against about 1.74M for the baselines.
  3. **Seeds per fold** (2 or 3).

### A7 (2026-11-25, user's decisions after A6, before any grid or CV run)
The pre-change results are in A6's table. These decisions supersede A4's decision rule and checkpoint rule, and A2's adoption. Nothing was run between A6 and A7 except the code below, its unit tests and a 64-video smoke run (deleted); no CV run exists.

**1. Checkpoint rule (primary): inner split.** In every CV fold, 10% of the four training folds is held out as an inner selection set (`dataset.inner_mask`; seeded by the fold seed and the fold index, so it is the same for every model and seed, and it is never the scored fold). The epoch with the lowest inner-set MAE (EMA weights, one clip per video, the same pass as the per-epoch VAL log) is scored on the held-out fold. Code: `train.py --inner-frac 0.1` → `best_inner.pt`; tests `TestInnerSplit`.
- The same run gives three weight sets, all reported: **inner-selected (primary)**, end of schedule (secondary; for a cyclic schedule the mean of the cycle-end snapshot predictions), and VAL-selected `best.pt` (secondary). The primary is fixed now and is not changed after the CV numbers exist.
- Provenance: the original Task 3 text lists "the EMA weights at the end of the schedule, or select the epoch on an inner split carved from TRAIN". A4 took the first. This takes the second. It is independent of VAL, the split sync was tuned on, but the switch was made after A6 showed the first option unfavourable to sync.
- Nested CV (select on a fold, score on another) is not used.
- The inner split also applies to the models for the VAL key secondary endpoint and the TEST second look: trained on 90% of TRAIN with the same inner 10%, epoch selected on the inner set, so neither VAL nor TEST selects an epoch. VAL is still used for the schedule choice in item 2, so the VAL key secondary keeps a mild bias, equal for all models. This is a design choice made here, not by the user.

**2. Schedules: per-model, equal tuning budget.** Grid, for each of the three models, MSE loss, seeds 0–2: cells `C40` (40-epoch cosine, end-of-schedule weights; existing runs), `C20` (20-epoch cosine, end of schedule), `S21` (21 epochs = 3 cycles of 7, mean of the 3 cycle-end EMA snapshots), `S42` (42 epochs = 3 cycles of 14, same snapshot mean).
- Selection rule: the cell with the lowest mean over seeds of VAL MAE (4 clips), per model. `scripts/schedule_grid.py` computes it; the chosen cells and all numbers are recorded in A8 and committed before the CV starts. In the CV the model is trained with its chosen schedule; its primary weights are still the inner-selected epoch, whatever the cell's own end-of-schedule product was.
- This replaces the A4 condition that a schedule must help all three models, and the original Task 3 acceptance ("obtained for sync and both baselines"). The hard rule "anything applied to sync is applied identically" is read as an equal tuning budget and the same rule for every model, as the user decided.
- The shared 40-epoch result (C40 for every model) is reported as a secondary: on VAL from the existing runs, and in the CV as extra runs after the primary CV for any model whose chosen cell is not C40.

**3. Locked configuration: 2-layer MSE.** sync = `sync_novol_fixed` (2 layers, 1.744M parameters); tuned BiGRU = `bigru_drop1` (1.743M); tuned Mamba = `mamba_ind2` (1.729M); MSE loss for all three; everything else as in v1. The 3-layer Huber variant is not the proposed model: under end-of-training weights it failed its own adoption rule (A6: 4.092 vs 4.058 for the 2-layer MSE model). The baselines are not resized. This reverts A2's adoption; the Huber results stay reported. The fairness condition holds because all three stay on MSE. The ensemble recipe is again v1's locked recipe, with item 2's schedule and item 1's rule.

**4. Seeds per fold: 2**, predictions averaged within each fold before forming the out-of-fold vector.

**5. First-class finding, reported however the CV lands** (also if the CV shows a sync advantage). Wording limited to what the data show:
- On VAL the best-epoch advantage of sync over tuned BiGRU (3-layer Huber: −0.132 [−0.210, −0.056]) does not hold under end-of-training weights of the 40-epoch schedule (+0.096, p 0.072; sync − Mamba +0.072, p 0.050). Under the 20-epoch schedule's end-of-training weights sync is ahead of BiGRU (−0.084, p 0.037) and not significantly different from Mamba (+0.030, p 0.26). So "sync is behind under final weights" is true for the 40-epoch schedule, not for every schedule. These are the Huber 3-layer runs; the MSE 2-layer numbers are in A4/A5.
- sync and Mamba get worse late in training, BiGRU hardly at all (40-epoch best-to-last: sync 0.218, Mamba 0.092, BiGRU 0.053 in the single-clip logs; smoothed 0.199, 0.081, 0.037: A5).
- The 0.228 gap between sync's best-epoch score (3.864) and its final-weights score (4.092) is not called a "selection artefact" in the report. A5 found, for the 2-layer MSE runs, that most of a similar gap (0.199 of 0.218 after smoothing) is sustained late degradation; that analysis was not done for the 3-layer Huber runs. The CV measures it on data not used for choosing: how much better the inner-selected weights are than the final weights on the held-out folds, and how the VAL-selected ones compare.

**6. Mamba: no superiority claim.** Task 5 (TOST, margin ±0.10, 90% CI) is run on the CV out-of-fold predictions (same statistic as the primary endpoint; sync − Mamba), VAL shown as descriptive, next to parameters and FLOPs of the two heads. sync − BiGRU gets the TOST only if the primary and key secondary are not significant.

Unchanged: primary endpoint (CV out-of-fold MAE, sync − tuned BiGRU, paired bootstrap, 10,000 resamples, seed 0) and the Holm correction over {primary, VAL key secondary}; 4 evenly spaced clips for evaluation; TEST untouched until the declared second look.

### A8 (2026-11-25, before the seeds-3/4 runs exist): talk of 2026-11-27, stop of Task 2, snapshot-rule result and its limits
Decisions below are the user's, made after the Task 3 results (A6) were known. Sources: `scripts/headline.py` (VAL, 4 clips, T = 32) → `results/headline_val.json`. TEST is untouched.

**1. Task 2 stopped.** No CV run was started. The schedule grid of A7 was stopped 4 minutes into its first run (`pe3xd24x1_sync_novol_fixed_ema20_s0`, partial, no result, not evaluated). A7's items 1–4 (inner-split CV, per-model schedules, 2-layer MSE lock) are **not run**; they stay in the file as the plan for a later CV.

**2. Primary validation result for the talk (user's choice): the snapshot rule.** 3 cosine cycles of 7 epochs, the mean prediction of the 3 cycle-end EMA snapshots, per seed; seed-averaged |error|. It is *not* best-epoch-biased: no epoch or checkpoint is picked on VAL (the snapshots are fixed by the schedule), and it is the same for all three models.
- **What it is not free of, stated wherever the result is shown:**
  1. The snapshot arm was chosen as headline after all five arms' VAL results were known. Under the decision rule frozen before they existed (A4) it did not qualify (average change −0.021 against the required −0.03; BiGRU +0.110 worse).
  2. The sync configuration (3 layers, d_state 32, Huber) was chosen on VAL among about a dozen variants (A2), failed its own adoption rule under end-of-training weights (A6), and was set aside in A7 in favour of 2-layer MSE. It is used here because the only cyclic runs for all three models are of this configuration.
  3. Parameters: sync 2,287,090; tuned BiGRU 1,742,593; tuned Mamba 1,729,025. The sync model has 31% more parameters than BiGRU.
  4. **The baselines were tuned under the 40-epoch schedule, and BiGRU is worse under the cyclic one (4.106 against 3.996 with 40-epoch final weights).** Against BiGRU's own 40-epoch final weights the snapshot-rule sync is −0.023 [−0.096, +0.051] (p 0.53); against BiGRU's MSE 40-epoch weights −0.024 (p 0.57); against BiGRU's 20-epoch final weights −0.040 (p 0.18).
- **Values, seeds 0–2 (VAL):** sync 3.973, BiGRU 4.106, Mamba 3.967. sync − BiGRU −0.132 [−0.202, −0.064], p 0.0004 (same schedule, same protocol). sync − Mamba +0.006 [−0.031, +0.044], TOST ±0.10 satisfied (90% CI [−0.025, +0.037]).
- **Each model under its own best rule without epoch picking** (VAL; the same 4 rules for each model): sync 20-epoch final weights 3.930, BiGRU 40-epoch final weights 3.996, Mamba 20-epoch final weights 3.900; sync − BiGRU −0.066 [−0.137, +0.005] (p 0.072), sync − Mamba +0.030 [−0.023, +0.083] (p 0.26). The full rule-by-rule matrix is in `results/headline_val.json`.
- **Reading (to be shown with the table):** under identical protocol sync beats BiGRU significantly in the snapshot arm; most of that gap is BiGRU's loss under a schedule it was not tuned for; when each model is given its own best rule the gap is about −0.07 and not significant; there is no gap against Mamba. The result supports "schedule sensitivity", not "sync is better than BiGRU".

**3. Checkpoint-rule table (five rows), as a finding.** Seeds 0–2, same three models and Huber loss, same runs as A6. Swing of the sync − BiGRU gap between the best-epoch rule and the end-of-schedule rule on the same runs: from −0.132 to +0.096 (0.228). sync and Mamba decay late in training (R40-last minus R40-best: sync +0.229, Mamba +0.146, BiGRU +0.000). Uncorrected p-values are in the table; Holm over the five rules leaves the sync − BiGRU difference significant for best-epoch, snapshot and last-snapshot only (Holm p 0.0024, 0.0020, 0.0138; 20-epoch 0.0732; 40-epoch final 0.0732). The statement "most EF papers report the best-epoch score" is not claimed: no literature survey was done.

**4. Extra seeds (tonight only, 6 runs):** snapshot schedule, Huber, the same three models, seeds 3 and 4 (`cyc3_hub`), the only training started.
- **Pre-registered membership (before these seeds exist):** 5 seeds = 0–4, all of them, no exclusion. Reported: per-seed MAE (spread), seed-averaged paired differences with 95% CI and p, TOST vs Mamba.
- Ensembles: members = seeds 0–4 of the same runs for each model (5 for each), prediction averaging; also the 3-member ensemble (seeds 0–2). The 14-run sync average (3.869) is of unmatched size and recipe (includes Phase 5 variants, no 14-run baseline average exists) and, if mentioned, is labelled so.
- The 3-seed table stays the same regardless of the 5-seed result; both are shown.

**5. Task 4 (encoder adaptation) is not run.** Not run in this phase.

**6. TEST second look:** not decided; the lineup and contrast for it must be fixed and written here before it is run. Open, flagged: the snapshot contrast is on a model configuration the locked lineup (A7) does not contain.

**Not done in this phase:** Task 2, the per-model schedule grid, parameter matching, Tasks 4, 5 (TOST on CV) and 6.

### A9 (2026-11-25 evening, before the capacity-matched runs exist): talk decisions, capacity match, equivalence
User decisions from the paste of 2026-11-25; numbers from `scripts/equivalence.py` (VAL, 4 clips; `results/equivalence_val.json`) and `scripts/headline.py`. Nothing here uses TEST.

**1. Framing accepted.** "Ahead in the snapshot arm, about level when each model gets its own best schedule"; the five-rule table is the finding. Defensible statement used on the slide: best-epoch-on-VAL is the rule this project itself used until this experiment, and it moves the sync − BiGRU gap by 0.23 on the same runs (the "most papers" statement is dropped; no survey was done).

**2. TEST: no second look.** The 2026-10-31 first look is shown exactly as it stands and is described as the second look being deliberately reserved until model and rule are final. The first look belongs to the single-rate (3-frame-stack) lineup, not to the multi-rate models of the five-rule table; the slide must say so (TEST: sync fixed 4.043, BiGRU 4.105, Mamba 4.020).

**3. Capacity-matched baselines (pre-registered before the runs):** Huber loss, 3 seeds (0–2), 20-epoch and 40-epoch cosine with end-of-schedule EMA weights, otherwise the existing protocol.
- The plan asks for "3-layer tuned BiGRU and 3-layer tuned Mamba" matched to the 3-layer Huber sync (2,287,090 parameters).
- **Deviation, logged:** the tuned BiGRU already has 3 layers (1,742,593). It is matched instead with the closest count: BiGRU 5 layers (2,335,489, +2.1% vs sync; 4 layers would be 2,039,041). Mamba 3 layers is 2,167,041 (−5.2% vs sync; the tuned Mamba has 2). Widths, dropout (0.1 / input dropout 0.2) and the rest are unchanged.
- **Reported:** MAE per rule and per seed; paired differences against sync; the change caused by the extra layers (BiGRU 5 vs 3 layers, Mamba 3 vs 2 layers, paired); whether the extra layers help the baselines more than they help sync. The available sync depth contrast (3-layer Huber vs 2-layer MSE) is confounded with the loss and is reported only as such.

**4. Equivalence (TOST, margin ±0.10, VAL, best-epoch rule of the project until A4).**
- *Single-rate models, 1,153,698 parameters for sync_fixed (3 seeds):* sync_fixed 3.963, tuned Mamba 3.970, tuned BiGRU 4.026. sync_fixed − tuned Mamba −0.007 [90% CI −0.048, +0.035]: equivalent at 0.10. sync_fixed − tuned BiGRU −0.063 [90% CI −0.120, −0.007]: equivalence fails (the interval reaches −0.120).
- *Multi-rate 3-layer Huber, sync − Mamba:* equivalent under best epoch (90% CI [−0.055, +0.033]), 20-epoch final ([−0.014, +0.074]) and snapshot average ([−0.025, +0.037]); **not** equivalent under 40-epoch final weights ([+0.012, +0.131]). sync − BiGRU is equivalent under none of the four.
- The best-epoch equivalence is the rule the talk criticises. The end-of-schedule versions of the single-rate models are being evaluated tonight (inference only) and will be reported next to it.

**5. Headline claims, what the scripts actually give (heads only; frozen encoder excluded from parameters and FLOPs):**
- *PanEcho Transformer comparison (fine-tuned on our clip protocol, lr chosen on VAL from 3e-5, 1e-4, 3e-4 and 1e-3; 3 seeds, 14,187,265 params, 0.9186 GFLOP at T = 32).* sync_fixed (1,153,698 params, 0.0718 GFLOP) − Transformer −0.176 [−0.264, −0.088], p < 0.001, 12.3 times fewer parameters, 12.8 times fewer GFLOP. **The −0.158 in the request is the HR-clock sync (sync_hr, 0.0875 GFLOP), not the 0.072 GFLOP model.** Both comparisons use the best epoch on VAL; the Transformer also overtrains (best 4.139, last epoch 4.274, mean of its 3 seeds' per-epoch VAL MAE), and its last-epoch predictions are not stored per video, so only unpaired means can be shown for it under the last rule.
- *Parameters and FLOPs vs the tuned Mamba:* sync_fixed has **1.013 times the parameters and 1.063 times the FLOPs** of Mamba (BiGRU: 1.001 / 1.035 times). "At fewer parameters and FLOPs" than the tuned Mamba is **not** true and must not be on the slide. What holds: the same size (1.3% larger) with equivalent accuracy, and 12 times smaller than the PanEcho Transformer.
- *Model identity:* the 1.15M / 0.072 GFLOP numbers are the single-rate model. The five-rule table and the checkpoint-rule finding use the multi-rate 3-layer Huber models (2.287M / 1.743M / 1.729M). They are different models and must be labelled as such on the slides.

**6. Task 4 and all other training remain off.** The only training queued after this amendment is item 3.

**Questions log (2026-11-25, nothing is blocked on these):**
1. BiGRU "3 layers": matched at 5 layers instead (item 3). Tell me if you want 4 layers.
2. Which model carries the headline claims, single-rate (1.15M) or multi-rate 3-layer (2.29M)? Both would be needed for "1.15M … equivalent to tuned Mamba … checkpoint-rule finding".
3. Wording for the Mamba comparison: "equivalent within 0.10 at the same size" (not "fewer parameters and FLOPs").
4. Single-rate TOST and the PanEcho comparison are best-epoch-rule numbers; show them, or wait for the end-of-schedule versions?

### A10 (2026-11-25 evening, before any R20-last seed-3/4 result exists): primary arm R20-last, pre-decided branches
Decisions relayed through `E:\echo_project\results\claudescienceprompt.md` (entries 1–3 and section G). Scripts: `scripts/r20_primary.py` (→ `results/r20_primary_val.json`), `headline.py`, `capacity_match.py`, `equivalence.py`. VAL only.

**1. Primary arm of the talk: R20-last** (20-epoch cosine, end-of-schedule EMA weights, Huber; sync 3 layers 2,287,090 parameters, tuned BiGRU 1,742,593, tuned Mamba 1,729,025). The user chose it after the seeds-0–2 results of all five arms were known (late amendment); it is not re-chosen after the 5-seed or capacity-matched results, and the result is reported as it falls.
- Seeds 0–2: sync 3.930, BiGRU 4.014, Mamba 3.900. sync − BiGRU −0.084 [−0.162, −0.005], p 0.037; sync − Mamba +0.030 [−0.023, +0.083], p 0.26, TOST ±0.10: passes (90% CI [−0.014, +0.074]).
- **Multiplicity:** p 0.037 is uncorrected; Holm over the five checkpoint rules gives 0.073 for this comparison (headline.py). It is the 20-epoch row of a table in which the arm was chosen after seeing it.
- BiGRU's cost of being in this arm rather than its own best end-of-schedule rule (R40-last): +0.018 (seeds 0–2, p 0.49). Its cost in the cyclic-snapshot arm was +0.110 (4.106 vs 3.996). Both are reported.
- Ensembles (R20-last, 3 members): sync 3.865, BiGRU 3.984, Mamba 3.850; sync − BiGRU −0.119 (p 0.004), sync − Mamba +0.016 (p 0.57).

**2. Pre-registered membership for this arm:** seeds 0–4 for all three models. Seeds 3 and 4 are the 6 runs of queue 11, started after this amendment; the 5-seed table and the 5-member ensemble use all five. The earlier A8 membership for the snapshot arm (seeds 0–4) is unchanged; both arms are reported.

**3. Branch rules (entry 3, copied):**
- B1: gap ≤ −0.07 with 95% CI excluding 0 → primary slide as written. B2: gap between −0.05 and −0.07, or CI crossing 0 → "ahead of tuned BiGRU, not significant at 5 seeds", and the talk leads with equivalence to Mamba and efficiency. B3: gap above −0.05 → "no reliable advantage over BiGRU", and the talk leads with the checkpoint-rule finding. `r20_primary.py` prints the branch automatically.
- A (capacity-matched baselines): if the 5-layer BiGRU at R20-last is still behind the 3-layer sync, that is the headline with parameter counts. If the extra layers close or reverse the gap, that is reported as the headline ("the sync advantage did not survive capacity matching") and the equivalence and efficiency claims become primary; no arm switch to rescue the gap. Mamba improving with its third layer is reported too.
- C (TOST): the 90% interval of the R20-last arm is reported; if it fails 0.10, say equivalence was not established; the margin is not changed.
- D (ensembles): a secondary slide only if sync beats both equally sized baseline ensembles with CIs excluding 0; members are seeds 0–K−1, never chosen by score.
- F: anything not covered takes the option that makes sync look worse, logged.

**4. Corrections accepted (section G):** (a) the 1.15M / 0.072 GFLOP numbers are the single-rate sync and the checkpoint-rule table is the multi-rate 3-layer Huber sync (2.29M); they are labelled separately on every slide. (b) PanEcho Transformer comparison: −0.176 [−0.264, −0.088], p < 0.001 (the −0.158 of entry 1 is dropped; it was the HR-clock variant). (c) The "fewer parameters and FLOPs than tuned Mamba" claim is deleted; the claim is "statistically equivalent to a tuned bidirectional Mamba at the same size", and the efficiency argument is against PanEcho's Transformer only. (d) Capacity matching: 5-layer BiGRU (2,335,489) and 3-layer Mamba (2,167,041). (e) All single-rate numbers are labelled best-epoch-selected until the end-of-schedule evaluations (queue 10) land; then the last-weights number is shown if it differs. (f) The TEST slide says the first look covered the single-rate models only and there will be no second look.

**5. Wording note (mine, for the user):** entry 2's "the measured ranking depends on the checkpoint rule far more than on the architecture" is stronger than the data. The data support: the sync − BiGRU gap moves 0.23 between rules, which is larger than every single-rule sync − BiGRU gap measured (at most 0.13) and than the sync − Mamba gaps (at most 0.07).

**6. Off, unchanged:** no TEST look, no cross-validation (Task 2), no encoder adaptation (Task 4).

### A11 (2026-11-25 late evening, after queue 10, before any seed-3/4 R20-last or queue-12 result was read): capacity match, single-rate last weights
Scripts: `capacity_match.py` (→ `results/capacity_match_val.json`), `equivalence.py --last` (→ `results/equivalence_val.json`). VAL, 4 clips, T = 32, seeds 0–2, seed-averaged per-video |error|, bootstrap over videos. All p values uncorrected.

**1. Capacity match (A9 item 3, pre-registered; multi-rate, Huber, end-of-schedule weights).** Parameters: sync 3 layers 2,287,090; BiGRU 3 layers (tuned) 1,742,593, 5 layers (matched) 2,335,489; Mamba 2 layers (tuned) 1,729,025, 3 layers (matched) 2,167,041.

| Rule | sync | BiGRU 3L | BiGRU 5L | Mamba 2L | Mamba 3L |
|---|---|---|---|---|---|
| R20-last | 3.930 | 4.014 | 4.028 | 3.900 | 3.906 |
| R40-last | 4.092 | 3.996 | 3.998 | 4.020 | 4.014 |

- R20-last, sync − matched BiGRU: −0.098 [−0.186, −0.008], p 0.032 (per seed −0.085 / −0.045 / −0.163). **Branch A: the matched BiGRU is still behind sync, so this is the headline with the parameter counts stated.**
- The extra layers changed neither baseline: BiGRU 5L − 3L +0.014 (p 0.47) at R20-last, +0.002 (p 0.95) at R40-last; Mamba 3L − 2L +0.006 (p 0.74), −0.007 (p 0.79).
- sync − matched Mamba at R20-last: +0.024 [−0.033, +0.081], p 0.41; 90% CI [−0.024, +0.073], TOST(0.10) passes. Mamba is ahead by this estimate and remains the best single model.
- **What the headline must carry with it:** at R40-last the order reverses (sync − matched BiGRU +0.094 [−0.017, +0.205], p 0.095; sync − matched Mamba +0.079 [+0.008, +0.150], p 0.030, TOST fails). sync R20-last against the matched BiGRU's own best end-of-schedule rule (R40-last) is −0.068 [−0.145, +0.011], p 0.088: not significant.

**2. Single-rate models under end-of-schedule weights (section G5; the 40-epoch runs of the 1.15M models, MSE).**

| Rule | sync_fixed | sync_hr | tuned Mamba | tuned BiGRU | PanEcho Transformer |
|---|---|---|---|---|---|
| best epoch on VAL | 3.963 | 3.982 | 3.970 | 4.026 | 4.139 |
| end of schedule | 4.219 | 4.181 | 4.148 | 4.172 | 4.274 (mean of the epoch logs) |
| swing (last − best) | +0.256 | +0.200 | +0.178 | +0.146 | +0.135 |

- **Equivalence to tuned Mamba does not hold under end-of-schedule weights:** +0.072 [−0.007, +0.151], p 0.072; 90% CI [+0.005, +0.137], TOST(0.10) fails (under best epoch: −0.007, 90% CI [−0.048, +0.035], passes). By branch C the interval is reported, equivalence is called "not established" for the single-rate model at that rule, and the margin is not changed.
- **The PanEcho-Transformer win does not survive as it stands:** −0.176 [−0.264, −0.088] is best epoch against best epoch. With our end-of-schedule weights against the Transformer's best epoch (conservative, two different rules) sync_fixed is +0.080 [−0.027, +0.188], p 0.15. End of schedule against end of schedule is −0.055 as a difference of seed means, with no interval because the Transformer's end-of-schedule per-video predictions were not saved.
- **The "state-space models decay, the GRU does not" statement holds only for the multi-rate 40-epoch Huber runs.** In the single-rate MSE runs all five models are worse at the end than at their best epoch, the BiGRU by 0.146 and the Transformer by 0.135. Part of any such swing is the optimism of picking the epoch on VAL, not late decay.

**3. Queue 12 (pre-registered here, decisions on VAL only, no TEST).**
- (a) PanEcho's Transformer retrained with the reported settings (our protocol, lr 3e-4, seeds 0–2), `panecho_probe.py --save-last`, which writes to new folders and refuses TEST. Two earlier trainings of it gave identical epoch logs, so the retrain is accepted only if its per-epoch VAL MAE log matches the reported run within 1e-4. Its result replaces the −0.055 point estimate with a paired number: sync_fixed − Transformer, end of schedule for both. Slide rule (G5): both numbers are shown with the rule each used, whichever way it comes out; the conservative +0.080 is listed as a third line.
- (b) Capacity-matched baselines (5-layer BiGRU, 3-layer Mamba) at R20-last, seeds 3 and 4: a declared extension, decided after the 3-seed result was read. The 3-seed result stays the pre-registered one; the 5-seed numbers are reported next to it, whatever they are.

**4. Off, unchanged:** no TEST look, no cross-validation (Task 2), no encoder adaptation (Task 4). R20-last stays the primary arm.

### A12 (2026-11-25, after queue 11, before any queue-12 result was read): 5-seed R20-last, branch B2, and how branches A and B combine
Script: `r20_primary.py` (→ `results/r20_primary_val.json`), `headline.py`. VAL, 4 clips, T = 32, Huber, end-of-schedule weights, seeds 0–4 (membership fixed in A10). p values uncorrected; the bootstrap resamples videos only, so seeds are treated as fixed.

| Model | Seeds 0/1/2/3/4 | Mean | SD |
|---|---|---|---|
| sync, 3 layers (2,287,090) | 3.949 / 3.951 / 3.890 / 4.002 / 3.911 | 3.941 | 0.043 |
| tuned BiGRU, 3 layers (1,742,593) | 4.046 / 3.997 / 3.998 / 4.001 / 3.977 | 4.004 | 0.025 |
| tuned Mamba, 2 layers (1,729,025) | 3.904 / 3.900 / 3.897 / 3.937 / 3.877 | 3.903 | 0.021 |

- **sync − BiGRU −0.063 [−0.139, +0.012], p 0.10** (3 seeds: −0.084, p 0.037; per seed −0.096 / −0.046 / −0.109 / +0.001 / −0.066). **Branch B2: "ahead of tuned BiGRU, not significant at 5 seeds"; the talk leads with the equivalence-to-Mamba and efficiency claims (B2 as written).**
- Seeds 3 and 4 alone (post hoc, they had not been seen when the arm was chosen; seeds 0–2 had): sync − BiGRU −0.033 [−0.119, +0.052], p 0.46; sync − Mamba +0.050 [−0.018, +0.119], p 0.14. The 3-seed gap was partly seed luck in the seeds that informed the choice of arm.
- **sync − Mamba +0.038 [−0.012, +0.088], p 0.12; 90% CI [−0.002, +0.079], TOST(0.10) passes** (branch C: equivalence is established at R20-last, 5 seeds). Mamba is still ahead by point estimate.
- Ensembles, 5 members, fixed: sync 3.865, BiGRU 3.973, Mamba 3.844; sync − BiGRU −0.108 [−0.188, −0.028], p 0.007; sync − Mamba +0.021 [−0.032, +0.075], p 0.41. **Branch D not met** (not better than both baselines' ensembles): reported, no secondary slide.

**Branches A and B disagree and the prompt does not say which governs.** Branch A (capacity match, 3 seeds): sync − matched BiGRU −0.098, p 0.032, "that becomes the headline". Branch B (tuned BiGRU, 5 seeds): B2. By rule F the option that makes sync look worse is taken: **B2 governs the wording; no slide calls sync significantly ahead of BiGRU.** The matched result is reported beside it with its seeds and parameter counts. Reason independent of the wording: the matched BiGRU (4.028) is the weaker of the two BiGRUs (tuned 4.014 on seeds 0–2), so beating it is a lower bar. This holds whatever the 5-seed matched numbers of queue 12 turn out to be; they are reported but do not change the headline. The alternative (headline from branch A alone) is logged and not taken.

**What B2's "lead with" claims rest on, as of now.** (a) Equivalence to Mamba: passes at R20-last (5 seeds; also matched size, 3 seeds) and at CYC-snap (where sync is 0.037 worse, p 0.042); fails at R40-last and for the single-rate model under end-of-schedule weights. (b) Efficiency, only against PanEcho's Transformer, only for the single-rate model, and only best-epoch-established until queue 12a reports. (c) The checkpoint-rule finding needs neither.

**Off, unchanged:** no TEST look, no cross-validation, no encoder adaptation.

### A13 (2026-11-26, before the third Transformer seed or any 5-seed matched result was read): talk framing, efficiency decision rule
Source of the decisions: `claudescienceprompt.md` entries 5 and 6. Deliverable: `scripts/talk_numbers.py` → `results/talk_numbers.md`, `results/talk_numbers.json`, `results/talk_figs/` (VAL only; the TEST rows quote the 2026-10-31 first look as published in README.md).

1. **Talk order:** the checkpoint-rule finding leads (Entry 5, with Entry 6's wording). The finding is stated as checkpoint-rule sensitivity differing by model and by setting (multi-rate swings sync +0.229, Mamba +0.146, BiGRU +0.0005; single-rate swings +0.135 to +0.256, BiGRU included), not as an architecture law. The R40-last equivalence failure is a limitation, not support. The BiGRU comparison is stated with its 5-seed interval. Final model: multi-rate 3-layer sync (2,287,090 params); the single-rate 1.15M model appears only in the efficiency comparison.
2. **Efficiency decision rule, fixed before the third Transformer seed is read:** the claim that the single-rate sync (1,153,698 params) beats the PanEcho Transformer (14,187,265 params) goes in the defend column only if the paired end-of-schedule difference (seeds 0–2, VAL, both models at the end of schedule) has a 95% CI entirely below 0. Otherwise it goes in the second column with its interval. If the third seed does not land, no paired end-of-schedule result is quoted and the claim stays a footnote with the best-epoch rule named. A 2-seed result is not quoted.
3. **Corrections to the prompt's wording, found by checking against the saved results:** (a) the fresh-seed gap is −0.0325, which rounds to −0.032 (A12 and Entry 4 wrote −0.033; the fresh-seed sync − Mamba gap is +0.0495, written as +0.050 in A12); (b) "Mamba is the best single model" holds under R20-last, CYC-snap and CYC-last, not under R40-best (sync) or R40-last (BiGRU); (c) the gap shift (+0.228) is 1.7–3.6 times the sync − BiGRU gaps at single rules (0.063–0.132), not "two to four times 0.06–0.10", and nothing was measured for other papers; (d) the restatement of the R40-last equivalence failure is shown for the tuned 2-layer Mamba only (the matched 3-layer Mamba has no best-epoch evaluation); (e) matched-size equivalence was tested at R20-last and R40-last only; CYC-snap used the 2-layer Mamba; (f) the TEST baselines of the first look were untuned.
4. **Off, unchanged:** no TEST look, no cross-validation, no encoder adaptation.

### A14 (2026-11-26 about 02:00, before any seed 5–9 run was started and before the paired Transformer result or any 5-seed matched result was read): R20-last extended to a fixed N of 10 seeds
Source: the user's message of 2026-11-26 about 01:50 (three additions: 10 seeds, 5-seed matched rows, slide outline). Scripts: `scripts/r20_seeds10.py` (→ `results/r20_seeds10_val.json`), queue 13. VAL only.

1. **Runs.** R20-last (multi-rate, Huber, 20-epoch cosine, end-of-schedule EMA weights, 4 clips, T = 32), seeds 5–9, sync 3 layers (2,287,090), tuned BiGRU 3 layers (1,742,593), tuned Mamba 2 layers (1,729,025): 15 runs, same commands as seeds 3–4; `args.json` is compared automatically with seed 4 (only `run` and `seed` may differ). `r20_primary.py` is capped at seeds 0–4 so it cannot pick up seeds 5–9 early. Evaluation output of seeds 5–9 goes to log files that are not read before the single analysis.
2. **What "fixed N" covers and what it does not.** N = 10 is fixed, the analysis happens once at 10, and no number from seeds 5–9 is seen before it, so there is no peeking inside the extension. It was **not** decided before seeing any result: the 3-seed gap (−0.084, p 0.037) and the 5-seed gap (−0.063, p 0.102) had both been read, and this is a second extension, made after a non-significant 5-seed result. Therefore (a) the 5-seed and 10-seed numbers are reported side by side; (b) seeds 5–9 alone are reported as a separate row, the only seeds nobody had seen when the extension was decided; (c) the 10-seed p is given as computed and multiplied by 3 (Bonferroni over the looks at K = 3, 5, 10).
3. **Expected effect of the extension, computed on seeds 0–4 before any new run.** sync − BiGRU: standard error from video sampling 0.038, from seeds 0.020 (per-seed SD 0.044); per-video variance of the difference 1.60 persistent and 1.41 seed noise, so the video SE is projected to go from 0.038 (K = 5) to 0.037 (K = 10) and no lower than 0.035 at any K. sync − Mamba: video SE 0.025, seed SE 0.013. The message's statement that seed noise is the dominant uncertainty is **not** what these results show: video sampling (n = 1288) is about twice as large, and more seeds do not reduce it. The extension steadies the point estimate and gives a fresh replicate; it will hardly narrow the interval. At K = 10 the sync − BiGRU 95% CI excludes 0 only if the gap is at or below about −0.072. Because the pre-registered bootstrap resamples videos only, a two-way bootstrap (seeds and videos) is reported as a secondary interval.
4. **Endpoint and pre-decided wording (10 seeds, sync − tuned BiGRU; entry 3's thresholds unchanged).** Per-video error averaged over seeds, paired difference, bootstrap over videos (10,000, seed 0); sync − Mamba with the 90% CI and TOST ±0.10 (margin not changed).
   - Gap ≤ −0.07, 95% CI below 0 and p × 3 < 0.05: it counts, as the user decided; the row goes in the "defend" column as "ahead of tuned BiGRU at 10 seeds", with the CI, the three looks and the smaller size of the tuned BiGRU (1.74M vs 2.29M) in the same sentence.
   - CI below 0 but one of the other two conditions fails: ahead by point estimate; "not significant after correcting for the three looks"; the B2 wording stays.
   - CI crossing 0: B2 wording stays. Gap above −0.05: B3, "no reliable advantage over tuned BiGRU". A reversal is reported in the same place and the same size as a gain would be.
   - In every case the checkpoint-rule finding still leads the talk, R20-last stays the primary arm, and the final model does not change.
   - Equal-size ensembles (10 members, seeds 0–9, fixed): one line with both comparisons; branch D unchanged.
5. **Failures.** One retry per failed run, from scratch: `train.py` would resume from a partial checkpoint with another random stream, so a partial run folder is renamed (kept, not deleted) first. A run that writes nothing for 12 minutes is stopped and counts as failed. A run that fails twice is logged and left out; the analysis is then run once on the seeds for which all three models exist, and K is stated on every number.
6. **Capacity-matched rows to 5 seeds** (A11 item 3(b), unchanged: the 3-seed result stays the pre-registered one, the 5-seed numbers are shown next to it). In queue 12, `bigru_l5_drop1` seed 3 crashed (00:45:53, MemoryError: Windows virtual memory exhausted, WSL/Docker VM at 8.2 GB) and `mamba_l3_ind2` seed 3 hung from 00:46:34 after a data-loading worker died (stopped 01:44:31). Neither finished an epoch, so no result existed. Both get their one retry in queue 13. Queue 13 sets OPENBLAS_NUM_THREADS=1 to save memory (data loading of these models does no linear algebra). At the time of the matched 5-seed rows, sync has seeds 0–4 in that comparison; the 10-seed sync numbers are not mixed into it.
7. **Off, unchanged:** no TEST look, no cross-validation, no encoder adaptation.

### A15 (2026-11-26 about 02:50, after queue 12 and the matched retries of queue 13, before any seed 5–9 result exists): efficiency result, 5-seed matched rows
Scripts: `talk_numbers.py` (→ `results/talk_numbers.md`), `capacity_match.py`, `equivalence.py --last`. VAL, n = 1288, p uncorrected unless stated.

1. **Efficiency (rule fixed in A13): footnote.** The Transformer retrain reproduces the reported run (per-epoch VAL MAE log difference 0, seeds 0–2). Single-rate, MSE, 40-epoch cosine, end of schedule for both: sync fixed clock (1,153,698) − PanEcho Transformer (14,187,265) −0.055 [−0.165, +0.056], p 0.334. The interval is not entirely below 0. At the same rule the tuned Mamba (1,139,201) − Transformer is −0.126 [−0.236, −0.017], p 0.023, and the tuned BiGRU (1,152,769) −0.102 [−0.216, +0.013], p 0.088; both are reported beside it.
2. **Capacity-matched rows, R20-last, 5 seeds (declared extension, A11; the 3-seed rows stay the pre-registered ones).** sync (2,287,090) − matched BiGRU (2,335,489) −0.085 [−0.170, −0.002], p 0.045; with the two looks (3 and 5 seeds) 0.089; per seed −0.085 / −0.045 / −0.163 / +0.008 / −0.143. sync − matched Mamba (2,167,041) +0.028 [−0.022, +0.079], p 0.281, 90% CI [−0.014, +0.071], TOST ±0.10 passes. Layer effects: BiGRU 5L − 3L +0.022 (p 0.139), Mamba 3L − 2L +0.010 (p 0.474). B2 governs the wording (A12 fixed this before these numbers existed); the R40-last reversal (+0.094, 3 seeds) is shown beside it.
3. **Retries.** Both matched seed-3 runs completed on their one retry (20 epochs each). Queue logs 8 and 10–12 print "exit=0" regardless of the real exit code (`$?` read after a command substitution); epoch counts of all runs used in R20-last and R40 rows were checked (20 and 40).

### A16 (2026-11-26 06:55, after the single A14 analysis): 10-seed result
Script: `r20_seeds10.py --final` (run once by queue 13 at 06:50 → `results/r20_seeds10_val.json`), `talk_numbers.py`. VAL, n = 1288, R20-last, multi-rate, Huber.
- All 15 seed 5–9 runs completed on the first attempt; `args.json` identical to seed 4 except run and seed. K = 10.
- sync − tuned BiGRU: 10 seeds −0.075 [−0.151, −0.002], p 0.045, p × 3 looks 0.134, two-way (seeds and videos) [−0.157, +0.004], sync lower in 9/10 seeds; seeds 5–9 alone −0.087 [−0.166, −0.010], p 0.026 (× 3: 0.077). **Pre-decided wording (item 4): "ahead by point estimate, not significant after the look correction"; B2 wording stays.**
- sync − tuned Mamba: 10 seeds +0.040, 90% CI [+0.001, +0.080], TOST ±0.10 passes. MAE sync 3.938, BiGRU 4.013, Mamba 3.898.
- 10-member ensembles: sync 3.855, BiGRU 3.978, Mamba 3.830; sync − BiGRU −0.123 (p 0.003), sync − Mamba +0.024 (p 0.330). Branch D not met.
- Standard error from videos 0.038, from seeds 0.011, as projected in item 3. Seeds 5–9 are new seeds on the same videos.

### A17 (2026-11-26 12:45, before any post-talk run): post-talk plan, measuring instrument, masked-feature-pretraining prediction
User decisions of 2026-11-26 (Entry 9 accepted in full; reply in `claudecoderesponse.md` Entry 10). Nothing below runs before the talk. TEST, cross-validation runs, encoder adaptation and any GPU run stay off until then.

**1. Wording.** R20-last is a late amendment (A10), chosen after seeing seeds 0–2 of all five rules. It is never called pre-registered. What was fixed in advance: the seed counts (A8, A10), the 10-seed analysis (A14) and the efficiency rule (A13).

**2. Measuring instrument for anything new: cross-validation inside TRAIN, by default, not as an option.** VAL has been used for dozens of decisions and is spent; from now on VAL numbers are descriptive only.
- **Folds and splits:**
  - 5 folds of the 7465 TRAIN videos (`cardiac.dataset.cv_folds`, fold seed 0); each run holds out one fold.
  - An inner selection set of 10% of the training folds (`--inner-frac 0.1`, A7) gives `best_inner.pt`.
- **Recipe (locked):**
  - multi-rate input, Huber δ 0.25, AdamW 1e-3, weight decay 1e-4, EMA 0.999, batch 16, 40-epoch cosine, 4 clips at evaluation.
  - Two seeds per fold (A7), i.e. 10 training runs per arm.
- **Two readings of every run on its held-out fold:**
  - the inner-selected epoch (primary, as in A7);
  - the end-of-schedule weights (`last.pt`).
- **Statistics:**
  - per-video |error| averaged over the two seeds; each of the 7465 videos is predicted once per seed;
  - paired bootstrap over videos (10,000 resamples, seed 0); TOST ±0.10 for any equivalence statement.
  - Projected precision, to be checked: video SE of a paired gap about 0.038 × √(1288 / 7465) ≈ 0.016.
- **Claims against another block need capacity-matched baselines in the same CV.**
- **TEST is looked at once,** at the end of the post-talk programme, for the final configuration only, declared as the second look. Analysis code: `scripts/cv_compare.py` (written before any CV result; not yet committed).

**3. Order of the post-talk work (Entry 9, accepted):**
1. Masked feature pretraining of the block (item 4).
2. Cheap checks: final-state readout; trapezoidal discretisation of Δt.
3. Gated DeltaNet, only with its prediction written here before its first run.
4. EchoCardMAE, blocked until its licence and pretraining split are confirmed: the repo has no LICENSE, and the split is not stated in the README.
5. LinOSS, last.

Motion channels are dropped: every block's depthwise temporal conv already forms frame differences. Gated DeltaNet and LinOSS keep no long-context argument at T = 32.

**4. Masked feature modelling (MFM): design, fixed now and not tuned on any evaluation set.**
- **Code:**
  - `cardiac/mfm.py`, `scripts/pretrain_mfm.py`, and `train.py --init-block`.
  - Tests: `tests/test_mfm.py`, 11 tests.
  - CPU smoke run on the real cached features (64 videos, 2 × 3 batches) on 2026-11-26. No GPU run.
- **Pretraining set:**
  - exactly the fine-tuning run's training set: the four training folds minus the inner set; no labels are read.
  - `load_block` refuses a checkpoint whose block, features, T/stride/pad, fold, fold seed or inner fraction differ from the fine-tuning run's. This was tested, and a smoke check refused fold 1 and no-fold runs for a fold-0 block.
- **Masking:**
  - half of the 32 clip positions, in spans of 4 positions (8 video frames at stride 2, wider than the 4-frame reach of the widest stack), at a random offset;
  - one learned mask vector in input-feature space; padding copies of a masked frame are masked too.
- **Target and loss:** each 768-d stream is layer-normalised; MSE on masked real frames; a linear reconstruction head on the block output, discarded after pretraining.
- **Optimisation:** 20 epochs, AdamW 1e-3, weight decay 1e-4, cosine with 5% warm-up, batch 16. The pretraining seed equals the fine-tuning seed.
- **Fine-tuning:** the locked recipe of item 2, unchanged (same learning rate). The EF head starts from scratch.
- **Sync configuration:** sync uses `clock=fixed`. Clip clocks (hr, mix, tempered) are refused because they would read the masked input.
- **Arms (each 5 folds × 2 seeds):**
  - Primary: sync 3 layers, from scratch and with MFM.
  - Secondary, run after the primary: tuned Mamba 2 layers, from scratch and with MFM (Mamba also decays, +0.146 on VAL).
  - Diagnostic: the identity head (no temporal block, one seed per fold), to measure how much of the decay sits in the head.
  - BiGRU arms are added only if a claim across blocks is wanted.
- **"Pretraining learned something"** only if its final loss divided by the clip-mean reference loss (`ratio` in log.jsonl) is below 1. Otherwise the run is reported as failed pretraining, and not re-tuned.

**5. Prediction (fixed before the first run).**
- Swing S = held-out MAE at end of schedule − held-out MAE at the inner-selected epoch, seed-averaged per video, n = 7465. On VAL, sync's corresponding swing was +0.229 (R40-last − R40-best, seeds 0–2).
- **P1 (primary):** S(sync, MFM) < S(sync, scratch). The paired ΔS = S_MFM − S_scratch has a 95% CI entirely below 0.
- **Outcome labels, decided now:**

| Outcome | Condition |
|---|---|
| closes the gap | P1 holds and the 95% CI of S(sync, MFM) includes 0 |
| reduces the gap | P1 holds and that CI stays above 0 |
| no effect | the ΔS CI includes 0 |
| worse | the ΔS CI lies entirely above 0 |

- If S(sync, scratch) itself has a 95% CI including 0 on CV, there is no decay to close. P1 is then reported as untestable, not as a success.
- **P2 (secondary, reported whatever P1 shows):** end-of-schedule MAE and inner-selected MAE, sync MFM − sync scratch. P1 does not predict a lower MAE; a smaller swing with an unchanged inner-selected MAE is a valid P1 result.
- **Risks, stated in advance:**
  1. The head overfits too. The identity head, with no temporal block, also peaks at epochs 15–20 of 40 (single-rate features, 3 seeds), and MFM pretrains only the block and its input projection, never the head. If the identity arm's swing is comparable to sync's, block-only pretraining cannot close the gap. A null P1 then says nothing against MFM as a representation learner.
  2. Fine-tuning at the unchanged learning rate of 1e-3 for 40 epochs may wash out the pretrained initialisation. A lower fine-tuning rate is a separate, later question, not a rescue of this test.
  3. Feature-level reconstruction on frozen features may learn mostly appearance. The `ratio` diagnostic shows whether it uses temporal context at all.

**6. Correction.** Entry 9's clock row was wrong. `cardiac_clock`'s ~5% (clip-level, `check_clock.py`: median 4.0–4.9%, 6–9% octave errors) is correct. The 0.7% / 4.7% of `hr_reference.py` is the agreement between two whole-video periods, a different quantity. The docstring now states both.

### A18 (2026-11-26 14:35, before any CV run exists): cross-validation under R20-last, started before the talk
User decisions of 2026-11-26. Submission is on 2026-11-29, so the CV is the one substantial post-talk analysis. It starts tonight so that results exist on the 28th. Where they differ, this supersedes A17 item 2 (the instrument, for this CV) and A17 items 4–5 (the status of MFM).

1. **Cost, from the queue-13 logs.**
   - R20-last runs took 15.5 min (sync), 15.0 (BiGRU) and 16.2 (Mamba) wall clock, including 14.3 / 14.4 / 16.1 min of training and a 0.8 min VAL pass.
   - A fold model trains on 80% of the videos and has no VAL pass, so the estimate is about 12.5 min for sync and BiGRU and 14 min for Mamba, held-out evaluation included.
   - 30 runs ≈ 6.5–7 h (the user's estimate was 10 h at 20 min per run).
2. **Folds.**
   - 5 folds over the 7465 TRAIN videos, split by video ID: `cardiac.dataset.cv_folds`, a seeded permutation of the sorted IDs, fold seed 0. Each fold holds 1493 videos, and each fold model trains on 5972.
   - VAL and TEST are untouched. `train.py --val-every -1` loads no VAL clip, computes no VAL number and writes no `best.pt`.
   - Checked on fold 0: no video is both in training and held out.
3. **Models.** sync 3 layers (2,287,090), tuned BiGRU 3 layers (1,742,593), tuned Mamba 2 layers (1,729,025), with the configurations of the R20-last runs.
4. **Recipe = R20-last.**
   - Multi-rate input, Huber δ 0.25, AdamW 1e-3, weight decay 1e-4, EMA 0.999, batch 16, 20-epoch cosine with 5% warm-up, T 32, stride 2, loop padding.
   - End-of-schedule EMA weights: no epoch is selected and there is no inner split.
   - Seeds 0 and 1 per fold, averaged within each fold before the out-of-fold vector is formed.
   - Held-out evaluation: 4 clips, T 32 (`evaluate.py --split CVHELD --ckpt last`).
   - A settings check confirms that each CV `args.json` equals the R20-last run of the same model and seed, apart from the fold settings and `--val-every`.
5. **Endpoints.**
   - Primary: paired ΔMAE sync − tuned BiGRU over all 7465 out-of-fold videos; bootstrap over videos (10,000, seed 0); 95% CI and p.
   - Secondary: sync − tuned Mamba, with its 90% CI and the TOST at ±0.10.
   - Descriptive: MAE, RMSE and bias per model, per fold, and for single seeds.
   - One analysis, after all runs: `scripts/cv_r20.py --final`, which refuses to run otherwise. No held-out number is read before it.
6. **Wording, fixed now** (the thresholds of the earlier branch rule, entry 3, applied to the CV gap):

| Label | Condition |
|---|---|
| R1 replicates | gap ≤ −0.05 and 95% CI below 0 |
| R2 inconclusive | gap ≤ −0.05 and the CI includes 0 |
| R3 collapses (headline) | gap above −0.05 |

   - R3 carries one of three sub-labels: "a smaller advantage remains" (CI below 0), "no detectable difference" (CI includes 0), or "reversed" (CI above 0).
   - Under R3 the headline is that the validation gap does not replicate out of fold, a split artefact in the user's words. The write-up then also says that the fold models train on 80% of the data, so this design cannot separate a training-size effect from a split effect.
7. **Write-up statement, reported whichever way the result falls:** "Fold models train on 5972 videos (80% of TRAIN), so CV MAE is not comparable with MAE on the official split; this measures the difference between architectures, not the leaderboard number."
8. **Failures.**
   - One retry from scratch per run: partial runs are moved aside and never resumed. A 12-minute stall counts as a failure.
   - A fold-model with one seed left uses that seed. A fold in which any model has no seed is dropped for all three models, and n is reported.
   - The queue stops before its next run if `claudescienceprompt.md` changes.
9. **MFM: second, exploratory, future work, not part of the results.**
   - It runs only if the CV analysis finishes before 2026-11-27 08:00.
   - Design: sync with its block pretrained by `pretrain_mfm.py` (A17 item 4 settings) on the same fold's 5972 training videos, per fold and seed, then the A18 recipe with `--init-block`. It is compared with the A18 sync runs (`scripts/mfm_cv20_explore.py --final`). One attempt each.
   - A17's swing prediction (P1) needs inner-split selection and 40 epochs, so this does not test it. A17 items 4–5 remain the design for future work.
10. **Projected precision, to be checked:** video SE of the paired gap about 0.016 (0.038 × √(1288 / 7465)). The per-video spread on TRAIN may differ.
11. **Queue and smoke test.** The queue is `E:\echo_project\logs\mm_queue14.sh`, outside the repo. The smoke test (48 training videos, 1 epoch, fold 0) left a run `_smoke_cv20_sync_f0_s0` in `runs/` and `results/`; no analysis reads it.
12. **Addendum 14:36, before any CV run started.** The first launch (14:35) was stopped while it waited at its memory gate; no run had started.
    - Reason: WSL holds 7.7 GB of commit memory (39.8 GB used of a ceiling of about 52 GB). That is the condition of the 00:45 crash in queue 12, and a run with 6 data workers needs about 16 GB.
    - Change: the CV runs use 3 data workers (2 for the held-out evaluation, 3 for MFM pretraining), with a 10 GB memory gate.
    - Every training clip is seeded per item and epoch, so this changes speed, not the data seen. The settings check allows `workers`.
    - The time estimate rises; it is measured after the first run.

### A19 (2026-11-26 20:25): A18 result, analysed once
- 30 of 30 runs completed on the first attempt; settings check: 0 differ, 0 missing. `cv_r20.py --final` ran once (20:09); n = 7465, all folds, both seeds everywhere.
- **Primary, sync − tuned BiGRU: −0.060 [−0.095, −0.026], p 0.0002, SE 0.018** (projected 0.016). **R1 replicates.** Sync is ahead in 5/5 folds.
- **Secondary, sync − tuned Mamba: +0.036 [+0.009, +0.063], p 0.009; 90% CI [+0.013, +0.059], TOST ±0.10 passes.** Tuned Mamba is ahead of sync out of fold, within the equivalence margin.
- Out-of-fold MAE: sync 3.970, BiGRU 4.030, Mamba 3.934. Not comparable with split MAE (A18 item 7).
- Single seeds (descriptive): sync − BiGRU −0.031 (seed 0, CI includes 0) and −0.055 (seed 1).

### A20 (2026-11-26 20:38, before any run below exists and before any MFM number has been read): overnight queue after the MFM arm
User instruction of 2026-11-26 evening. Queue `E:\echo_project\logs\mm_queue15.sh` (outside the repo) starts when queue 14 ends. Order fixed: item 1, then 2, then 3; if the night is cut short, item 1 is what exists. One retry per failed run, blocked steps skipped and logged, no waiting for a reply. A memory headroom below 10 GB after the 5-minute gate is flagged in `logs/q15_flags.txt`, and WSL is not touched. No run starts with less than 1 GB free on E:.

1. **Three-seed robustness extension of the A18 CV. Declared, not a re-test.**
   - Reason: the A18 primary cleared on the two-seed average (−0.060 [−0.095, −0.026]); seed 0 alone gave −0.031 with a CI including 0.
   - Runs: seed 2 for every fold and all three models (15 runs), identical to A18 in everything else; settings check against the R20-last seed-2 runs.
   - Analysis, once: `scripts/cv_r20_3seed.py --final` → `results/cv_r20_3seed.json`. It reuses cv_r20's assembly, bootstrap and wording thresholds unchanged, and prints the two-seed result beside the three-seed one plus seed 2 alone.
   - **The two-seed A18/A19 result stays the primary and is reported as such. The three-seed version is reported beside it whichever way it moves; its wording label is descriptive.** `results/cv_r20.json` is not rewritten.
2. **MFM follow-up: blocked, decided now, before any MFM number is read.**
   - The bar named for it is A17 P1: a smaller best-vs-last swing, S = end-of-schedule MAE minus inner-selected MAE, with MAE no worse than baseline.
   - S needs inner-split selection, so it can't be computed. The A18 MFM arm (item 9) trains with `--val-every -1`, no inner split and only end-of-schedule weights. A18 item 9 already says it does not test P1.
   - So the bar cannot be evaluated. The conditional matched comparison (pretrained vs baseline sync, 3 seeds, R20-last, official split) does not run; it would also be another look at VAL.
   - The skip is logged, and MFM stays future work. The A18 MFM arm's exploratory output (`mfm_cv20_explore.json`) is not read before the talk.
3. **Two architecture checks on sync. Expected gain near zero; run so that they are measured, not speculated about.**
   - **fin, final-state readout** (`FeatModel pool=final`): mean pool ⊕ block output at the last time step (forward scan's end, no backward term) ⊕ at the first (backward scan's end). Head input 3 × 256; 2,418,162 parameters (+131,072, head only).
   - **trap, Mamba-3 exponential-trapezoidal discretisation** (`SyncMixer disc=trap`): h_t = a_t h_{t−1} + (1−λ_t) Δ_t a_t B_{t−1} x_{t−1} + λ_t Δ_t B_t x_t, mirrored for the backward scan. λ_t = sigmoid(linear(x_t)) per head and direction, initialised at 0.5. λ = 1 is the current exponential-Euler model. Local conv, B/C and clock are unchanged. 2,336,338 parameters (+49,248).
     - The matrix form is tested against the explicit recurrence in both directions (`tests/test_arch_checks.py`, float64, 1e-10).
   - **Instrument: the A18 cross-validation, not the official split.** A17 made CV on TRAIN the default for new blocks because VAL is spent. "3 seeds each" is implemented as seeds 0–2 in every fold (2 arms × 5 folds × 3 seeds = 30 runs, about 5 h), paired with the sync CV runs of the same fold and seed.
     - Run order is seed-major, so a cut-short night still leaves whole folds.
   - Analysis, once: `scripts/arch_cv20.py --final` → `results/arch_cv20.json`. It reports the paired ΔMAE (arm − sync) with 95% CI and p, plus TOST ±0.10. Each arm is reported separately, without correction.
     - Wording fixed now: "arm ahead" / "arm behind" / "no detectable difference", plus "equivalent within 0.10" when the TOST passes.
   - Neither arm replaces the submitted model, whatever the result.
4. **Disk.** About 45 × 35 MB ≈ 1.6 GB on E: (4 GB free before the MFM arm). This is flagged to the user, not waited on.
5. **Smoke tests.** One epoch, 48 videos, CPU: runs `_smoke_a20_fin` and `_smoke_a20_trap` in `runs/` and `results/`. No analysis reads them.

### A21 (2026-11-27 05:52): A20 results, each analysed once
- **Item 1 (robustness extension; the A19 two-seed result stays primary).** 15/15 seed-2 runs on the first attempt; settings check 0 differ, 0 missing.
  - Three seeds: sync − tuned BiGRU −0.060 [−0.094, −0.026], p 0.0002, R1 wording unchanged; sync ahead in 5/5 folds.
  - sync − tuned Mamba +0.032 [+0.008, +0.056], p 0.007, TOST ±0.10 passes.
  - Seed 2 alone: sync − BiGRU −0.037 [−0.077, +0.005]. Single-seed gaps are −0.031, −0.055 and −0.037; only the seed-averaged gap has a CI below 0.
- **Item 2.** Skipped as declared; no MFM number read.
- **Item 3 (measurements of tried alternatives; the submitted model is unchanged).** 30/30 runs on the first attempt; settings check 0 differ, 0 missing; n = 7465, seeds 0–2 in every fold. Two arms, uncorrected as declared.
  - Final-state readout − sync: +0.027 [+0.001, +0.054], p 0.040 → "arm behind; equivalent within 0.10" (p 0.08 if Bonferroni over the two arms).
  - Mamba-3 trapezoid − sync: −0.011 [−0.030, +0.007], p 0.23 → "no detectable difference; equivalent within 0.10".

### A22 (2026-11-27 16:27, before any run below exists): P1 mechanism test, stacked MFM + trapezoid arm, MFM seed 2
User instructions of 2026-11-27. The user has read the exploratory A18 MFM result: MFM − scratch −0.026 [−0.067, +0.017], p 0.23, pretraining ratio about 0.66 in all ten runs.
- **Run order:** item 1, then item 3, then item 2, then the A17 identity diagnostic. If the night is cut short, item 1 and item 3 are what exist.
- **Queue and rules:** `E:\echo_project\logs\mm_queue16.sh` (outside the repo). One retry per failed run or pretraining; memory and disk are flagged in `logs/q16_flags.txt`, not fought.
- **MFM status:** it stays future work until something clears its declared bar. The submitted model changes only under item 3's rule.

1. **A17 P1: the mechanism test the exploratory arm could not run.** Design exactly as in A17 items 2, 4 and 5:
   - 5 folds × seeds 0 and 1. Each run carves a 10% inner set from its training folds (`--inner-frac 0.1`, selects `best_inner.pt`) and uses a 40-epoch cosine; the rest of the recipe is unchanged.
   - VAL is never loaded: `train.py --no-val`, new, default off, so earlier runs are unchanged.
   - Arms: scratch sync (`…_sync_fx_l3s32_cv40i`) and MFM sync (`…_mfm_cv40i`). The MFM block is pretrained on exactly that run's training set: the training folds minus the inner set, runs `mfmi_…`, A17 item 4 settings. `load_block` refuses a block from another split; this was tested.
   - Each run is read twice on its held-out fold: the inner-selected and the end-of-schedule weights.
   - **Prediction, as committed in A17 item 5 on 2026-11-26 and unchanged:** swing S = MAE(last) − MAE(inner-selected), seed-averaged per video.
     - **P1: S(MFM) < S(scratch); the paired ΔS has a 95% CI entirely below 0.**
     - Labels: closes / reduces the gap, no effect, worse. "Untestable" applies if S(scratch)'s own CI includes 0.
     - P2 (MAE at both readings) is reported whatever P1 shows.
     - Risk 1 (the head overfits too) is restated: if the identity diagnostic swings like sync, block-only pretraining cannot close the gap.
   - Analysis, once: `scripts/mfm_p1.py --final` → `results/mfm_p1.json`. It is reported whichever way it falls.
2. **MFM seed 2: a declared extension, not a replacement.**
   - 5 pretrainings and 5 R20-last fine-tunes against the existing scratch seed-2 runs.
   - `scripts/mfm_cv20_3seed.py --final` → `results/mfm_cv20_explore_3seed.json`. It prints the three-seed comparison beside the two-seed exploratory number, and stays exploratory.
3. **One improvement attempt: MFM stacked with the trapezoid, a single combined arm.**
   - `disc=trap` throughout. The block is pretrained with the trapezoid (A17 item 4 settings, the fold's 5972 training videos, runs `mfm_…_trap_cv20_…`), then the R20-last recipe with `--init-block`; seeds 0–2. It is compared with the existing scratch sync CV runs at the same folds and seeds.
   - **Prediction: about −0.037,** the sum of the two independent estimates (MFM −0.026 with 2 seeds; trapezoid −0.011 with 3). This is at the edge of what the design detects (SE about 0.010–0.014).
   - **Adoption rule:** the arm becomes the submitted model only if its 95% CI lies entirely below 0. Otherwise it is reported as a measured null beside the other two checks, and the submitted model is unchanged.
   - Analysis, once: `scripts/stack_cv20.py --final` → `results/stack_cv20.json`. Descriptively, it also gives the arm against tuned BiGRU and tuned Mamba on the same CV, which is needed only if the arm is adopted.
   - **Caveats, stated in advance:**
     - (a) Stacking two sub-threshold effects in the expectation that they add is optimistic.
     - (b) Both components were chosen after their point estimates were seen on these same 7465 videos, against the same scratch runs (seeds 0–1 for MFM, 0–2 for the trapezoid). A 95% CI below 0 here is therefore not a fresh test, and its nominal level overstates the evidence; some regression towards zero is expected.
     - (c) If the arm is adopted, the submitted model's official-split numbers do not exist (VAL is spent), and the 10-seed VAL comparisons describe plain sync. The write-up would then rest on the CV comparisons, and TEST stays the single final look (A17 item 2). Those are decisions for the user.
4. **A17 identity diagnostic (risk 1), last.** The identity block, seed 0 per fold, with item 1's design. `mfm_p1.py --final --part identity` reports S(identity) beside S(scratch, seed 0). Descriptive.
5. **Cost and disk.**
   - Expected per run, from queue 14/15 logs (18 s per training epoch, about 3 min startup, 1.2 min per held-out reading): about 20 min for a 40-epoch inner run, 10.5 min for an R20-last run, 9–10 min for a pretraining.
   - Totals: item 1 about 8 h, item 3 about 5 h, item 2 about 1.7 h, identity about 1.5 h; about 16 h in all.
   - Disk: about 2.0 GB of 3.9 GB free on E:. No run starts below 1 GB.
6. **Smoke tests (2026-11-27, GPU, ≤ 300 videos, 1–3 epochs):**
   - trapezoid pretraining → `--init-block`; inner-split pretraining → `--inner-frac 0.1 --no-val` fine-tune → both held-out readings;
   - refusal of an inner-split block by a run without an inner split.
   - Runs `_smoke_a22_*` are in `runs/` and `results/`; no analysis reads them.

### A23 (2026-11-27 19:55, before any TEST reading of a multi-rate model): the reserved TEST look, and the course brief's evaluation
User instruction of 2026-11-27 about 19:45 ("do all things which are not done"), given after a check of the course brief against the paper. The brief requires every main metric for both models on the official TEST split, plus ED/ES detection, periodicity, smoothness, prediction stability, clip lengths 8–128, Spearman, Bland–Altman, a frame-order test and efficiency against clip length. The user's instruction is taken as the authorisation of the single reserved TEST look (A17 item 2). Nothing below runs before queue 16 has finished.

1. **What is looked at.** The final configuration as it stands: multi-rate sync, 3 layers (2,287,090), tuned BiGRU (1,742,593) and tuned Mamba (1,729,025), R20-last, the existing models trained on TRAIN with seeds 0–9 (A14). No training. `evaluate.py --split TEST --ckpt last --tag last`: seeds 0–2 with the full brief evaluation (T 8–128, shuffle, smoothness, stability, periodicity, Bland–Altman, ED/ES probe at T 32), seeds 3–9 `--fast` (T 32).
2. **Condition.** It runs only if A22 item 3 does not adopt the stacked arm (`results/stack_cv20.json` decision "not adopted"). If the stacked arm is adopted, the final model has no TRAIN-trained models; the look is then not spent on a superseded model, it is skipped, logged and left to the user.
3. **Analysis, once:** `scripts/test_final.py --final` → `results/test_final.json` (design in its docstring, written now and dry-run on VAL predictions, where it reproduces A16: 3.938 / 4.013 / 3.898, −0.075). Wording vs BiGRU with the A18 thresholds (R1/R2/R3); vs Mamba the 90% CI and TOST ±0.10. Reported beside the 2026-10-31 single-rate first look, whichever way it falls. No model, setting or checkpoint changes after it.
4. **Efficiency against clip length** for the multi-rate models: `bench_feat.py --d-in 3072 --kinds mr_sync_l3s32 mr_bigru_drop1 mr_mamba_ind2` → `results/bench_feat_mr.json`, on the idle GPU after the TEST readings.
5. **Known departures from the brief, stated in the write-up:** the encoder is frozen (not end to end) and its frame stacks see neighbouring frames; the Sync block's matrix form is O(T²), not linear in T.
6. Queue `E:\echo_project\logs\mm_queue17.sh` (outside the repo) waits for queue 16, then runs items 1–4 with the usual rules (one retry, stall stop, memory flagged, prompt-change stop).

### A24 (2026-11-27 20:00, before any TEST reading): the TEST look runs now
User instruction of 2026-11-27 about 19:58: "run test first and give result and make the report first". This replaces A23 items 2 and 6: the TEST look is run now, in parallel with queue 16, and does **not** wait for the A22 item 3 decision. It covers the configuration submitted as of now (A23 item 1 lineup, unchanged design and analysis). Consequence, stated in advance: if the stacked arm is adopted later under A22 item 3, the adopted model has no TEST numbers (the single look has been spent on the current model); the write-up would then say so. Queue 17 (waiting) was stopped; the readings run from `E:\echo_project\logs\mm_test_now.sh`. Running beside queue 16 slows both and changes no setting.

### A25 (2026-11-27 19:58, before any full TEST reading exists): faster TEST schedule
User instruction "do even quicker". The full brief evaluation (clip lengths, shuffle, smoothness, stability, periodicity, ED/ES probe) is run for the two models the course brief requires (sync and BiGRU), seeds 0–2, two readings at a time; tuned Mamba gets the T 32 reading for seeds 0–9 only (accuracy rows and paired test unchanged; its temporal rows are left blank). Analysis (`test_final.py`) unchanged. Script `E:\echo_project\logs\mm_test_fast.sh`.

### A26 (2026-11-27 20:30, before any probe result of a multi-rate model exists): ED/ES probe on Z_t only
The reference probe on the 3072-d encoder features (F) ran out of memory twice (1.6 GiB float64 arrays, RAM shared with queue 16). The brief requires the probe on Z_t; the F probe is an extra reference. For the final-configuration TEST readings the probe is run on Z_t only (`evaluate.py --probe-feats Z`, new option, default unchanged); readings run one at a time; a reading whose clip-length sweep is complete gets `--probe-only`. The single-rate F reference (2.16 / 2.35 frames) stays reported. `test_final.py` tolerates a missing F probe. Script `E:\echo_project\logs\mm_test_final.sh`.

### A27 (2026-11-27 21:35): real EchoNet-Dynamic frames in the report and slides (user decision)
The user viewed a local preview and explicitly approved adding two real VAL frames (ED and ES of two videos) with the pixel attribution of the final sync model and each video's predicted and labelled EF to the report and slides. This is a deliberate, user-made exception to the standing rule against publishing patient data or per-video predictions, limited to these two example figures (`scripts/pixel_saliency_preview.py --paper`). The user is responsible for its compatibility with the EchoNet-Dynamic research use agreement. No other per-video data is published.
- A28 (2026-11-27 ~21:50, user instruction "use real frame in the report and ppt"): the input/output figure also uses real frames of the same approved VAL video (saliency example 1) and its predicted and labelled EF (`scripts/io_real_fig.py`); same exception as A27, no further videos.

### A29 (2026-11-28, after queue 16 finished at 07:18): A22 results, each analysed once
All runs completed; settings checks: items 1, 2, 3 and identity 0 differ, 0 missing; no flags.
1. **A17 P1 (mechanism test), n 7465, 5 folds x 2 seeds, 40 epochs, inner-split selection.** Swing S = MAE(last) - MAE(inner-selected): scratch +0.099 [+0.058, +0.139], MFM +0.195 [+0.153, +0.238]; dS = +0.096 [+0.054, +0.140], p < 0.0001 -> **"worse"**: the committed prediction P1 is refuted; pretraining makes late-training decay larger, not smaller. P2: at the inner-selected epoch MFM - scratch -0.073 [-0.102, -0.044] (MAE 3.898 vs 3.970); at end of schedule +0.024 [-0.020, +0.068]. Pretraining ratio 0.666-0.679 (all 10 runs used temporal context).
2. **Stacked MFM + trapezoid (A22 item 3).** Arm - sync -0.013 [-0.053, +0.027], p 0.53 (prediction -0.037) -> no detectable difference; equivalent within 0.10. **Not adopted; submitted model unchanged** (so the A24 TEST look stands for the final model). Descriptive: arm - BiGRU -0.074 [-0.121, -0.025]; arm - Mamba +0.019 [-0.020, +0.059].
3. **MFM seed 2 (declared extension).** Three seeds: MFM - scratch -0.031 [-0.070, +0.010], p 0.13, beside the two-seed -0.026 [-0.068, +0.017]. Exploratory; MFM stays future work.
4. **Identity diagnostic (A17 risk 1).** S(identity) +0.058 [+0.021, +0.094] against S(scratch, seed 0) +0.133 [+0.090, +0.177]: the head alone decays too, about 44% of sync's swing, so block-only pretraining could never have closed the whole gap.
