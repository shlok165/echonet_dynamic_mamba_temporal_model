# Evaluate the final trained models

PowerShell, from the `work` folder. Needs the trained runs in `<ECHO_DATA>\runs\` (see README, Step 6).
`_s0` = seed 0 (`_s1` … `_s9` for the other seeds). `--ckpt last` = end-of-training EMA weights (the reported model).

**Validation set** (EF metrics and predictions, T = 32, 4 clips):

| Model | Command |
|---|---|
| Sync (proposed) | `.\py.cmd scripts\evaluate.py --run pe3xd24x1_sync_fx_l3s32_ema20_hub_s0 --split VAL --ckpt last --tag last_c4 --Ts 32 --fast` |
| BiGRU (baseline) | `.\py.cmd scripts\evaluate.py --run pe3xd24x1_bigru_drop1_ema20_hub_s0 --split VAL --ckpt last --tag last_c4 --Ts 32 --fast` |
| BiMamba | `.\py.cmd scripts\evaluate.py --run pe3xd24x1_mamba_ind2_ema20_hub_s0 --split VAL --ckpt last --tag last_c4 --Ts 32 --fast` |

**Test set** (full protocol: clip lengths 8–128, frame shuffle, smoothness, periodicity, ED/ES probe):

| Model | Command |
|---|---|
| Sync (proposed) | `.\py.cmd scripts\evaluate.py --run pe3xd24x1_sync_fx_l3s32_ema20_hub_s0 --split TEST --ckpt last --tag last` |
| BiGRU (baseline) | `.\py.cmd scripts\evaluate.py --run pe3xd24x1_bigru_drop1_ema20_hub_s0 --split TEST --ckpt last --tag last` |
| BiMamba | `.\py.cmd scripts\evaluate.py --run pe3xd24x1_mamba_ind2_ema20_hub_s0 --split TEST --ckpt last --tag last` |

Aggregate over seeds afterwards: `.\py.cmd scripts\r20_seeds10.py --final` (VAL) and `.\py.cmd scripts\test_final.py --final` (TEST).
Results are written to `<ECHO_DATA>\results\<run>\` and `<ECHO_DATA>\results\*.json`.
