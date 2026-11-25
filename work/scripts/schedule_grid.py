"""Schedule grid of analysis_plan A7, on VAL (4 clips, T=32), MSE loss, seeds 0-2, per model.

Cells (weights = the schedule's own end product):
  C40  40-epoch cosine, end-of-schedule EMA weights (existing "ema" runs)
  C20  20-epoch cosine, end-of-schedule EMA weights
  S21  21 epochs = 3 cosine cycles of 7, mean prediction of the 3 cycle-end EMA snapshots
  S42  42 epochs = 3 cosine cycles of 14, same snapshot mean
Selection rule (A7): per model the cell with the lowest mean over seeds of VAL MAE. Nothing else is decided here.
Writes aggregates only: results/schedule_grid_val.json (the chosen cell per model is read by the CV queue).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402
from scripts.task3_schedule import MR, paired, preds  # noqa: E402

SEEDS = (0, 1, 2)
CFG = {"sync": "sync_novol_fixed", "bigru": "bigru_drop1", "mamba": "mamba_ind2"}
SNAPS = ["snap0_c4", "snap1_c4", "snap2_c4"]
CELLS = {"C40": ("ema", ["last_c4"], 40, 1), "C20": ("ema20", ["last_c4"], 20, 1),
         "S21": ("cyc3", SNAPS, 21, 3), "S42": ("cyc3l", SNAPS, 42, 3)}


def main():
    out = {"note": __doc__, "cells": {k: dict(tag=v[0], epochs=v[2], cycles=v[3]) for k, v in CELLS.items()},
           "MAE_per_seed": {}, "MAE_mean": {}, "chosen": {}, "missing": []}
    err = {}
    for m, c in CFG.items():
        for cell, (tag, pt, _, _) in CELLS.items():
            try:
                for s in SEEDS:
                    p, y = preds(f"{MR}_{c}_{tag}_s{s}", pt)
                    err[m, cell, s] = np.abs(p - y)
            except FileNotFoundError as e:
                out["missing"].append(f"{m}|{cell}: {Path(e.filename).parent.name}")
                continue
            out["MAE_per_seed"][f"{m}|{cell}"] = [float(err[m, cell, s].mean()) for s in SEEDS]
            out["MAE_mean"][f"{m}|{cell}"] = float(np.mean(out["MAE_per_seed"][f"{m}|{cell}"]))
    print("missing:", out["missing"])
    print(f"{'':8s}" + "".join(f"{k:>10s}" for k in CELLS))
    for m in CFG:
        row = {c: out["MAE_mean"].get(f"{m}|{c}") for c in CELLS}
        print(f"{m:8s}" + "".join(f"{v:10.4f}" if v is not None else f"{'-':>10s}" for v in row.values()))
        done = {c: v for c, v in row.items() if v is not None}
        if len(done) == len(CELLS):
            best = min(done, key=done.get)
            out["chosen"][m] = dict(cell=best, epochs=CELLS[best][2], cycles=CELLS[best][3],
                                    MAE=done[best], all=done)
            print(f"         chosen: {best} ({done[best]:.4f}); per seed " +
                  ", ".join(f"{c} {'/'.join(f'{x:.3f}' for x in out['MAE_per_seed'][f'{m}|{c}'])}" for c in CELLS))
    if len(out["chosen"]) == len(CFG):
        # shared-40 and per-model-schedule comparisons, seed-averaged per-video errors, paired bootstrap
        out["gaps"] = {}
        for name, pick in (("shared C40", {m: "C40" for m in CFG}), ("chosen cells", {m: out["chosen"][m]["cell"] for m in CFG})):
            for b in ("bigru", "mamba"):
                d = np.mean([err["sync", pick["sync"], s] - err[b, pick[b], s] for s in SEEDS], 0)
                r = paired(d)
                out["gaps"][f"{name}|sync-{b}"] = r
                print(f"{name:14s} sync-{b:5s} {r['dMAE']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] p {r['p']:.3f}")
        Path(config.RESULTS / "schedule_grid_val.json").write_text(json.dumps(out, indent=1))
        print("wrote", config.RESULTS / "schedule_grid_val.json")
    else:
        print("grid incomplete: nothing written")


if __name__ == "__main__":
    main()
