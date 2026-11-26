"""A20 item 3: two cheap architecture checks on sync, measured by the A18 cross-validation. Declared before any run.

Arms (each = sync_fx_l3s32 with one change, R20-last recipe, folds and held-out evaluation of A18):
  fin  : final-state readout (FeatModel pool=final): the mean pool concatenated with the block output at the last and
         first time steps, where the forward and backward scans finish. 2,418,162 parameters (+131,072, head only).
  trap : Mamba-3 exponential-trapezoidal discretisation (SyncMixer disc=trap, data-dependent l_t initialised at 0.5).
         2,336,338 parameters (+49,248).
Reference: the A18/A20 sync runs pe3xd24x1_sync_fx_l3s32_cv20_f<fold>_s<seed>, seeds 0-2.
Pairing: per fold, the seeds present in BOTH the arm and sync; predictions averaged over those seeds; folds where
the arm has no seed are dropped (n reported). Endpoint per arm: paired dMAE (arm - sync) over the out-of-fold
videos, bootstrap over videos (10,000, seed 0), 95% CI and p, 90% CI and TOST at +-0.10. Two arms, reported
separately, no correction. Wording fixed now: "arm ahead" (95% CI below 0), "arm behind" (CI above 0), "no
detectable difference" (CI includes 0), plus "equivalent within 0.10" when the TOST passes. Neither arm replaces the
submitted model whatever the result: these are measurements of tried alternatives.
Run once with --final. Writes aggregates only -> results/arch_cv20.json.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402
from scripts.cv_r20 import FOLDS, MR, boot, load  # noqa: E402

REF = f"{MR}_sync_fx_l3s32_cv20"
ARMS = {"fin": f"{MR}_sync_fx_l3s32_fin_cv20", "trap": f"{MR}_sync_fx_l3s32_trap_cv20"}
SEEDS = (0, 1, 2)


def word(x):
    lo, hi = x["ci95"]
    w = "arm ahead (95% CI below 0)" if hi < 0 else "arm behind (95% CI above 0)" if lo > 0 else \
        "no detectable difference (95% CI includes 0)"
    return w + ("; equivalent within 0.10 (TOST)" if x["tost_0_10"] else "")


def get(results, stem):
    g = {f: {} for f in FOLDS}
    for f in FOLDS:
        for s in SEEDS:
            try:
                g[f][s] = load(results, f"{stem}_f{f}_s{s}")
            except FileNotFoundError:
                pass
    return g


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args(argv)
    if not args.final:
        sys.exit("refusing: run once, after the architecture-check runs (analysis_plan A20 item 3). Pass --final then.")
    results = Path(args.results_dir or config.RESULTS)
    ref = get(results, REF)
    out = {"note": __doc__, "generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "arms": {}}
    for a, stem in ARMS.items():
        arm = get(results, stem)
        N, PA, PR, Y, used = [], [], [], [], {}
        for f in FOLDS:
            ss = sorted(set(arm[f]) & set(ref[f]))
            if not ss:
                continue
            used[f] = ss
            names, _, y = ref[f][ss[0]]
            for s in ss:
                assert (arm[f][s][0] == names).all() and (ref[f][s][0] == names).all()
            N.append(names)
            Y.append(y)
            PA.append(np.mean([arm[f][s][1] for s in ss], 0))
            PR.append(np.mean([ref[f][s][1] for s in ss], 0))
        if not N:
            out["arms"][a] = {"status": "no completed run"}
            print(f"{a}: no completed run")
            continue
        y, pa, pr = np.concatenate(Y), np.concatenate(PA), np.concatenate(PR)
        ea, er = np.abs(pa - y), np.abs(pr - y)
        d = boot(ea - er)
        out["arms"][a] = {"seeds_used": used, "n": int(len(y)), "MAE_arm": float(ea.mean()), "MAE_sync": float(er.mean()),
                          "arm_minus_sync": d, "wording": word(d)}
        print(f"{a}: n {len(y)}, folds {sorted(used)}, MAE arm {ea.mean():.4f} sync {er.mean():.4f}, arm - sync "
              f"{d['dMAE']:+.4f} 95% [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] p {d['p']:.4f} -> {word(d)}")
    path = results / "arch_cv20.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
