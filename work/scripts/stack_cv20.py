"""A22 item 3: one improvement attempt - masked feature pretraining stacked with the Mamba-3 trapezoidal
discretisation. Single combined arm, declared with its prediction and adoption rule before any run.

Arm: pe3xd24x1_sync_fx_l3s32_trap_mfm_cv20_f<fold>_s<seed> = sync_fx_l3s32 with disc=trap, block pretrained by
scripts/pretrain_mfm.py (A17 item 4 settings, disc=trap, on exactly the fold's 5972 training videos; run
mfm_pe3xd24x1_sync_fx_l3s32_trap_cv20_f<fold>_s<seed>), then the R20-last recipe with --init-block. Seeds 0-2.
Reference: the existing scratch sync CV runs pe3xd24x1_sync_fx_l3s32_cv20_f<fold>_s<seed>, seeds 0-2.
Pairing as in scripts/arch_cv20.py (per fold the seeds present in both, seed-averaged predictions; folds without a
pair dropped). Endpoint: paired dMAE (arm - sync), bootstrap over videos (10,000, seed 0), 95% CI and p, TOST 0.10.
Prediction (user, A22 item 3): about -0.037, the sum of the MFM (-0.026, 2 seeds, exploratory) and trapezoid
(-0.011) estimates; at the edge of what this design detects (SE about 0.010-0.014).
Adoption rule (fixed now): the arm becomes the submitted model only if its 95% CI lies entirely below 0. Otherwise it
is reported as a measured null (or "arm behind") beside the other two checks and the submitted model is unchanged.
Descriptive (needed only if it is adopted): arm - tuned BiGRU and arm - tuned Mamba on the same CV, seeds 0-2.
Run once with --final. Writes aggregates only -> results/stack_cv20.json.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402
from scripts.arch_cv20 import get, word  # noqa: E402
from scripts.cv_r20 import FOLDS, MR, boot  # noqa: E402

ARM = f"{MR}_sync_fx_l3s32_trap_mfm_cv20"
REFS = {"sync": f"{MR}_sync_fx_l3s32_cv20", "bigru": f"{MR}_bigru_drop1_cv20", "mamba": f"{MR}_mamba_ind2_cv20"}
PREDICTION = -0.037


def paired(arm, ref):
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
        return None
    y, pa, pr = np.concatenate(Y), np.concatenate(PA), np.concatenate(PR)
    ea, er = np.abs(pa - y), np.abs(pr - y)
    return {"seeds_used": used, "n": int(len(y)), "MAE_arm": float(ea.mean()), "MAE_ref": float(er.mean()),
            "arm_minus_ref": boot(ea - er)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args(argv)
    if not args.final:
        sys.exit("refusing: run once, after the stacked-arm runs (analysis_plan A22 item 3). Pass --final then.")
    results = Path(args.results_dir or config.RESULTS)
    arm = get(results, ARM)
    out = {"note": __doc__, "generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "prediction": PREDICTION}
    for k, stem in REFS.items():
        out[f"vs_{k}"] = paired(arm, get(results, stem))
    p = out["vs_sync"]
    if p is None:
        out["decision"] = "no completed run: nothing adopted, submitted model unchanged"
    else:
        d = p["arm_minus_ref"]
        out["wording"] = word(d)
        out["decision"] = ("ADOPT: 95% CI below 0 - becomes the submitted model (A22 item 3 rule)" if d["ci95"][1] < 0
                           else "not adopted: 95% CI does not lie below 0 - measured result reported beside the other "
                                "checks; submitted model unchanged")
    path = results / "stack_cv20.json"
    path.write_text(json.dumps(out, indent=1))
    for k in REFS:
        x = out[f"vs_{k}"]
        if x:
            d = x["arm_minus_ref"]
            print(f"stacked - {k:5s}: n {x['n']}, MAE {x['MAE_arm']:.4f} vs {x['MAE_ref']:.4f}, {d['dMAE']:+.4f} "
                  f"95% [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] p {d['p']:.4f}")
    print(f"prediction {PREDICTION:+.3f}; wording vs sync: {out.get('wording')}")
    print("decision:", out["decision"])
    print("wrote", path)


if __name__ == "__main__":
    main()
