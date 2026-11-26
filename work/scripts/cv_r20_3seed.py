"""A20 item 1: three-seed robustness extension of the A18 cross-validation. Declared before any seed-2 run exists.

NOT a re-test. The pre-registered A18 result is the two-seed one (results/cv_r20.json, analysed once on 2026-11-26
20:09: sync - tuned BiGRU -0.060 [-0.095, -0.026], R1 replicates) and stays the primary; this file never changes it.
This script adds seed 2 (runs <MR>_<cfg>_cv20_f<fold>_s2, same folds, recipe and held-out evaluation) and reports the
three-seed version beside the two-seed one, whichever way it moves. It reuses cv_r20's loading, out-of-fold assembly,
bootstrap (10,000, seed 0) and wording thresholds unchanged; the wording is applied descriptively, labelled
"three-seed extension". Missing seed-2 runs: the fold-model uses the seeds it has (as in A18 item 8).
Run once with --final, after the seed-2 runs. Writes aggregates only -> results/cv_r20_3seed.json.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402
import scripts.cv_r20 as cv  # noqa: E402

SEEDS3 = (0, 1, 2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args(argv)
    if not args.final:
        sys.exit("refusing: run once, after the seed-2 CV runs (analysis_plan A20 item 1). Pass --final then.")
    results = Path(args.results_dir or config.RESULTS)
    cv.SEEDS = SEEDS3                                   # collect / oof read the module constant at call time
    got, missing = cv.collect(results)
    folds = [f for f in cv.FOLDS if all(got[m][f] for m in cv.CFG)]
    oo = cv.oof(got, folds)
    y = oo["sync"][2]
    err = {m: np.abs(oo[m][1] - y) for m in cv.CFG}
    two = json.loads((results / "cv_r20.json").read_text())
    out = {"note": __doc__, "generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "n": int(len(y)),
           "folds_used": folds, "missing_runs": missing,
           "seeds_used": {m: {f: sorted(got[m][f]) for f in folds} for m in cv.CFG},
           "MAE": {m: float(e.mean()) for m, e in err.items()},
           "RMSE": {m: float(np.sqrt(((oo[m][1] - y) ** 2).mean())) for m in cv.CFG},
           "bias": {m: float((oo[m][1] - y).mean()) for m in cv.CFG},
           "sync_minus_bigru": cv.boot(err["sync"] - err["bigru"]),
           "sync_minus_mamba": cv.boot(err["sync"] - err["mamba"])}
    out["wording_three_seed_extension"] = cv.wording(out["sync_minus_bigru"])
    out["primary_two_seed_A18"] = {k: two[k] for k in ("MAE", "sync_minus_bigru", "sync_minus_mamba", "wording_primary")}
    per_fold = {}
    for f in folds:
        o1 = cv.oof(got, [f])
        e1 = {m: np.abs(o1[m][1] - o1[m][2]) for m in cv.CFG}
        per_fold[f] = {"sync_minus_bigru": float((e1["sync"] - e1["bigru"]).mean()),
                       "sync_minus_mamba": float((e1["sync"] - e1["mamba"]).mean())}
    out["per_fold"] = per_fold
    fs = [f for f in folds if all(2 in got[m][f] for m in cv.CFG)]
    if fs:
        o1 = cv.oof(got, fs, seeds=(2,))
        e1 = {m: np.abs(o1[m][1] - o1[m][2]) for m in cv.CFG}
        out["single_seed_2"] = {"folds": fs, "n": int(len(o1["sync"][0])),
                                **{f"MAE_{m}": float(e1[m].mean()) for m in cv.CFG},
                                "sync_minus_bigru": cv.boot(e1["sync"] - e1["bigru"]),
                                "sync_minus_mamba": cv.boot(e1["sync"] - e1["mamba"])}
    path = results / "cv_r20_3seed.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"THREE-SEED EXTENSION (A20 item 1; the two-seed A18 result stays primary): n = {out['n']}, folds {folds}, "
          f"missing: {missing or 'none'}")
    print("MAE " + "  ".join(f"{m} {v:.4f}" for m, v in out["MAE"].items()))
    for b in ("bigru", "mamba"):
        x, p = out[f"sync_minus_{b}"], two[f"sync_minus_{b}"]
        print(f"sync - {b:5s} 3 seeds {x['dMAE']:+.4f} 95% [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] p {x['p']:.4f} "
              f"TOST(0.10) {x['tost_0_10']} | 2 seeds (primary) {p['dMAE']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]")
    print("wording (three-seed extension, descriptive):", out["wording_three_seed_extension"])
    if "single_seed_2" in out:
        s2 = out["single_seed_2"]["sync_minus_bigru"]
        print(f"seed 2 alone sync - bigru {s2['dMAE']:+.4f} [{s2['ci95'][0]:+.4f}, {s2['ci95'][1]:+.4f}]")
    print("wrote", path)


if __name__ == "__main__":
    main()
