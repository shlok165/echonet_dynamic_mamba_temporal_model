"""EXPLORATORY (analysis_plan.md A18 item 9; future work, not a result): sync with masked-feature pretraining under the
A18 cross-validation, against the A18 sync runs from scratch. Written before any MFM run exists.

Arms: pe3xd24x1_sync_fx_l3s32_mfm_cv20_f<fold>_s<seed> (block pretrained by scripts/pretrain_mfm.py on the same fold's
5972 training videos, then the R20-last recipe with --init-block) and pe3xd24x1_sync_fx_l3s32_cv20_f<fold>_s<seed>
(the A18 sync runs). Same folds, seeds, recipe and held-out evaluation. Folds in which either arm lacks every seed are
dropped. Reported: out-of-fold MAE of both arms and the paired dMAE (MFM - scratch), bootstrap over videos (10,000,
seed 0), and the pretraining diagnostic (final loss / clip-mean reference; below 1 = the block used temporal context).
A17's swing prediction (P1) needs inner-split selection and 40 epochs and is NOT tested here. Run once with --final.
Writes aggregates only -> results/mfm_cv20_explore.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402
from scripts.cv_r20 import FOLDS, SEEDS, boot, load  # noqa: E402

ARMS = {"mfm": "pe3xd24x1_sync_fx_l3s32_mfm_cv20", "scratch": "pe3xd24x1_sync_fx_l3s32_cv20"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args(argv)
    if not args.final:
        sys.exit("refusing: run once, after the MFM runs (analysis_plan A18 item 9). Pass --final then.")
    results = Path(args.results_dir or config.RESULTS)
    got = {a: {f: {} for f in FOLDS} for a in ARMS}
    for a, stem in ARMS.items():
        for f in FOLDS:
            for s in SEEDS:
                try:
                    got[a][f][s] = load(results, f"{stem}_f{f}_s{s}")
                except FileNotFoundError:
                    pass
    folds = [f for f in FOLDS if all(got[a][f] for a in ARMS)]
    oo = {}
    for a in ARMS:
        N, P, Y = [], [], []
        for f in folds:
            ss = sorted(got[a][f])
            N.append(got[a][f][ss[0]][0])
            P.append(np.mean([got[a][f][s][1] for s in ss], 0))
            Y.append(got[a][f][ss[0]][2])
        n, p, y = np.concatenate(N), np.concatenate(P), np.concatenate(Y)
        o = np.argsort(n)
        oo[a] = (n[o], p[o], y[o])
    assert (oo["mfm"][0] == oo["scratch"][0]).all()
    err = {a: np.abs(oo[a][1] - oo[a][2]) for a in ARMS}
    diag = {}
    for f in FOLDS:
        for s in SEEDS:
            lg = Path(config.RUNS) / f"mfm_pe3xd24x1_sync_fx_l3s32_cv20_f{f}_s{s}" / "log.jsonl"
            if lg.exists():
                L = [json.loads(x) for x in lg.read_text().splitlines() if x.strip()]
                diag[f"f{f}_s{s}"] = {"epochs": len(L), "final_ratio": L[-1]["ratio"] if L else None}
    out = {"note": __doc__, "label": "EXPLORATORY - future work, not a result", "folds_used": folds,
           "seeds_used": {a: {f: sorted(got[a][f]) for f in folds} for a in ARMS}, "n": int(len(err["mfm"])),
           "MAE": {a: float(e.mean()) for a, e in err.items()}, "mfm_minus_scratch": boot(err["mfm"] - err["scratch"]),
           "pretraining_diagnostic": diag}
    path = results / "mfm_cv20_explore.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"EXPLORATORY: n = {out['n']}, folds {folds}; wrote {path}")


if __name__ == "__main__":
    main()
