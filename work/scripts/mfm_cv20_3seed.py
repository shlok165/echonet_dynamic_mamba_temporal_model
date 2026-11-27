"""A22 item 2: MFM seed 2, a declared extension of the exploratory A18 MFM comparison (scripts/mfm_cv20_explore.py),
reported beside the two-seed exploratory number, never replacing it. Written before any seed-2 MFM run exists.

Adds pe3xd24x1_sync_fx_l3s32_mfm_cv20_f<fold>_s2 (block pretrained on the fold's training videos, run
mfm_pe3xd24x1_sync_fx_l3s32_cv20_f<fold>_s2) against the existing scratch seed-2 runs. Same pairing, bootstrap and
diagnostic as mfm_cv20_explore.py, with seeds 0-2. EXPLORATORY: MFM stays future work until it clears a declared bar.
Run once with --final. Writes aggregates only -> results/mfm_cv20_explore_3seed.json.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402
from scripts.arch_cv20 import get  # noqa: E402
from scripts.stack_cv20 import paired  # noqa: E402

MFM, SCRATCH = "pe3xd24x1_sync_fx_l3s32_mfm_cv20", "pe3xd24x1_sync_fx_l3s32_cv20"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args(argv)
    if not args.final:
        sys.exit("refusing: run once, after the MFM seed-2 runs (analysis_plan A22 item 2). Pass --final then.")
    results = Path(args.results_dir or config.RESULTS)
    x = paired(get(results, MFM), get(results, SCRATCH))
    two = json.loads((results / "mfm_cv20_explore.json").read_text())
    diag = {}
    for f in range(5):
        lg = Path(config.RUNS) / f"mfm_pe3xd24x1_sync_fx_l3s32_cv20_f{f}_s2" / "log.jsonl"
        if lg.exists():
            L = [json.loads(v) for v in lg.read_text().splitlines() if v.strip()]
            diag[f"f{f}_s2"] = L[-1]["ratio"] if L else None
    out = {"note": __doc__, "label": "EXPLORATORY - declared 3-seed extension; future work, not a result",
           "generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "three_seed": x,
           "two_seed_exploratory": {"MAE": two["MAE"], "mfm_minus_scratch": two["mfm_minus_scratch"]},
           "pretraining_ratio_seed2": diag}
    path = results / "mfm_cv20_explore_3seed.json"
    path.write_text(json.dumps(out, indent=1))
    t = two["mfm_minus_scratch"]
    if x:
        d = x["arm_minus_ref"]
        print(f"EXPLORATORY MFM - scratch, 3 seeds: n {x['n']}, {d['dMAE']:+.4f} 95% [{d['ci95'][0]:+.4f}, "
              f"{d['ci95'][1]:+.4f}] p {d['p']:.4f} | 2 seeds (exploratory) {t['dMAE']:+.4f} "
              f"[{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}]")
    print("seed-2 pretraining ratio:", diag)
    print("wrote", path)


if __name__ == "__main__":
    main()
