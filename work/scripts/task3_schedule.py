"""Task 3: schedule and checkpoint-rule comparison on VAL (4 clips, T=32), identical for sync, tuned BiGRU, tuned Mamba.

Arms (run name = <prefix>_<cfg>_<tag>_s<seed>; prediction files val_preds_T32[_<ptag>].npz):
  R40-best  40-epoch cosine, best.pt (epoch picked on VAL: selection-biased; the old headline rule)
  R40-last  40-epoch cosine, EMA weights at the end of the schedule (unbiased)
  R20-last  20-epoch cosine, EMA weights at the end (unbiased)
  CYC-snap  21 epochs = 3 cosine cycles of 7; mean prediction of the 3 cycle-end EMA snapshots (unbiased)
  CYC-last  the same runs, last snapshot only
Per arm: seed-averaged MAE per model (mean of seeds' MAE) and paired sync - baseline (seed-averaged per-video
errors, bootstrap). Writes aggregates only: results/task3_val.json. Usage: task3_schedule.py [--loss mse|huber]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402

MR = "pe3xd24x1"
B = 10000


def preds(run, ptags):
    """Per-video prediction averaged over the given prediction files (several = snapshot ensemble), and truth."""
    ps = []
    for t in ptags:
        z = np.load(config.RESULTS / run / f"val_preds_T32{('_' + t) if t else ''}.npz", allow_pickle=True)
        V = len(z["names"])
        s, c, y = np.zeros(V), np.zeros(V), np.zeros(V)
        np.add.at(s, z["vid"], z["pred"])
        np.add.at(c, z["vid"], 1)
        y[z["vid"]] = z["ef"]
        ps.append(s / c)
    return np.mean(ps, 0), y


def paired(d):
    idx = np.random.default_rng(0).integers(0, len(d), size=(B, len(d)))
    b = d[idx].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(dMAE=float(d.mean()), se=float(b.std(ddof=1)), ci95=[float(lo), float(hi)],
                p=float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", default="mse", choices=["mse", "huber"])
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    h = "_hub" if args.loss == "huber" else ""
    cfg = {"sync": "sync_fx_l3s32" if args.loss == "huber" else "sync_novol_fixed",
           "bigru": "bigru_drop1", "mamba": "mamba_ind2"}
    arms = {"R40-best": (f"ema{h}", [""]), "R40-last": (f"ema{h}", ["last_c4"]),
            "R20-last": (f"ema20{h}", ["last_c4"]),
            "CYC-snap": (f"cyc3{h}", ["snap0_c4", "snap1_c4", "snap2_c4"]), "CYC-last": (f"cyc3{h}", ["snap2_c4"])}
    out = {"note": __doc__, "loss": args.loss, "seeds": seeds, "arms": {}}
    for arm, (tag, ptags) in arms.items():
        try:
            e, mae = {}, {}
            for m, c in cfg.items():
                errs = []
                for s in seeds:
                    p, y = preds(f"{MR}_{c}_{tag}_s{s}", ptags)
                    errs.append(np.abs(p - y))
                e[m] = np.mean(errs, 0)
                mae[m] = [float(x.mean()) for x in errs]
        except FileNotFoundError as err:
            print(f"{arm:9s} incomplete ({Path(err.filename).parent.name})")
            continue
        r = {"MAE_per_seed": mae, "MAE_seed_mean": {m: float(np.mean(v)) for m, v in mae.items()},
             "sync_vs_bigru": paired(e["sync"] - e["bigru"]), "sync_vs_mamba": paired(e["sync"] - e["mamba"])}
        out["arms"][arm] = r
        ms = r["MAE_seed_mean"]
        print(f"{arm:9s} MAE sync {ms['sync']:.3f} bigru {ms['bigru']:.3f} mamba {ms['mamba']:.3f} | "
              + " | ".join(f"sync-{b} {r[f'sync_vs_{b}']['dMAE']:+.3f} [{r[f'sync_vs_{b}']['ci95'][0]:+.3f}, "
                           f"{r[f'sync_vs_{b}']['ci95'][1]:+.3f}] p {r[f'sync_vs_{b}']['p']:.3f}" for b in ("bigru", "mamba")))
        print(f"{'':9s} per seed: " + "  ".join(f"{m} " + "/".join(f"{x:.3f}" for x in v) for m, v in mae.items()))
    path = config.RESULTS / f"task3_val_{args.loss}.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
