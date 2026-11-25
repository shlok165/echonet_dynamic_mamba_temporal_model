"""Capacity-matched baselines (analysis_plan A9 item 3), VAL, 4 clips, T=32, Huber, seeds 0-2, end-of-schedule weights.

Rules: R20-last (20-epoch cosine, tag ema20_hub) and R40-last (40-epoch, tag ema_hub). Compares the 3-layer Huber sync
(2,287,090 params) with the tuned baselines at their current and matched sizes: BiGRU 3 and 5 layers, Mamba 2 and 3 layers.
Writes aggregates only: results/capacity_match_val.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402
from scripts.task3_schedule import MR, paired, preds  # noqa: E402

SEEDS = (0, 1, 2)
MODELS = {"sync 3L": ("sync_fx_l3s32", 2287090), "bigru 3L (tuned, current)": ("bigru_drop1", 1742593),
          "bigru 5L (matched)": ("bigru_l5_drop1", 2335489), "mamba 2L (tuned, current)": ("mamba_ind2", 1729025),
          "mamba 3L (matched)": ("mamba_l3_ind2", 2167041)}
RULES = {"R20-last": "ema20_hub", "R40-last": "ema_hub"}


def main():
    out = {"note": __doc__, "rules": {}}
    for rule, tag in RULES.items():
        e, mae = {}, {}
        for lab, (cfg, _) in MODELS.items():
            try:
                es = [np.abs(np.subtract(*preds(f"{MR}_{cfg}_{tag}_s{s}", ["last_c4"]))) for s in SEEDS]
            except FileNotFoundError as ex:
                print(f"{rule} {lab}: missing {Path(ex.filename).parent.name}")
                continue
            e[lab], mae[lab] = np.mean(es, 0), [float(x.mean()) for x in es]
        r = {"params": {k: v[1] for k, v in MODELS.items()}, "MAE_per_seed": mae,
             "MAE_mean": {k: float(np.mean(v)) for k, v in mae.items()}, "pairs": {}}
        print(f"== {rule}: " + "  ".join(f"{k} {np.mean(v):.3f}" for k, v in mae.items()))

        def add(a, b, why):
            if a in e and b in e:
                x = paired(e[a] - e[b])
                r["pairs"][why] = dict(a=a, b=b, **x)
                print(f"   {why:38s} {x['dMAE']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}] p {x['p']:.3f}")
        for b in ("bigru 3L (tuned, current)", "bigru 5L (matched)", "mamba 2L (tuned, current)", "mamba 3L (matched)"):
            add("sync 3L", b, f"sync - {b}")
        add("bigru 5L (matched)", "bigru 3L (tuned, current)", "BiGRU layers: 5L - 3L")
        add("mamba 3L (matched)", "mamba 2L (tuned, current)", "Mamba layers: 3L - 2L")
        out["rules"][rule] = r
    (config.RESULTS / "capacity_match_val.json").write_text(json.dumps(out, indent=1))
    print("wrote", config.RESULTS / "capacity_match_val.json")


if __name__ == "__main__":
    main()
