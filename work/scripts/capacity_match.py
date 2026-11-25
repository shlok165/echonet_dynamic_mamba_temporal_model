"""Capacity-matched baselines (analysis_plan A9 item 3), VAL, 4 clips, T=32, Huber, seeds 0-2, end-of-schedule weights.

Rules: R20-last (20-epoch cosine, tag ema20_hub) and R40-last (40-epoch, tag ema_hub). Compares the 3-layer Huber sync
(2,287,090 params) with the tuned baselines at their current and matched sizes: BiGRU 3 and 5 layers, Mamba 2 and 3 layers.
Adds (A11): 90% CI and TOST(0.10) per pair; sync R20-last against each baseline's own best end-of-schedule rule; and the
R20-last table on seeds 0-4 once all five seeds of every model exist (the 3-seed table is the pre-registered A9 result).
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
RULES = {"R20-last": ("ema20_hub", SEEDS), "R40-last": ("ema_hub", SEEDS), "R20-last (seeds 0-4)": ("ema20_hub", (0, 1, 2, 3, 4))}
MARGIN = 0.10


def ci90(d):
    idx = np.random.default_rng(0).integers(0, len(d), size=(10000, len(d)))
    return [float(x) for x in np.percentile(d[idx].mean(1), [5, 95])]


def test(d):
    c = ci90(d)
    return dict(**paired(d), ci90=c, tost=bool(c[0] > -MARGIN and c[1] < MARGIN))


def show(why, x):
    print(f"   {why:46s} {x['dMAE']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}] p {x['p']:.3f}  90% "
          f"[{x['ci90'][0]:+.3f}, {x['ci90'][1]:+.3f}] TOST {x['tost']}")


def main():
    out = {"note": __doc__, "rules": {}}
    E = {}
    for rule, (tag, seeds) in RULES.items():
        e, mae = {}, {}
        for lab, (cfg, _) in MODELS.items():
            try:
                es = [np.abs(np.subtract(*preds(f"{MR}_{cfg}_{tag}_s{s}", ["last_c4"]))) for s in seeds]
            except FileNotFoundError as ex:
                print(f"{rule} {lab}: missing {Path(ex.filename).parent.name}")
                continue
            e[lab], mae[lab] = np.mean(es, 0), [float(x.mean()) for x in es]
        E[rule] = e
        r = {"params": {k: v[1] for k, v in MODELS.items()}, "MAE_per_seed": mae,
             "MAE_mean": {k: float(np.mean(v)) for k, v in mae.items()}, "seeds": list(seeds), "pairs": {}}
        print(f"== {rule}: " + "  ".join(f"{k} {np.mean(v):.3f}" for k, v in mae.items()))

        def add(a, b, why):
            if a in e and b in e:
                x = test(e[a] - e[b])
                r["pairs"][why] = dict(a=a, b=b, **x)
                show(why, x)
        for b in ("bigru 3L (tuned, current)", "bigru 5L (matched)", "mamba 2L (tuned, current)", "mamba 3L (matched)"):
            add("sync 3L", b, f"sync - {b}")
        add("bigru 5L (matched)", "bigru 3L (tuned, current)", "BiGRU layers: 5L - 3L")
        add("mamba 3L (matched)", "mamba 2L (tuned, current)", "Mamba layers: 3L - 2L")
        out["rules"][rule] = r
    print("== sync R20-last against each baseline at its own best end-of-schedule rule (seeds 0-2)")
    out["sync_R20_vs_own_best"] = {}
    for b in ("bigru 3L (tuned, current)", "bigru 5L (matched)", "mamba 2L (tuned, current)", "mamba 3L (matched)"):
        rule = min(("R20-last", "R40-last"), key=lambda q: E[q][b].mean())
        x = test(E["R20-last"]["sync 3L"] - E[rule][b])
        out["sync_R20_vs_own_best"][b] = dict(rule=rule, **x)
        show(f"sync R20 - {b} {rule}", x)
    print("== per seed, R20-last, sync - matched BiGRU")
    for rule in ("R20-last", "R20-last (seeds 0-4)"):
        m = out["rules"][rule]["MAE_per_seed"]
        if "sync 3L" in m and "bigru 5L (matched)" in m:
            print(f"   {rule}: " + "/".join(f"{a - b:+.3f}" for a, b in zip(m["sync 3L"], m["bigru 5L (matched)"])))
    (config.RESULTS / "capacity_match_val.json").write_text(json.dumps(out, indent=1))
    print("wrote", config.RESULTS / "capacity_match_val.json")


if __name__ == "__main__":
    main()
