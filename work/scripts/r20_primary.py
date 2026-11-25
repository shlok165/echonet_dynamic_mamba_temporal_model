"""Primary arm of the talk, R20-last (analysis_plan A10): 20-epoch cosine, end-of-schedule EMA weights, Huber loss.
VAL, 4 clips, T=32. sync 3-layer (2,287,090 params), tuned BiGRU (1,742,593), tuned Mamba (1,729,025). Seeds 0..K-1
(0-4 pre-registered, K = all that exist). No TEST, no epoch picked on VAL. Statistics as in the plan: per-video error =
|mean of 4 clips - label|, averaged over seeds, paired difference, bootstrap over videos (10,000 resamples, seed 0).

1. Per-seed MAE, seed-averaged paired gaps (SE, 95% CI, p) and the 90% CI / TOST (margin 0.10) against tuned Mamba.
2. Pre-decided branch B (claudescienceprompt entry 3) for sync - BiGRU.
3. BiGRU's penalty in this arm: its R20-last minus its own best end-of-schedule rule (R40-last), same seeds, paired.
4. Equal-size ensembles (members seeds 0..K-1, prediction averaging), same test.
Writes results/r20_primary_val.json. Usage: r20_primary.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402
from scripts.task3_schedule import MR, paired, preds  # noqa: E402

CFG = {"sync": "sync_fx_l3s32", "bigru": "bigru_drop1", "mamba": "mamba_ind2"}
PTAGS = ["last_c4"]
TAG = "ema20_hub"


def pred(m, s, tag=TAG):
    return preds(f"{MR}_{CFG[m]}_{tag}_s{s}", PTAGS)


def ci90(d):
    idx = np.random.default_rng(0).integers(0, len(d), size=(10000, len(d)))
    return [float(x) for x in np.percentile(d[idx].mean(1), [5, 95])]


def branch_b(g, hi):
    """Pre-decided branches: gap <= -0.07 with 95% CI excluding 0 -> as written; gap in (-0.07, -0.05] or CI crossing 0 ->
    ahead, not significant; gap > -0.05 -> no reliable advantage."""
    if g <= -0.07 and hi < 0:
        return "B1: gap <= -0.07 and CI excludes 0 -> primary slide as written"
    if g > -0.05:
        return "B3: gap above -0.05 -> no reliable advantage over BiGRU; lead with the checkpoint-rule finding"
    return "B2: gap between -0.05 and -0.07, or CI crosses 0 -> ahead of tuned BiGRU, not significant at this K"


def main():
    seeds = []
    for s in range(5):                # seeds 0-4 only: seeds 5-9 (A14) are analysed once, by r20_seeds10.py
        try:
            for m in CFG:
                pred(m, s)
            seeds.append(s)
        except FileNotFoundError:
            break
    y = pred("sync", 0)[1]
    E = {m: {s: np.abs(pred(m, s)[0] - y) for s in seeds} for m in CFG}
    out = {"note": __doc__, "seeds": seeds, "K": len(seeds)}

    print(f"R20-last, seeds {seeds} (K = {len(seeds)})")
    per = {m: [float(E[m][s].mean()) for s in seeds] for m in CFG}
    for m in CFG:
        print(f"  {m:6s} per seed " + "/".join(f"{x:.3f}" for x in per[m]) + f"  mean {np.mean(per[m]):.3f} sd {np.std(per[m], ddof=1):.3f}")
    out["per_seed_MAE"] = per

    res = {}
    for b in ("bigru", "mamba"):
        d = np.mean([E["sync"][s] - E[b][s] for s in seeds], 0)
        r = paired(d)
        r["ci90"] = ci90(d)
        r["tost_0.10"] = bool(r["ci90"][0] > -0.10 and r["ci90"][1] < 0.10)
        r["per_seed"] = [float((E["sync"][s] - E[b][s]).mean()) for s in seeds]
        res[b] = r
        print(f"  sync - {b:5s} {r['dMAE']:+.4f} SE {r['se']:.4f} 95% [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] p {r['p']:.4f} "
              f"90% [{r['ci90'][0]:+.4f}, {r['ci90'][1]:+.4f}] TOST(0.10) {r['tost_0.10']}  per seed " +
              "/".join(f"{v:+.3f}" for v in r["per_seed"]))
    out["gaps"] = res
    out["branch_B"] = branch_b(res["bigru"]["dMAE"], res["bigru"]["ci95"][1])
    print("  branch:", out["branch_B"])

    # post hoc (A12): seeds 0-2 were seen before this arm was chosen; seeds 3, 4 were not
    fresh = [s for s in seeds if s >= 3]
    if fresh:
        out["fresh_seeds_only"] = {}
        for b in ("bigru", "mamba"):
            r = paired(np.mean([E["sync"][s] - E[b][s] for s in fresh], 0))
            out["fresh_seeds_only"][b] = dict(seeds=fresh, **r)
            print(f"  fresh seeds {fresh} only, sync - {b:5s} {r['dMAE']:+.4f} 95% [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] p {r['p']:.4f}")

    # BiGRU penalty for being in the R20-last arm instead of its own end-of-schedule best (R40-last), same seeds 0-2
    S3 = (0, 1, 2)
    e40 = [np.abs(np.subtract(*preds(f"{MR}_{CFG['bigru']}_ema_hub_s{s}", ["last_c4"]))) for s in S3]
    d = np.mean([E["bigru"][s] - e40[s] for s in S3], 0)
    out["bigru_penalty_R20_vs_R40_last"] = paired(d)
    p = out["bigru_penalty_R20_vs_R40_last"]
    print(f"  BiGRU R20-last minus R40-last (seeds 0-2): {p['dMAE']:+.4f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] p {p['p']:.3f}")

    print("equal-size ensembles (R20-last, prediction averaging)")
    ens = {}
    for k in sorted({3, len(seeds)}):
        ss = seeds[:k]
        ep = {m: np.abs(np.mean([pred(m, s)[0] for s in ss], 0) - y) for m in CFG}
        r = {"K": k, "MAE": {m: float(v.mean()) for m, v in ep.items()}}
        for b in ("bigru", "mamba"):
            r[f"sync_vs_{b}"] = paired(ep["sync"] - ep[b])
        ens[k] = r
        print(f"  K={k} MAE " + " ".join(f"{m} {v:.3f}" for m, v in r["MAE"].items()) + " | " +
              " | ".join(f"sync-{b} {r[f'sync_vs_{b}']['dMAE']:+.3f} [{r[f'sync_vs_{b}']['ci95'][0]:+.3f}, "
                         f"{r[f'sync_vs_{b}']['ci95'][1]:+.3f}] p {r[f'sync_vs_{b}']['p']:.4f}" for b in ("bigru", "mamba")))
    out["ensembles"] = ens
    path = config.RESULTS / "r20_primary_val.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
