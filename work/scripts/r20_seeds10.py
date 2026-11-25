"""Fixed-N extension of the primary arm R20-last to seeds 0-9 (analysis_plan A14, pre-registered before any seed 5-9 run).
VAL only, 4 clips, T=32, multi-rate input, Huber, 20-epoch cosine, end-of-schedule EMA weights. sync 3 layers (2,287,090 params),
tuned BiGRU (1,742,593), tuned Mamba (1,729,025). No TEST, no epoch picked on VAL.

It is run ONCE, with --final, after every seed 5-9 run has finished or failed twice (the queue passes the flag). Without --final it
refuses to run. Failed runs: the seeds used are those for which all three models exist (A14 item 5), and K is printed and saved.

Reported, all from the same per-video errors (|mean of 4 clips - label|):
1. Side by side: seeds 0-4 (5 seeds) and all seeds (10 if none failed): seed-averaged paired gap, 95% CI, p (bootstrap over videos,
   10,000 resamples, seed 0), 90% CI and TOST +-0.10 against Mamba.
2. The same for seeds 5-9 only: the only seeds nobody had seen when the extension was decided.
3. p x 3 (Bonferroni over the three looks at K = 3, 5, 10) and a two-way bootstrap (seeds and videos resampled), because the
   pre-registered bootstrap resamples videos only.
4. Pre-decided wording (A14 item 4). Equal-size ensembles (K members, fixed).
Writes results/r20_seeds10_val.json. Usage: r20_seeds10.py --final
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402
from scripts.task3_schedule import MR, paired, preds  # noqa: E402

CFG = {"sync": "sync_fx_l3s32", "bigru": "bigru_drop1", "mamba": "mamba_ind2"}
TAG, PTAGS, SEEDS, LOOKS, MARGIN = "ema20_hub", ["last_c4"], tuple(range(10)), 3, 0.10


def ci(d, q):
    idx = np.random.default_rng(0).integers(0, len(d), size=(10000, len(d)))
    return [float(x) for x in np.percentile(d[idx].mean(1), q)]


def two_way(D, B=10000):
    """D seeds x videos; resample both."""
    rng = np.random.default_rng(0)
    K, n = D.shape
    b = np.empty(B)
    for i in range(B):
        b[i] = D[rng.integers(0, K, K)].mean(0)[rng.integers(0, n, n)].mean()
    return dict(se=float(b.std(ddof=1)), ci95=[float(x) for x in np.percentile(b, [2.5, 97.5])])


def wording(g, hi, p3):
    """A14 item 4, on all seeds. B1-B3 are entry 3's thresholds, unchanged; the look correction can only make it weaker."""
    if g <= -0.07 and hi < 0 and p3 < 0.05:
        return "B1 at all looks: gap <= -0.07, 95% CI below 0, p x 3 looks < 0.05 -> counts as ahead of tuned BiGRU, looks stated"
    if g > -0.05:
        return "B3: gap above -0.05 -> no reliable advantage over tuned BiGRU"
    if hi < 0:
        return "B2 (nominal only): 95% CI below 0 but not a gap <= -0.07 with p x 3 < 0.05 -> ahead by point estimate, not after the look correction"
    return "B2: 95% CI crosses 0 -> ahead by point estimate, not significant"


def block(E, seeds):
    r = {"seeds": list(seeds), "K": len(seeds), "MAE_mean": {}, "MAE_per_seed": {}, "MAE_sd": {}}
    for m in CFG:
        v = [float(E[m][s].mean()) for s in seeds]
        r["MAE_mean"][m], r["MAE_per_seed"][m], r["MAE_sd"][m] = float(np.mean(v)), v, float(np.std(v, ddof=1))
    for b in ("bigru", "mamba"):
        D = np.array([E["sync"][s] - E[b][s] for s in seeds])
        d = D.mean(0)
        x = paired(d)
        x["ci90"] = ci(d, [5, 95])
        x["tost_0.10"] = bool(x["ci90"][0] > -MARGIN and x["ci90"][1] < MARGIN)
        x["p_x3_looks"] = float(min(1.0, LOOKS * x["p"]))
        x["per_seed"] = [float(g) for g in D.mean(1)]
        x["seed_se"] = float(D.mean(1).std(ddof=1) / len(seeds) ** 0.5)
        x["n_seeds_sync_lower"] = int((D.mean(1) < 0).sum())
        x["two_way"] = two_way(D)
        r[f"sync_minus_{b}"] = x
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="every seed 5-9 run has finished or failed twice")
    if not ap.parse_args().final:
        sys.exit("refusing: this analysis is run once, after all seed 5-9 runs (analysis_plan A14). Pass --final then.")

    missing, E, y = [], {m: {} for m in CFG}, None
    P = {m: {} for m in CFG}
    for m in CFG:
        for s in SEEDS:
            try:
                p, t = preds(f"{MR}_{CFG[m]}_{TAG}_s{s}", PTAGS)
            except FileNotFoundError:
                missing.append(f"{CFG[m]} seed {s}")
                continue
            y = t if y is None else y
            assert np.array_equal(t, y)
            P[m][s], E[m][s] = p, np.abs(p - t)
    seeds = [s for s in SEEDS if all(s in E[m] for m in CFG)]
    out = {"note": __doc__, "generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "n": int(len(y)), "missing_runs": missing,
           "seeds_used": seeds, "K": len(seeds), "planned_K": len(SEEDS)}
    print(f"seeds used {seeds} (K = {len(seeds)} of {len(SEEDS)} planned); missing runs: {missing or 'none'}; n = {len(y)}")

    blocks = {"seeds 0-4 (already reported)": [s for s in seeds if s < 5], "all seeds (primary, A14)": seeds,
              "seeds 5-9 only (never seen before)": [s for s in seeds if s >= 5]}
    for lab, ss in blocks.items():
        if len(ss) < 2:
            print(f"{lab}: fewer than 2 seeds, not computed")
            continue
        r = block(E, ss)
        out[lab] = r
        print(f"== {lab}: seeds {ss}")
        for m in CFG:
            print(f"  {m:6s} mean {r['MAE_mean'][m]:.3f} sd {r['MAE_sd'][m]:.3f} per seed " + "/".join(f"{v:.3f}" for v in r["MAE_per_seed"][m]))
        for b in ("bigru", "mamba"):
            x = r[f"sync_minus_{b}"]
            print(f"  sync - {b:5s} {x['dMAE']:+.4f} 95% [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] p {x['p']:.4f} (x3 looks {x['p_x3_looks']:.4f}) "
                  f"90% [{x['ci90'][0]:+.4f}, {x['ci90'][1]:+.4f}] TOST {x['tost_0.10']} | two-way 95% [{x['two_way']['ci95'][0]:+.4f}, {x['two_way']['ci95'][1]:+.4f}] "
                  f"| video SE {x['se']:.4f} seed SE {x['seed_se']:.4f} | sync lower in {x['n_seeds_sync_lower']}/{len(ss)} seeds | per seed " +
                  "/".join(f"{g:+.3f}" for g in x["per_seed"]))
    x = out["all seeds (primary, A14)"]["sync_minus_bigru"]
    out["wording_branch"] = wording(x["dMAE"], x["ci95"][1], x["p_x3_looks"])
    print("wording:", out["wording_branch"])

    ens = {}
    for k, ss in (("5", [s for s in seeds if s < 5]), (str(len(seeds)), seeds)):
        ep = {m: np.abs(np.mean([P[m][s] for s in ss], 0) - y) for m in CFG}
        r = {"members": ss, "MAE": {m: float(v.mean()) for m, v in ep.items()}}
        for b in ("bigru", "mamba"):
            r[f"sync_minus_{b}"] = paired(ep["sync"] - ep[b])
        ens[k] = r
        print(f"ensemble K={k}: " + " ".join(f"{m} {v:.3f}" for m, v in r["MAE"].items()) + " | " +
              " | ".join(f"sync-{b} {r[f'sync_minus_{b}']['dMAE']:+.3f} [{r[f'sync_minus_{b}']['ci95'][0]:+.3f}, "
                         f"{r[f'sync_minus_{b}']['ci95'][1]:+.3f}] p {r[f'sync_minus_{b}']['p']:.4f}" for b in ("bigru", "mamba")))
    out["ensembles"] = ens
    path = config.RESULTS / "r20_seeds10_val.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
