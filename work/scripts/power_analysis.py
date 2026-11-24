"""Task 0 power analysis on saved VAL predictions (multi-rate lineup, 3 seeds each).

For sync vs tuned BiGRU and sync vs tuned Mamba: paired dMAE, bootstrap SE, 95% CI, two-sided bootstrap p and the SD
of the per-video difference in absolute error, for seed-averaged errors (as compare_vs_bigru.paired) and for single
seeds paired by seed (what a one-seed-per-fold CV gives). Minimum detectable effects: MDE_sig = 1.96 SE (the
observed effect needed for p < 0.05), MDE_80 = (1.96 + 0.84) SE (true effect detected with 80% power).
Clip-count dependence: SD^2 of the per-video difference is measured with 1, 2 and 4 of the 4 saved clips per video and
fitted as a + b/k; 16 and 32 clips are extrapolations of that fit (they assume independent clip noise, so they are a
lower bound on SD -- Task 1 measures them). Writes only aggregates (results/power_analysis_val.json).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402

MR = "pe3xd24x1"
MODELS = {"sync": f"{MR}_sync_novol_fixed_ema", "bigru": f"{MR}_bigru_drop1_ema", "mamba": f"{MR}_mamba_ind2_ema"}
SEEDS = (0, 1, 2)
NS = (1288, 2576, 5000, 7465)
CLIP_SETS = {1: [[0], [1], [2], [3]], 2: [[0, 2], [1, 3]], 4: [[0, 1, 2, 3]]}
Z, ZP = 1.959964, 0.841621
B = 10000


def load(run):
    z = np.load(config.RESULTS / run / "val_preds_T32.npz", allow_pickle=True)
    V = len(z["names"])
    pred = np.full((V, 4), np.nan)
    pred[z["vid"], z["clip"]] = z["pred"]
    y = np.zeros(V)
    y[z["vid"]] = z["ef"]
    assert not np.isnan(pred).any()
    return z["names"], pred, y


def abs_err(pred, y, clips):
    return np.abs(pred[:, clips].mean(1) - y)


def boot(d, rng_seed=0):
    idx = np.random.default_rng(rng_seed).integers(0, len(d), size=(B, len(d)))
    b = d[idx].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    lo90, hi90 = np.percentile(b, [5, 95])
    p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
    return dict(dMAE=float(d.mean()), se_boot=float(b.std(ddof=1)), ci95=[float(lo), float(hi)],
                ci90=[float(lo90), float(hi90)], p=float(p), sd_diff=float(d.std(ddof=1)),
                se_analytic=float(d.std(ddof=1) / np.sqrt(len(d))), n=int(len(d)))


def main():
    data, names0, y0 = {}, None, None
    for m, base in MODELS.items():
        for s in SEEDS:
            names, pred, y = load(f"{base}_s{s}")
            if names0 is None:
                names0, y0 = names, y
            assert (names == names0).all() and np.allclose(y, y0)
            data[m, s] = pred
    out = {"note": __doc__, "per_model_MAE_4clip": {}, "comparisons": {}}
    for m in MODELS:
        out["per_model_MAE_4clip"][m] = [float(abs_err(data[m, s], y0, CLIP_SETS[4][0]).mean()) for s in SEEDS]

    for b in ("bigru", "mamba"):
        res = {}
        for k, sets in CLIP_SETS.items():
            # seed-averaged errors; for k < 4 average the SD^2 over the disjoint clip subsets
            avg = [np.mean([abs_err(data["sync", s], y0, c) for s in SEEDS], 0)
                   - np.mean([abs_err(data[b, s], y0, c) for s in SEEDS], 0) for c in sets]
            single = [abs_err(data["sync", s], y0, c) - abs_err(data[b, s], y0, c) for c in sets for s in SEEDS]
            res[k] = dict(seed_avg_var=float(np.mean([d.var(ddof=1) for d in avg])),
                          single_var=float(np.mean([d.var(ddof=1) for d in single])))
        main4_avg = boot(np.mean([abs_err(data["sync", s], y0, CLIP_SETS[4][0]) for s in SEEDS], 0)
                         - np.mean([abs_err(data[b, s], y0, CLIP_SETS[4][0]) for s in SEEDS], 0))
        main4_single = [boot(abs_err(data["sync", s], y0, CLIP_SETS[4][0]) - abs_err(data[b, s], y0, CLIP_SETS[4][0]))
                        for s in SEEDS]
        fits, mde = {}, {}
        for kind in ("seed_avg_var", "single_var"):
            ks = np.array(sorted(res))
            v = np.array([res[k][kind] for k in ks])
            A = np.stack([np.ones_like(ks, dtype=float), 1.0 / ks], 1)
            (a, bb), *_ = np.linalg.lstsq(A, v, rcond=None)
            fits[kind] = dict(a=float(a), b=float(bb))
            tab = {}
            for clips in (4, 16, 32):
                sd = float(np.sqrt(v[ks == 4][0])) if clips == 4 else float(np.sqrt(max(a + bb / clips, 1e-9)))
                tab[clips] = {"sd_diff": sd, **{str(n): dict(se=sd / np.sqrt(n), mde_sig=Z * sd / np.sqrt(n),
                                                             mde_80=(Z + ZP) * sd / np.sqrt(n)) for n in NS}}
            mde[kind] = tab
        out["comparisons"][f"sync_vs_{b}"] = dict(seed_averaged_4clip=main4_avg, single_seed_4clip=main4_single,
                                                  var_by_clips=res, var_fit=fits, mde=mde)
    path = config.RESULTS / "power_analysis_val.json"
    path.write_text(json.dumps(out, indent=1))

    print("per-model VAL MAE (4 clips, seeds 0-2):",
          {m: [round(x, 3) for x in v] for m, v in out["per_model_MAE_4clip"].items()})
    for c, r in out["comparisons"].items():
        a = r["seed_averaged_4clip"]
        print(f"\n{c}  seed-averaged: dMAE {a['dMAE']:+.4f}  SE_boot {a['se_boot']:.4f}  SE_analytic {a['se_analytic']:.4f}"
              f"  95% CI [{a['ci95'][0]:+.4f}, {a['ci95'][1]:+.4f}]  p {a['p']:.3f}  SD(d) {a['sd_diff']:.3f}")
        for s, x in zip(SEEDS, r["single_seed_4clip"]):
            print(f"   seed {s} vs seed {s}: dMAE {x['dMAE']:+.4f}  SE {x['se_boot']:.4f}  p {x['p']:.3f}  SD(d) {x['sd_diff']:.3f}")
        print("   SD(d) by clips used (measured):", {k: (round(np.sqrt(v['seed_avg_var']), 3), round(np.sqrt(v['single_var']), 3))
                                                   for k, v in r["var_by_clips"].items()}, "(seed-avg, single)")
        for kind in ("seed_avg_var", "single_var"):
            print(f"   MDE [{kind.replace('_var', '')}]  clips: n -> MDE_p<.05 / MDE_80%")
            for clips, t in r["mde"][kind].items():
                cells = "  ".join(f"{n}: {t[str(n)]['mde_sig']:.3f}/{t[str(n)]['mde_80']:.3f}" for n in NS)
                print(f"     {clips:2d} clips (SD {t['sd_diff']:.3f})  {cells}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
