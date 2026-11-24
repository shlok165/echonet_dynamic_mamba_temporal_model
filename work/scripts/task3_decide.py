"""Task 3 decision, A2 re-check and Task 2 power, all on VAL (4 clips, T=32). Reads saved predictions, trains nothing.

1. Decision: applies amendment A4 as written to the arms of task3_schedule.py. A new arm replaces R40-last only if its
   average over the three models of the seed-mean MAE is >= 0.03 lower AND it is lower for each of the three models.
2. A2 re-check: the Huber adoption rule (>= 0.03 better than 3-layer MSE and than 2-layer MSE), under the best-epoch
   scores it was decided on and under the end-of-training weights that A4 fixed. Reported, not re-decided here.
3. Power for Task 2: the statistic is the one Task 2 uses, i.e. k seeds' predictions averaged per video, then the
   absolute error, then the paired difference. SD(d) is the root mean square over the C(3, k) seed subsets (same subset
   for both models). SE = SD / sqrt(7465). Power is two-sided normal at alpha 0.05, and at 0.025 (the stricter Holm
   step). Two effect sizes: the observed VAL gap of that k, and half of it.
4. TOST-style 90% CIs of the seed-averaged gap.
CV models train on 5972 videos, so both gap and SD may differ there. Aggregates only -> results/task3_decision.json.
"""
import itertools
import json
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402
from scripts.task3_schedule import MR, paired, preds  # noqa: E402

SEEDS = (0, 1, 2)
N_CV = 7465
MARGIN = 0.03
CFG = {"sync": "sync_fx_l3s32", "bigru": "bigru_drop1", "mamba": "mamba_ind2"}
ARMS = {"R40-best": ("ema_hub", [""]), "R40-last": ("ema_hub", ["last_c4"]), "R20-last": ("ema20_hub", ["last_c4"]),
        "CYC-snap": ("cyc3_hub", ["snap0_c4", "snap1_c4", "snap2_c4"]), "CYC-last": ("cyc3_hub", ["snap2_c4"])}
NEW = ("R20-last", "CYC-snap", "CYC-last")
PHI = NormalDist().cdf


def power(delta, se, alpha):
    z = NormalDist().inv_cdf(1 - alpha / 2)
    return PHI(abs(delta) / se - z) + PHI(-abs(delta) / se - z)


def ci90(d):
    idx = np.random.default_rng(0).integers(0, len(d), size=(10000, len(d)))
    return [float(x) for x in np.percentile(d[idx].mean(1), [5, 95])]


def main():
    P = {}
    for arm, (tag, pt) in ARMS.items():
        for m, c in CFG.items():
            for s in SEEDS:
                P[arm, m, s], y = preds(f"{MR}_{c}_{tag}_s{s}", pt)
    err = {k: np.abs(p - y) for k, p in P.items()}
    mae = {a: {m: float(np.mean([err[a, m, s].mean() for s in SEEDS])) for m in CFG} for a in ARMS}
    out = {"note": __doc__, "MAE_seed_mean": mae, "decision": {}, "gaps": {}, "power": {}, "A2": {}}

    print("== 1. A4 decision ==")
    ref = np.mean(list(mae["R40-last"].values()))
    print(f"R40-last average {ref:.4f}")
    passing = []
    for a in NEW:
        avg = float(np.mean(list(mae[a].values())))
        delta = {m: mae[a][m] - mae["R40-last"][m] for m in CFG}
        c1, c2 = bool(avg <= ref - MARGIN), bool(all(d < 0 for d in delta.values()))
        out["decision"][a] = dict(average=avg, vs_R40_last=avg - float(ref), per_model_change=delta,
                                  margin_ok=c1, each_model_better=c2, passes=c1 and c2)
        if c1 and c2:
            passing.append((avg, a))
        print(f"{a:9s} average {avg:.4f} ({avg - ref:+.4f}) margin {c1} | change " +
              " ".join(f"{m} {d:+.4f}" for m, d in delta.items()) + f" | each better {c2} -> {'PASS' if c1 and c2 else 'fail'}")
    chosen = min(passing)[1] if passing else "R40-last"
    out["decision"]["chosen"] = chosen
    print("chosen by A4:", chosen)

    print("\n== 2. A2 (Huber) under both checkpoint rules ==")
    for rule, pt in (("best-epoch", [""]), ("end-of-training", ["last_c4"])):
        e = {}
        for name, (c, tag) in {"3L_huber": ("sync_fx_l3s32", "ema_hub"), "3L_mse": ("sync_fx_l3s32", "ema"),
                               "2L_mse": ("sync_novol_fixed", "ema")}.items():
            es = [np.abs(np.subtract(*preds(f"{MR}_{c}_{tag}_s{s}", pt))) for s in SEEDS]
            e[name] = np.mean(es, 0)
        m = {k: float(v.mean()) for k, v in e.items()}
        v3, v2 = paired(e["3L_huber"] - e["3L_mse"]), paired(e["3L_huber"] - e["2L_mse"])
        ok = bool(m["3L_huber"] <= m["3L_mse"] - MARGIN and m["3L_huber"] <= m["2L_mse"] - MARGIN)
        out["A2"][rule] = dict(MAE=m, vs_3L_mse=v3, vs_2L_mse=v2, rule_met=ok)
        print(f"{rule:16s} " + " ".join(f"{k} {x:.4f}" for k, x in m.items()) +
              f" | vs 3L MSE {v3['dMAE']:+.4f} p {v3['p']:.3f} | vs 2L MSE {v2['dMAE']:+.4f} p {v2['p']:.3f} | rule met: {ok}")

    print("\n== 3. gaps (seed-averaged errors) with 90% CI ==")
    for a in ARMS:
        for b in ("bigru", "mamba"):
            d = np.mean([err[a, "sync", s] - err[a, b, s] for s in SEEDS], 0)
            r = paired(d)
            r["ci90"] = ci90(d)
            r["tost_0.10"] = bool(r["ci90"][0] > -0.10 and r["ci90"][1] < 0.10)
            out["gaps"][f"{a}|{b}"] = r
            print(f"{a:9s} sync-{b:5s} {r['dMAE']:+.4f} 95% [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] p {r['p']:.3f} "
                  f"90% [{r['ci90'][0]:+.3f}, {r['ci90'][1]:+.3f}] TOST(0.10) {r['tost_0.10']}")

    print("\n== 4. Task 2 power (n = 7465, seeds' predictions averaged per video) ==")
    for a in ARMS:
        for b in ("bigru", "mamba"):
            for k in (1, 2, 3):
                ds = []
                for sub in itertools.combinations(SEEDS, k):
                    e = {m: np.abs(np.mean([P[a, m, s] for s in sub], 0) - y) for m in ("sync", b)}
                    ds.append(e["sync"] - e[b])
                sd = float(np.sqrt(np.mean([d.var(ddof=1) for d in ds])))
                g, se = float(np.mean([d.mean() for d in ds])), sd / np.sqrt(N_CV)
                r = dict(gap=g, sd=sd, se=float(se), mde_80=float(2.801585 * se),
                         power_obs=power(g, se, .05), power_obs_holm=power(g, se, .025),
                         power_half=power(g / 2, se, .05), power_half_holm=power(g / 2, se, .025))
                out["power"][f"{a}|{b}|{k}"] = r
                print(f"{a:9s} sync-{b:5s} k={k} gap {g:+.4f} SD {sd:.3f} SE {se:.4f} MDE80 {r['mde_80']:.3f} | power at gap "
                      f"{r['power_obs']:.2f} (a=.025 {r['power_obs_holm']:.2f}) at half {r['power_half']:.2f} ({r['power_half_holm']:.2f})")
    path = config.RESULTS / "task3_decision.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
