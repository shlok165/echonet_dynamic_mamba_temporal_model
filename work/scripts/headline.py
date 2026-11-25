"""Talk tables on VAL (4 clips, T=32) from saved predictions. No training, no TEST. Aggregates only.

Config: 3-layer sync (sync_fx_l3s32), tuned BiGRU (bigru_drop1), tuned Mamba (mamba_ind2), all with Huber loss. Seeds are
paired (same index for every model). Per-video error of a model = its prediction (for the snapshot rule: mean of the 3
cycle-end EMA snapshots), averaged over seeds; paired differences are seed-averaged |errors|, bootstrap over videos
(10,000 resamples, seed 0).

1. Five checkpoint rules (seeds 0-2): MAE, paired sync - BiGRU and sync - Mamba, Holm-adjusted p over the five rules.
2. Snapshot rule, seeds 0..K-1: per-seed MAE (seed spread), paired gaps with 95% CI, TOST (0.10) vs Mamba.
3. Headline check: sync under the snapshot rule vs BiGRU and Mamba under the OTHER schedules and the MSE loss. BiGRU was
   tuned at 40 epochs, so its snapshot-rule MAE is not its best one; this says how much of the gap is that.
4. Equal-size ensembles (members = seeds 0..K-1, prediction averaging across members), same test.
5. Replication power for the declared TEST look: SE at n = 1277 from the VAL per-video SD, for shrinkage factors.
Usage: headline.py [--k 5]  (K seeds; default uses every seed present, 3 or 5)  -> results/headline_val.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402
from scripts.task3_decide import power  # noqa: E402
from scripts.task3_schedule import MR, paired, preds  # noqa: E402

CFG = {"sync": "sync_fx_l3s32", "bigru": "bigru_drop1", "mamba": "mamba_ind2"}
SNAP = ["snap0_c4", "snap1_c4", "snap2_c4"]
RULES = {"R40-best": ("ema_hub", [""]), "R40-last": ("ema_hub", ["last_c4"]), "R20-last": ("ema20_hub", ["last_c4"]),
         "CYC-snap": ("cyc3_hub", SNAP), "CYC-last": ("cyc3_hub", ["snap2_c4"])}


def err(m, rule, seed):
    tag, pt = RULES[rule]
    p, y = preds(f"{MR}_{CFG[m]}_{tag}_s{seed}", pt)
    return np.abs(p - y)


def pred(m, rule, seed):
    tag, pt = RULES[rule]
    return preds(f"{MR}_{CFG[m]}_{tag}_s{seed}", pt)


def ci90(d):
    idx = np.random.default_rng(0).integers(0, len(d), size=(10000, len(d)))
    return [float(x) for x in np.percentile(d[idx].mean(1), [5, 95])]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        out[i] = min(1.0, run)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=None)
    args = ap.parse_args()
    out = {"note": __doc__}

    print("== 1. five checkpoint rules, seeds 0-2 ==")
    S3 = (0, 1, 2)
    rows, ps = {}, {"bigru": [], "mamba": []}
    for rule in RULES:
        e = {m: np.mean([err(m, rule, s) for s in S3], 0) for m in CFG}
        r = {"MAE": {m: float(e[m].mean()) for m in CFG},
             "sync_vs_bigru": paired(e["sync"] - e["bigru"]), "sync_vs_mamba": paired(e["sync"] - e["mamba"])}
        for b in ("bigru", "mamba"):
            r[f"sync_vs_{b}"]["ci90"] = ci90(e["sync"] - e[b])
            ps[b].append(r[f"sync_vs_{b}"]["p"])
        rows[rule] = r
    for b in ("bigru", "mamba"):
        for rule, hp in zip(RULES, holm(ps[b])):
            rows[rule][f"sync_vs_{b}"]["p_holm5"] = hp
    for rule, r in rows.items():
        a, b = r["sync_vs_bigru"], r["sync_vs_mamba"]
        print(f"{rule:9s} MAE sync {r['MAE']['sync']:.3f} bigru {r['MAE']['bigru']:.3f} mamba {r['MAE']['mamba']:.3f} | "
              f"sync-bigru {a['dMAE']:+.3f} [{a['ci95'][0]:+.3f}, {a['ci95'][1]:+.3f}] p {a['p']:.4f} (Holm {a['p_holm5']:.4f}) | "
              f"sync-mamba {b['dMAE']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}] p {b['p']:.3f}")
    swing = {m: rows["R40-last"]["MAE"][m] - rows["R40-best"]["MAE"][m] for m in CFG}
    out["rules"], out["swing_last_minus_best"] = rows, swing
    print("swing R40-last - R40-best:", {m: round(v, 3) for m, v in swing.items()})

    print("\n== 2. snapshot rule, per seed and 5-seed gap ==")
    seeds = []
    for s in range(8):
        try:
            preds(f"{MR}_{CFG['sync']}_cyc3_hub_s{s}", SNAP)
            preds(f"{MR}_{CFG['mamba']}_cyc3_hub_s{s}", SNAP)
            preds(f"{MR}_{CFG['bigru']}_cyc3_hub_s{s}", SNAP)
            seeds.append(s)
        except FileNotFoundError:
            break
    K = args.k or len(seeds)
    seeds = seeds[:K]
    per = {m: [float(err(m, "CYC-snap", s).mean()) for s in seeds] for m in CFG}
    e5 = {m: np.mean([err(m, "CYC-snap", s) for s in seeds], 0) for m in CFG}
    r5 = {"K": len(seeds), "seeds": seeds, "per_seed_MAE": per,
          "seed_mean": {m: float(np.mean(v)) for m, v in per.items()},
          "seed_sd": {m: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for m, v in per.items()},
          "sync_vs_bigru": paired(e5["sync"] - e5["bigru"]), "sync_vs_mamba": paired(e5["sync"] - e5["mamba"])}
    for b in ("bigru", "mamba"):
        d = e5["sync"] - e5[b]
        r5[f"sync_vs_{b}"]["ci90"] = ci90(d)
        r5[f"sync_vs_{b}"]["tost_0_10"] = bool(r5[f"sync_vs_{b}"]["ci90"][0] > -.10 and r5[f"sync_vs_{b}"]["ci90"][1] < .10)
        r5[f"sync_vs_{b}"]["per_seed"] = [float((err("sync", "CYC-snap", s) - err(b, "CYC-snap", s)).mean()) for s in seeds]
    out["snapshot"] = r5
    for m in CFG:
        print(f"{m:6s} per seed " + "/".join(f"{x:.3f}" for x in per[m]) + f"  mean {r5['seed_mean'][m]:.3f} sd {r5['seed_sd'][m]:.3f}")
    for b in ("bigru", "mamba"):
        x = r5[f"sync_vs_{b}"]
        print(f"K={len(seeds)} sync-{b:5s} {x['dMAE']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] p {x['p']:.4f} 90% "
              f"[{x['ci90'][0]:+.3f}, {x['ci90'][1]:+.3f}] TOST(0.10) {x['tost_0_10']} per seed " +
              "/".join(f"{v:+.3f}" for v in x["per_seed"]))

    print("\n== 3. headline check: snapshot-rule sync vs the baselines under other rules ==")
    chk = {}
    esync = np.mean([err("sync", "CYC-snap", s) for s in S3], 0)
    other = {"CYC-snap (same rule)": ("bigru", "CYC-snap", False), "R20-last": ("bigru", "R20-last", False),
             "R40-last": ("bigru", "R40-last", False), "R40-best (VAL-picked epoch)": ("bigru", "R40-best", False),
             "R40-last MSE loss": ("bigru", "R40-last", True), "mamba R40-last": ("mamba", "R40-last", False),
             "mamba R20-last": ("mamba", "R20-last", False), "mamba CYC-snap": ("mamba", "CYC-snap", False)}
    for name, (m, rule, mse) in other.items():
        if mse:     # 2-layer MSE-loss baseline of the v1 plan, 40 epochs, final weights (R40 "ema" runs)
            e = []
            for s in S3:
                p, y = preds(f"{MR}_{CFG[m]}_ema_s{s}", ["last_c4"])
                e.append(np.abs(p - y))
            b = np.mean(e, 0)
        else:
            b = np.mean([err(m, rule, s) for s in S3], 0)
        r = paired(esync - b)
        chk[name] = dict(baseline_MAE=float(b.mean()), **r)
        print(f"{name:28s} baseline {b.mean():.3f}  sync(snap, 3.973) - it {r['dMAE']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] p {r['p']:.3f}")
    out["headline_check"] = chk

    print("\n== 3b. rules without any epoch picking (seeds 0-2): sync rule x baseline rule, gap (p) ==")
    NS = ["R40-last", "R20-last", "CYC-snap", "CYC-last"]
    es = {m: {r: np.mean([err(m, r, s) for s in S3], 0) for r in NS} for m in CFG}
    mat = {}
    for b in ("bigru", "mamba"):
        for rs in NS:
            for rb in NS:
                x = paired(es["sync"][rs] - es[b][rb])
                mat[f"sync {rs} - {b} {rb}"] = dict(sync_MAE=float(es["sync"][rs].mean()),
                                                    base_MAE=float(es[b][rb].mean()), **x)
    out["matrix"] = mat
    best = {m: min(NS, key=lambda r: es[m][r].mean()) for m in CFG}
    out["best_rule_per_model"] = {m: dict(rule=best[m], MAE=float(es[m][best[m]].mean())) for m in CFG}
    print("best rule per model (VAL):", {m: (best[m], round(float(es[m][best[m]].mean()), 3)) for m in CFG})
    own = {}
    for b in ("bigru", "mamba"):
        d = es["sync"][best["sync"]] - es[b][best[b]]
        own[b] = dict(sync_rule=best["sync"], base_rule=best[b], ci90=ci90(d), **paired(d))
        print(f"own best: sync {best['sync']} vs {b} {best[b]}: {own[b]['dMAE']:+.3f} [{own[b]['ci95'][0]:+.3f}, "
              f"{own[b]['ci95'][1]:+.3f}] p {own[b]['p']:.4f} 90% [{own[b]['ci90'][0]:+.3f}, {own[b]['ci90'][1]:+.3f}]")
    out["own_best"] = own
    for b in ("bigru", "mamba"):
        print(f"matrix, sync rule (rows) minus {b} rule (columns), gap/p:")
        for rs in NS:
            print("   " + f"{rs:9s} " + "  ".join(f"{rb} {mat[f'sync {rs} - {b} {rb}']['dMAE']:+.3f}/"
                                                  f"{mat[f'sync {rs} - {b} {rb}']['p']:.3f}" for rb in NS))

    print("\n== 4. equal-size ensembles ==")
    ens = {}
    for k in ([3, len(seeds)] if len(seeds) != 3 else [3]):
        ss = seeds[:k]
        ep, y = {}, None
        for m in CFG:
            P = []
            for s in ss:
                p, y = pred(m, "CYC-snap", s)
                P.append(p)
            ep[m] = np.abs(np.mean(P, 0) - y)
        r = {"K": k, "MAE": {m: float(v.mean()) for m, v in ep.items()},
             "sync_vs_bigru": paired(ep["sync"] - ep["bigru"]), "sync_vs_mamba": paired(ep["sync"] - ep["mamba"])}
        ens[k] = r
        print(f"K={k} MAE " + " ".join(f"{m} {v:.3f}" for m, v in r["MAE"].items()) + " | " +
              " | ".join(f"sync-{b} {r[f'sync_vs_{b}']['dMAE']:+.3f} [{r[f'sync_vs_{b}']['ci95'][0]:+.3f}, {r[f'sync_vs_{b}']['ci95'][1]:+.3f}] p {r[f'sync_vs_{b}']['p']:.4f}" for b in ("bigru", "mamba")))
    out["ensembles"] = ens

    print("\n== 5. TEST-look power (n = 1277, SD of the seed-averaged VAL gap), by contrast and shrinkage of the VAL gap ==")
    contrasts = {"sync CYC-snap - bigru CYC-snap": e5["sync"] - e5["bigru"],
                 "sync CYC-snap - bigru R40-last": es["sync"]["CYC-snap"] - es["bigru"]["R40-last"],
                 f"sync {best['sync']} - bigru {best['bigru']} (own best rule each)":
                     es["sync"][best["sync"]] - es["bigru"][best["bigru"]]}
    rep = {}
    for name, d in contrasts.items():
        sd = float(d.std(ddof=1))
        se, gap = sd / np.sqrt(1277), float(d.mean())
        r = dict(gap_val=gap, sd=sd, se_test=float(se), scenarios={})
        for f, label in ((1.0, "VAL gap as is"), (0.67, "x0.67"), (0.5, "half"), (0.25, "quarter")):
            r["scenarios"][label] = dict(gap=gap * f, power_p05=power(gap * f, se, .05))
        rep[name] = r
        print(f"{name}: VAL gap {gap:+.3f}, SE on TEST {se:.4f}; P(p < 0.05) " +
              ", ".join(f"{k} {v['power_p05']:.2f}" for k, v in r["scenarios"].items()))
    out["test_look"] = rep
    path = config.RESULTS / "headline_val.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
