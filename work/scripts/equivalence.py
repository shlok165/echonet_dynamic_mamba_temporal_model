"""Equivalence (TOST, margin 0.10 EF points) and headline-claim numbers on VAL, analysis only (no training, no TEST).

Two separate model families, never to be mixed in one claim:
  A. single-rate (3-frame-stack PanEcho features, run prefix pe3): sync_fixed (sync_novol_fixed_ema, 1,153,698 params),
     sync_hr (sync_novol_ema), tuned Mamba (mamba_ind2_ema), tuned BiGRU (bigru_drop1_ema), PanEcho Transformer fine-tuned on
     our protocol (panecho_tune_s3_lr0.0003, 14.19M params). 3 seeds, seed-averaged |errors|.
  B. multi-rate 3-layer Huber: sync_fx_l3s32 (2,287,090), bigru_drop1 (1,742,593), mamba_ind2 (1,729,025).
Rules: "best" = best.pt (the epoch with the lowest VAL MAE; for PanEcho's Transformer the epoch with the lowest 4-clip VAL
MAE), "last" = end-of-schedule EMA weights (tag last_c4; for the PanEcho Transformer the retrained runs
panecho_tune_s3_lr0.0003_rerun_last when present, used only if their epoch log equals the reported run's). "mixed" = our
models' end-of-schedule weights against the Transformer's best epoch (two different rules, conservative for our models).
TOST at +-0.10: 90% CI of the seed-averaged paired difference inside the margin. Writes results/equivalence_val.json.
Usage: equivalence.py [--last] (--last also reads the end-of-schedule predictions when present)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402
from scripts.task3_schedule import MR, paired, preds  # noqa: E402

A = {"sync_fixed": "pe3_sync_novol_fixed_ema", "sync_hr": "pe3_sync_novol_ema", "mamba_tuned": "pe3_mamba_ind2_ema",
     "bigru_tuned": "pe3_bigru_drop1_ema", "panecho_tf": "panecho_tune_s3_lr0.0003"}
B = {"sync": "sync_fx_l3s32", "bigru": "bigru_drop1", "mamba": "mamba_ind2"}
SEEDS = (0, 1, 2)
MARGIN = 0.10
TF_LAST = "panecho_tune_s3_lr0.0003_rerun_last"


def ci90(d):
    idx = np.random.default_rng(0).integers(0, len(d), size=(10000, len(d)))
    return [float(x) for x in np.percentile(d[idx].mean(1), [5, 95])]


def tf_log(name):
    return [x["val_MAE"] for x in json.load(open(config.RESULTS / name / "eval_VAL.json"))["log"]]


def same_training(s):
    """The retrained Transformer reproduces the reported run: max abs difference of the per-epoch VAL MAE logs."""
    a, b = tf_log(f"{A['panecho_tf']}_s{s}"), tf_log(f"{TF_LAST}_s{s}")
    return max(abs(x - y) for x, y in zip(a, b)) if len(a) == len(b) else float("inf")


def family_a(rule, out):
    tag = "" if rule == "best" else "last_c4"
    e, mae = {}, {}
    for m, base in A.items():
        try:
            if m == "panecho_tf" and rule == "last":
                dev = [same_training(s) for s in SEEDS]
                out["panecho_tf_rerun_max_log_diff"] = dev
                print("panecho_tf rerun vs reported run, max |VAL MAE log difference| per seed: " + " ".join(f"{x:.2e}" for x in dev))
                if max(dev) > 1e-4:
                    print("   not the reported run, panecho_tf left out of the last-weights rule")
                    continue
                es = [np.abs(np.subtract(*preds(f"{TF_LAST}_s{s}", [""]))) for s in SEEDS]
            elif m == "panecho_tf":
                es = [np.abs(np.subtract(*preds(f"{base}_s{s}", [""]))) for s in SEEDS]   # best epoch (rules best and mixed)
            else:
                es = [np.abs(np.subtract(*preds(f"{base}_s{s}", [tag]))) for s in SEEDS]
        except FileNotFoundError as ex:
            print(f"A {rule} {m}: missing {Path(ex.filename).parent.name}/{Path(ex.filename).name}")
            continue
        e[m], mae[m] = np.mean(es, 0), [float(x.mean()) for x in es]
    pairs = {}
    for x, y in (("sync_fixed", "mamba_tuned"), ("sync_fixed", "bigru_tuned"), ("sync_fixed", "panecho_tf"),
                 ("sync_hr", "panecho_tf"), ("sync_fixed", "sync_hr"), ("mamba_tuned", "panecho_tf"),
                 ("bigru_tuned", "panecho_tf")):
        if x in e and y in e:
            d = e[x] - e[y]
            c = ci90(d)
            pairs[f"{x} - {y}"] = dict(**paired(d), ci90=c, tost=bool(c[0] > -MARGIN and c[1] < MARGIN))
    out[f"A_{rule}"] = dict(MAE_per_seed=mae, MAE_seed_mean={m: float(np.mean(v)) for m, v in mae.items()}, pairs=pairs)
    print(f"== A single-rate, rule {rule}: " + "  ".join(f"{m} {np.mean(v):.3f}" for m, v in mae.items()))
    for k, r in pairs.items():
        print(f"   {k:26s} {r['dMAE']:+.3f} 95% [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] p {r['p']:.4f} 90% "
              f"[{r['ci90'][0]:+.3f}, {r['ci90'][1]:+.3f}] TOST(0.10) {r['tost']}")


def family_b(rules, out):
    for rule, (tag, pt, seeds) in rules.items():
        e, mae = {}, {}
        try:
            for m, c in B.items():
                es = [np.abs(np.subtract(*preds(f"{MR}_{c}_{tag}_s{s}", pt))) for s in seeds]
                e[m], mae[m] = np.mean(es, 0), [float(x.mean()) for x in es]
        except FileNotFoundError as ex:
            print(f"B {rule}: missing {Path(ex.filename).parent.name}")
            continue
        pr = {}
        for b in ("mamba", "bigru"):
            d = e["sync"] - e[b]
            c = ci90(d)
            pr[f"sync - {b}"] = dict(**paired(d), ci90=c, tost=bool(c[0] > -MARGIN and c[1] < MARGIN))
        out[f"B_{rule}"] = dict(seeds=list(seeds), MAE_per_seed=mae, pairs=pr)
        print(f"== B multi-rate 3-layer Huber, rule {rule} (seeds {list(seeds)}): " + "  ".join(f"{m} {np.mean(v):.3f}" for m, v in mae.items()))
        for k, r in pr.items():
            print(f"   {k:14s} {r['dMAE']:+.3f} 90% [{r['ci90'][0]:+.3f}, {r['ci90'][1]:+.3f}] TOST(0.10) {r['tost']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--last", action="store_true")
    args = ap.parse_args()
    out = {"note": __doc__, "margin": MARGIN}
    family_a("best", out)
    if args.last:
        family_a("last", out)
        family_a("mixed", out)
    S5 = (0, 1, 2, 3, 4)
    snap = ["snap0_c4", "snap1_c4", "snap2_c4"]
    family_b({"R40-best": ("ema_hub", [""], SEEDS), "R40-last": ("ema_hub", ["last_c4"], SEEDS),
              "R20-last": ("ema20_hub", ["last_c4"], SEEDS), "CYC-snap (3 seeds)": ("cyc3_hub", snap, SEEDS),
              "CYC-snap (5 seeds)": ("cyc3_hub", snap, S5)}, out)
    # PanEcho's Transformer: best vs last epoch VAL MAE (4-clip per-epoch log; no per-video predictions at the last epoch)
    tf = {}
    for s in SEEDS:
        log = [x["val_MAE"] for x in json.load(open(config.RESULTS / f"panecho_tune_s3_lr0.0003_s{s}" / "eval_VAL.json"))["log"]]
        tf[s] = dict(best=min(log), last=log[-1], mean_last5=float(np.mean(log[-5:])))
    out["panecho_tf_curve"] = dict(per_seed=tf, best_mean=float(np.mean([v["best"] for v in tf.values()])),
                                   last_mean=float(np.mean([v["last"] for v in tf.values()])))
    print(f"== PanEcho Transformer (VAL 4-clip, per seed best/last epoch): " +
          "  ".join(f"s{s} {v['best']:.3f}/{v['last']:.3f}" for s, v in tf.items()) +
          f"  | mean best {out['panecho_tf_curve']['best_mean']:.3f} last {out['panecho_tf_curve']['last_mean']:.3f}")
    # swing of the single-rate models: end-of-schedule minus best epoch, seed-mean MAE (the Transformer from its epoch log)
    if "A_last" in out:
        sw = {m: out["A_last"]["MAE_seed_mean"][m] - out["A_best"]["MAE_seed_mean"][m]
              for m in out["A_last"]["MAE_seed_mean"] if m != "panecho_tf"}
        c = out["panecho_tf_curve"]
        sw["panecho_tf"] = c["last_mean"] - c["best_mean"]
        out["A_swing_last_minus_best"] = sw
        d = out["A_last"]["MAE_seed_mean"]["sync_fixed"] - c["last_mean"]
        out["A_last_sync_fixed_minus_tf_unpaired"] = d
        print("== single-rate swing (last - best): " + "  ".join(f"{m} {v:+.3f}" for m, v in sw.items()))
        print(f"   sync_fixed last minus Transformer last, difference of seed means (unpaired, no CI): {d:+.3f}")
    # parameters and FLOPs of the single-rate heads at T = 32, as benchmarked (results/bench_feat.json); frozen encoder excluded
    b = json.load(open(config.RESULTS / "bench_feat.json"))["models"]
    out["bench_T32"] = {m: dict(params=b[m]["params_total"], gflops=b[m]["by_T"]["32"]["fwd_gflops_per_clip"])
                        for m in ("sync_fixed", "sync_hr", "mamba", "bigru", "panecho_tf")}
    print("== heads only, T=32, single-rate input:")
    for m, v in out["bench_T32"].items():
        print(f"   {m:11s} params {v['params']:>11,d}  {v['gflops']:.4f} GFLOP/clip")
    sf = out["bench_T32"]["sync_fixed"]
    for m in ("mamba", "bigru", "panecho_tf"):
        o = out["bench_T32"][m]
        print(f"   sync_fixed vs {m}: params {sf['params']/o['params']:.3f}x, GFLOP {sf['gflops']/o['gflops']:.3f}x")
    (config.RESULTS / "equivalence_val.json").write_text(json.dumps(out, indent=1))
    print("wrote", config.RESULTS / "equivalence_val.json")


if __name__ == "__main__":
    main()
