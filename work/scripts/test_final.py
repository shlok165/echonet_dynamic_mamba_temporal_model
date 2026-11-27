"""A23: the single reserved TEST evaluation of the final configuration (declared second look). Written before it runs.

Models (multi-rate input, Huber, R20-last: 20-epoch cosine, end-of-schedule EMA weights, trained on TRAIN):
  sync        pe3xd24x1_sync_fx_l3s32_ema20_hub_s<seed>   (2,287,090 params, the submitted model)
  tuned BiGRU pe3xd24x1_bigru_drop1_ema20_hub_s<seed>     (1,742,593)
  tuned Mamba pe3xd24x1_mamba_ind2_ema20_hub_s<seed>      (1,729,025)
Seeds 0-9 (the A14 set). Each run is read once on TEST by scripts/evaluate.py --split TEST --ckpt last --tag last:
seeds 0-2 with the full brief evaluation (T = 8, 16, 32, 64, 128; frame-order shuffle; cosine smoothness; EF SD across
clips; periodicity; Bland-Altman; ED/ES ridge probe on frozen Z_t at T 32), seeds 3-9 with --fast (T 32 predictions).

Reported (aggregates only):
1. Main table, T 32, 4 clips, n = 1277: every brief metric (MAE, MSE, RMSE, R2, MAPE, Pearson, Spearman, CCC, bias,
   within 5/10, AUROC EF<40/<50, Bland-Altman limits) as the mean over seeds 0-9 of each seed's metric.
2. Paired dMAE sync - BiGRU and sync - Mamba: per-video |error| averaged over seeds 0-9, bootstrap over videos (10,000,
   seed 0), 95% CI and p; 90% CI and TOST +-0.10. Wording thresholds as A18 (applied to the TEST gap vs BiGRU):
   R1 gap <= -0.05 and CI below 0; R2 gap <= -0.05 and CI includes 0; R3 gap above -0.05 (sub-labels as A18).
3. Temporal quality, consistency, clip-length and frame-order results: mean over seeds 0-2.
The TEST look is final: no model, setting or checkpoint changes after it. Run once with --final.
Writes results/test_final.json.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402
from cardiac.metrics import regression_metrics, threshold_metrics  # noqa: E402
from scripts.task3_schedule import paired  # noqa: E402

MR = "pe3xd24x1"
CFG = {"sync": "sync_fx_l3s32", "bigru": "bigru_drop1", "mamba": "mamba_ind2"}
SEEDS, FULL = tuple(range(10)), (0, 1, 2)
KEYS = ("MAE", "MSE", "RMSE", "R2", "MAPE", "Pearson", "Spearman", "CCC", "bias", "within5", "within10",
        "AUROC_lt40", "AUROC_lt50")


def run(m, s):
    return f"{MR}_{CFG[m]}_ema20_hub_s{s}"


def preds(r, T=32):
    z = np.load(config.RESULTS / r / f"test_preds_T{T}_last.npz", allow_pickle=True)
    V = len(z["names"])
    s, c, y = np.zeros(V), np.zeros(V), np.zeros(V)
    np.add.at(s, z["vid"], z["pred"])
    np.add.at(c, z["vid"], 1)
    y[z["vid"]] = z["ef"]
    return np.asarray(z["names"]).astype(str), s / c, y


def ci90(d):
    idx = np.random.default_rng(0).integers(0, len(d), size=(10000, len(d)))
    return [float(x) for x in np.percentile(d[idx].mean(1), [5, 95])]


def label(g, lo, hi):
    if g <= -0.05:
        return "R1: gap <= -0.05 and 95% CI below 0" if hi < 0 else "R2: gap <= -0.05, 95% CI includes 0"
    sub = "a smaller advantage remains" if hi < 0 else ("reversed" if lo > 0 else "no detectable difference")
    return f"R3: gap above -0.05 ({sub})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if not a.final:
        sys.exit("refusing: run once, after every TEST reading (analysis_plan A23). Pass --final then.")
    out = {"note": __doc__, "generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "models": {}, "paired": {}}
    E, names0, y0, seeds_ok = {}, None, None, []
    for s in SEEDS:
        try:
            got = {m: preds(run(m, s)) for m in CFG}
        except FileNotFoundError:
            continue
        for m, (n, p, y) in got.items():
            if names0 is None:
                names0, y0 = n, y
            assert (n == names0).all() and np.allclose(y, y0)
            E.setdefault(m, {})[s] = p
        seeds_ok.append(s)
    out["seeds"] = seeds_ok
    out["n"] = int(len(y0))
    for m in CFG:
        per = []
        for s in seeds_ok:
            r = regression_metrics(y0, E[m][s])
            r.update(threshold_metrics(y0, E[m][s], 40))
            r.update(threshold_metrics(y0, E[m][s], 50))
            d = E[m][s] - y0
            r["BA_loa"] = [float(d.mean() - 1.96 * d.std(ddof=1)), float(d.mean() + 1.96 * d.std(ddof=1))]
            per.append(r)
        o = {k: float(np.mean([r[k] for r in per])) for k in KEYS}
        o["MAE_per_seed"] = [r["MAE"] for r in per]
        o["MAE_sd"] = float(np.std(o["MAE_per_seed"], ddof=1)) if len(per) > 1 else None
        o["BA_loa"] = [float(np.mean([r["BA_loa"][i] for r in per])) for i in (0, 1)]
        # brief temporal evaluation, seeds 0-2 (full evaluate.py runs)
        F = []
        for s in FULL:
            p = config.RESULTS / run(m, s) / "eval_last.json"
            if p.exists():
                F.append(json.loads(p.read_text()))
        if F:
            t32 = [f["by_T"]["32"] for f in F if "32" in f["by_T"] and "cosine_smoothness" in f["by_T"]["32"]]
            if t32:
                o["cosine_smoothness"] = float(np.mean([t["cosine_smoothness"] for t in t32]))
                o["ef_sd_across_clips"] = float(np.mean([t["ef_std_across_clips"]["mean_std"] for t in t32]))
                o["autocorr_peak"] = float(np.mean([t["periodicity"]["autocorr_peak_mean"] for t in t32]))
                o["shuffled_MAE"] = float(np.mean([t["shuffled_ef"]["MAE"] for t in t32]))
                o["shuffled_R2"] = float(np.mean([t["shuffled_ef"]["R2"] for t in t32]))
                o["infer_ms_per_video"] = float(np.mean([t["infer_model_ms_per_video"] for t in t32]))
                o["infer_peak_gib"] = float(np.mean([t["infer_peak_gib"] for t in t32]))
            Ts = sorted({T for f in F for T in f["by_T"]}, key=int)
            o["by_T_MAE"] = {T: float(np.mean([f["by_T"][T]["ef"]["MAE"] for f in F if T in f["by_T"]])) for T in Ts}
            o["by_T_R2"] = {T: float(np.mean([f["by_T"][T]["ef"]["R2"] for f in F if T in f["by_T"]])) for T in Ts}
            pr = [f["probe"]["32"] for f in F if "probe" in f and "32" in f["probe"]]
            if pr:
                o["probe_Z_ED_ES"] = [float(np.mean([p["Z"]["test"][k]["mean"] for p in pr])) for k in ("ED", "ES")]
                prF = [p for p in pr if "F" in p]
                if prF:
                    o["probe_F_ED_ES"] = [float(np.mean([p["F"]["test"][k]["mean"] for p in prF])) for k in ("ED", "ES")]
                o["probe_window_centre_ED_ES"] = [pr[0]["Z"]["window_centre_reference"][k]["mean"] for k in ("ED", "ES")]
            o["full_seeds"] = len(F)
        out["models"][m] = o
    err = {m: np.mean([np.abs(E[m][s] - y0) for s in seeds_ok], 0) for m in CFG}
    for b in ("bigru", "mamba"):
        d = err["sync"] - err[b]
        x = paired(d)
        x["ci90"] = ci90(d)
        x["tost_0.10"] = bool(x["ci90"][0] > -0.10 and x["ci90"][1] < 0.10)
        out["paired"][f"sync_minus_{b}"] = x
    g = out["paired"]["sync_minus_bigru"]
    out["wording_vs_bigru"] = label(g["dMAE"], *g["ci95"])
    path = config.RESULTS / "test_final.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"TEST (declared second look), seeds {seeds_ok}, n {out['n']}")
    for m, o in out["models"].items():
        print(f"  {m:5s} MAE {o['MAE']:.3f} (sd {o['MAE_sd']}) RMSE {o['RMSE']:.3f} R2 {o['R2']:.3f} "
              f"shuffled MAE {o.get('shuffled_MAE')} probe Z {o.get('probe_Z_ED_ES')}")
    for k, x in out["paired"].items():
        print(f"  {k}: {x['dMAE']:+.4f} 95% [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] p {x['p']:.4f} "
              f"90% {x['ci90']} TOST {x['tost_0.10']}")
    print("  wording vs BiGRU:", out["wording_vs_bigru"])
    print("wrote", path)


if __name__ == "__main__":
    main()
