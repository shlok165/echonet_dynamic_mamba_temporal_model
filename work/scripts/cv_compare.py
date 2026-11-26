"""Task 2 (analysis_plan A1, A7): paired 5-fold CV inside TRAIN, out-of-fold predictions, n = 7465 videos.

Runs  <MR>_<cfg>_cv_f<fold>_s<seed> (2 seeds per fold), each evaluated on its held-out fold (evaluate.py --split CVHELD,
4 clips, T = 32) for three weight sets: "inner" (epoch with the lowest inner-split MAE, primary), "last" (end of the
schedule; for a cyclic schedule the mean of the 3 cycle-end snapshot predictions) and "val" (best.pt, VAL-selected).
Per fold the two seeds' per-video mean predictions are averaged first, then the folds are concatenated (every TRAIN
video is predicted exactly once, by models that never saw it). Endpoints: MAE per model and the paired difference
sync - BiGRU and sync - Mamba of |error| (paired bootstrap over videos, 10,000 resamples, seed 0; 95% CI and two-sided p;
90% CI for TOST with margin 0.10). The primary weight set is "inner"; "last" and "val" are secondary and are not used to
reselect anything. Also reports single-seed results, per-fold MAE, and how the weight sets differ on the held-out folds.
CV MAE is not comparable with official-split MAE (models train on ~80% of TRAIN, minus the inner 10%).
Writes aggregates only -> results/cv_task2.json. Usage: cv_compare.py [--tag cv] (tag "cv40" = the shared-40-epoch runs)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402
from cardiac.dataset import EchoClips, cv_folds  # noqa: E402

MR = "pe3xd24x1"
CFG = {"sync": "sync_novol_fixed", "bigru": "bigru_drop1", "mamba": "mamba_ind2"}
FOLDS, SEEDS, B = range(5), (0, 1), 10000


def load(run, tag):
    z = np.load(config.RESULTS / run / f"cvheld_preds_T32_{tag}.npz", allow_pickle=True)
    V = len(z["names"])
    s, c, y = np.zeros(V), np.zeros(V), np.zeros(V)
    np.add.at(s, z["vid"], z["pred"])
    np.add.at(c, z["vid"], 1)
    y[z["vid"]] = z["ef"]
    assert (c == 4).all(), (run, tag, np.unique(c))
    return np.asarray(z["names"]).astype(str), s / c, y


def tags_of(model, w, cycles):
    if w == "last" and cycles > 1:
        return [f"snap{k}_c4" for k in range(cycles)]
    return [f"{w}_c4"] if w != "val" else ["val_c4"]


def boot(d):
    idx = np.random.default_rng(0).integers(0, len(d), size=(B, len(d)))
    b = d[idx].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    lo90, hi90 = np.percentile(b, [5, 95])
    return dict(dMAE=float(d.mean()), se=float(b.std(ddof=1)), ci95=[float(lo), float(hi)], ci90=[float(lo90), float(hi90)],
                p=float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))),
                tost_0_10=bool(lo90 > -0.10 and hi90 < 0.10), n=int(len(d)))


def oof(model, w, cycles, seeds, run_tag):
    """Out-of-fold prediction, truth and names; per fold the given seeds' predictions are averaged first."""
    N, P, Y = [], [], []
    for f in FOLDS:
        per_seed, names, y = [], None, None
        for s in seeds:
            run = f"{MR}_{CFG[model]}_{run_tag[model]}_f{f}_s{s}"
            ps = []
            for t in tags_of(model, w, cycles[model]):
                n, p, yy = load(run, t)
                if names is None:
                    names, y = n, yy
                assert (n == names).all() and np.allclose(yy, y)
                ps.append(p)
            per_seed.append(np.mean(ps, 0))
        N.append(names)
        P.append(np.mean(per_seed, 0))
        Y.append(y)
    n, p, y = np.concatenate(N), np.concatenate(P), np.concatenate(Y)
    assert len(n) == len(set(n)) == 7465, (len(n), len(set(n)))
    o = np.argsort(n)
    return n[o], p[o], y[o]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="cv")
    args = ap.parse_args()
    grid = json.load(open(config.RESULTS / "schedule_grid_val.json"))["chosen"]
    if args.tag == "cv":                  # primary: every model with its own chosen schedule
        cycles = {m: grid[m]["cycles"] for m in CFG}
        run_tag = {m: "cv" for m in CFG}
    else:                                 # secondary: 40-epoch cosine for every model (a model whose chosen cell is
        cycles = {m: 1 for m in CFG}      # C40 uses its primary runs, the others their _cv40 runs)
        run_tag = {m: "cv" if grid[m]["cell"] == "C40" else "cv40" for m in CFG}
    out = {"note": __doc__, "tag": args.tag, "run_tag": run_tag, "cycles": cycles, "chosen_cells": {m: grid[m]["cell"] for m in CFG},
           "weight_sets": {}}
    for w in ("inner", "last", "val"):
        try:
            oo = {m: oof(m, w, cycles, SEEDS, run_tag) for m in CFG}
        except FileNotFoundError as e:
            print(f"{w:6s} incomplete: {Path(e.filename).parent.name} / {Path(e.filename).name}")
            continue
        names = oo["sync"][0]
        for m in CFG:
            assert (oo[m][0] == names).all()
        err = {m: np.abs(oo[m][1] - oo[m][2]) for m in CFG}
        r = {"MAE": {m: float(e.mean()) for m, e in err.items()},
             "bias": {m: float((oo[m][1] - oo[m][2]).mean()) for m in CFG},
             "sync_vs_bigru": boot(err["sync"] - err["bigru"]), "sync_vs_mamba": boot(err["sync"] - err["mamba"])}
        # single seeds (secondary): paired by seed, same fold assignments, OOF per seed
        single = {}
        for s in SEEDS:
            e = {m: np.abs(oof(m, w, cycles, (s,), run_tag)[1] - oo[m][2]) for m in CFG}
            single[s] = {m: float(e[m].mean()) for m in CFG}
            single[s].update(sync_vs_bigru=boot(e["sync"] - e["bigru"]), sync_vs_mamba=boot(e["sync"] - e["mamba"]))
        r["single_seed"] = single
        # per-fold MAE of the seed-averaged predictions (same video partition for every model)
        fl = EchoClips("TRAIN")
        fold_of = dict(zip(fl.names, cv_folds(fl.names, 5, 0)))
        fold_idx = np.array([fold_of[n] for n in names])
        r["per_fold_MAE"] = {m: [float(err[m][fold_idx == f].mean()) for f in FOLDS] for m in CFG}
        out["weight_sets"][w] = r
        print(f"{w:6s} MAE " + " ".join(f"{m} {v:.4f}" for m, v in r["MAE"].items()))
        for b in ("bigru", "mamba"):
            x = r[f"sync_vs_{b}"]
            print(f"       sync-{b:5s} {x['dMAE']:+.4f} SE {x['se']:.4f} 95% [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] "
                  f"p {x['p']:.4f} 90% [{x['ci90'][0]:+.4f}, {x['ci90'][1]:+.4f}] TOST(0.10) {x['tost_0_10']}")
            print("       single seeds: " + " | ".join(f"s{s} {single[s][f'sync_vs_{b}']['dMAE']:+.4f} p {single[s][f'sync_vs_{b}']['p']:.3f}"
                                                       for s in SEEDS))
        print("       per-fold MAE: " + "  ".join(f"{m} " + "/".join(f"{x:.3f}" for x in r["per_fold_MAE"][m]) for m in CFG))
    # how much each weight set costs or gains on the held-out folds, per model (no test is run on these)
    if len(out["weight_sets"]) == 3:
        print("held-out MAE by weight set: " + "  ".join(
            f"{m}: inner {out['weight_sets']['inner']['MAE'][m]:.4f} val {out['weight_sets']['val']['MAE'][m]:.4f} "
            f"last {out['weight_sets']['last']['MAE'][m]:.4f}" for m in CFG))
    path = config.RESULTS / f"cv_task2{'' if args.tag == 'cv' else '_' + args.tag}.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
