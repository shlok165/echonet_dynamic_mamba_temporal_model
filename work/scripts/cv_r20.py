"""Cross-validation inside TRAIN under R20-last (analysis_plan.md A18). Written and committed before any CV run exists.

5 folds over the 7465 TRAIN videos (cardiac.dataset.cv_folds: seeded permutation of the sorted video IDs, fold seed 0;
1493 videos per fold). Runs <MR>_<cfg>_cv20_f<fold>_s<seed>, seeds 0 and 1, each trained on the other four folds
(5972 videos) with the R20-last recipe (20-epoch cosine, end-of-schedule EMA weights; no epoch is selected, no inner
split, no VAL pass) and evaluated once on its held-out fold (evaluate.py --split CVHELD --ckpt last, 4 clips, T 32).
VAL and TEST are not used.

Out-of-fold vector: per fold and model, the per-video mean over 4 clips of each seed's prediction, averaged over the
seeds of that fold; the folds are concatenated, so every TRAIN video is predicted by models that never saw it.
Primary endpoint: paired dMAE sync - tuned BiGRU over all out-of-fold videos (|error| of the seed-averaged prediction),
bootstrap over videos (10,000 resamples, seed 0), 95% CI and two-sided p. Secondary: sync - tuned Mamba with its
90% CI and TOST at +-0.10. Descriptive: MAE per model, per fold, single seeds.

Fold models train on 5972 videos (80% of TRAIN), so CV MAE is not comparable with MAE on the official VAL or TEST
split: this measures the difference between architectures, not a leaderboard number.

Missing runs (a run that failed its one retry): a fold-model with one seed left uses that seed; a fold in which any of
the three models has no seed at all is dropped for all models, and n is reported. Run ONCE with --final, after every
run has finished or failed twice; without --final it refuses. Writes aggregates only -> results/cv_r20.json.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402

MR, TAG, RUN_TAG = "pe3xd24x1", "last_c4", "cv20"
CFG = {"sync": "sync_fx_l3s32", "bigru": "bigru_drop1", "mamba": "mamba_ind2"}
PARAMS = {"sync": 2287090, "bigru": 1742593, "mamba": 1729025}
FOLDS, SEEDS, B, MARGIN, N_TRAIN = range(5), (0, 1), 10000, 0.10, 7465


def load(results, run):
    z = np.load(Path(results) / run / f"cvheld_preds_T32_{TAG}.npz", allow_pickle=True)
    V = len(z["names"])
    s, c, y = np.zeros(V), np.zeros(V), np.zeros(V)
    np.add.at(s, z["vid"], z["pred"])
    np.add.at(c, z["vid"], 1)
    y[z["vid"]] = z["ef"]
    assert (c == 4).all(), (run, np.unique(c))
    return np.asarray(z["names"]).astype(str), s / c, y


def boot(d):
    idx = np.random.default_rng(0).integers(0, len(d), size=(B, len(d)))
    b = d[idx].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    lo90, hi90 = np.percentile(b, [5, 95])
    return dict(dMAE=float(d.mean()), se=float(b.std(ddof=1)), ci95=[float(lo), float(hi)], ci90=[float(lo90), float(hi90)],
                p=float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))),
                tost_0_10=bool(lo90 > -MARGIN and hi90 < MARGIN), n=int(len(d)))


def wording(x):
    """A18 item 6, fixed before any CV run: thresholds of the earlier branch rule (entry 3), applied to the CV gap."""
    g, lo, hi = x["dMAE"], x["ci95"][0], x["ci95"][1]
    if g <= -0.05 and hi < 0:
        return "R1 replicates: sync ahead of tuned BiGRU out of fold (gap <= -0.05, 95% CI below 0)"
    if g <= -0.05:
        return "R2 inconclusive: gap <= -0.05 but the 95% CI includes 0"
    if hi < 0:
        return "R3 collapses (headline): gap above -0.05; a smaller advantage remains (95% CI below 0)"
    if lo > 0:
        return "R3 collapses (headline): reversed, sync behind tuned BiGRU (95% CI above 0)"
    return "R3 collapses (headline): gap above -0.05, no detectable difference (95% CI includes 0)"


def collect(results):
    """{model: {fold: {seed: (names, pred, y)}}} for the runs that have held-out predictions."""
    got, missing = {m: {f: {} for f in FOLDS} for m in CFG}, []
    for m in CFG:
        for f in FOLDS:
            for s in SEEDS:
                run = f"{MR}_{CFG[m]}_{RUN_TAG}_f{f}_s{s}"
                try:
                    got[m][f][s] = load(results, run)
                except FileNotFoundError:
                    missing.append(run)
    return got, missing


def oof(got, folds, seeds=None):
    """Seed-averaged out-of-fold predictions, sorted by video name; seeds=None: all seeds present in each fold."""
    out = {}
    for m in CFG:
        N, P, Y = [], [], []
        for f in folds:
            ss = [s for s in (seeds or SEEDS) if s in got[m][f]]
            names, _, y = got[m][f][ss[0]]
            for s in ss:
                assert (got[m][f][s][0] == names).all() and np.allclose(got[m][f][s][2], y)
            N.append(names)
            P.append(np.mean([got[m][f][s][1] for s in ss], 0))
            Y.append(y)
        n, p, y = np.concatenate(N), np.concatenate(P), np.concatenate(Y)
        assert len(n) == len(set(n)), "a video is predicted by two folds"
        o = np.argsort(n)
        out[m] = (n[o], p[o], y[o])
    names = out["sync"][0]
    for m in CFG:
        assert (out[m][0] == names).all() and np.allclose(out[m][2], out["sync"][2])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="every CV run has finished or failed twice")
    ap.add_argument("--results-dir", default=None, help="default: config.RESULTS (tests use a scratch folder)")
    args = ap.parse_args(argv)
    if not args.final:
        sys.exit("refusing: this analysis is run once, after all CV runs (analysis_plan A18). Pass --final then.")
    results = Path(args.results_dir or config.RESULTS)
    got, missing = collect(results)
    folds = [f for f in FOLDS if all(got[m][f] for m in CFG)]
    seeds_used = {m: {f: sorted(got[m][f]) for f in folds} for m in CFG}
    oo = oof(got, folds)
    names, y = oo["sync"][0], oo["sync"][2]
    err = {m: np.abs(oo[m][1] - y) for m in CFG}
    out = {"note": __doc__, "generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "n": int(len(names)),
           "n_train_videos": N_TRAIN, "folds_used": folds, "missing_runs": missing, "seeds_used": seeds_used,
           "params": PARAMS, "train_videos_per_fold_model": int(round(N_TRAIN * 4 / 5)) if len(folds) == 5 else None,
           "MAE": {m: float(e.mean()) for m, e in err.items()},
           "RMSE": {m: float(np.sqrt(((oo[m][1] - y) ** 2).mean())) for m in CFG},
           "bias": {m: float((oo[m][1] - y).mean()) for m in CFG},
           "sync_minus_bigru": boot(err["sync"] - err["bigru"]),
           "sync_minus_mamba": boot(err["sync"] - err["mamba"])}
    out["wording_primary"] = wording(out["sync_minus_bigru"])
    # descriptive: per fold (seed-averaged) and single seeds (OOF per seed, folds where every model has that seed)
    per_fold = {}
    for f in folds:
        o1 = oof(got, [f])
        e1 = {m: np.abs(o1[m][1] - o1[m][2]) for m in CFG}
        per_fold[f] = {"n": int(len(o1["sync"][0])), **{f"MAE_{m}": float(e1[m].mean()) for m in CFG},
                       "sync_minus_bigru": float((e1["sync"] - e1["bigru"]).mean()),
                       "sync_minus_mamba": float((e1["sync"] - e1["mamba"]).mean())}
    out["per_fold"] = per_fold
    single = {}
    for s in SEEDS:
        fs = [f for f in folds if all(s in got[m][f] for m in CFG)]
        if not fs:
            continue
        o1 = oof(got, fs, seeds=(s,))
        e1 = {m: np.abs(o1[m][1] - o1[m][2]) for m in CFG}
        single[s] = {"folds": fs, "n": int(len(o1["sync"][0])), **{f"MAE_{m}": float(e1[m].mean()) for m in CFG},
                     "sync_minus_bigru": boot(e1["sync"] - e1["bigru"]), "sync_minus_mamba": boot(e1["sync"] - e1["mamba"])}
    out["single_seed"] = single
    path = results / "cv_r20.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"n = {out['n']} out-of-fold TRAIN videos, folds {folds}, missing runs: {missing or 'none'}")
    print("MAE " + "  ".join(f"{m} {v:.4f}" for m, v in out["MAE"].items()))
    for b in ("bigru", "mamba"):
        x = out[f"sync_minus_{b}"]
        print(f"sync - {b:5s} {x['dMAE']:+.4f} 95% [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] p {x['p']:.4f} "
              f"SE {x['se']:.4f} | 90% [{x['ci90'][0]:+.4f}, {x['ci90'][1]:+.4f}] TOST(0.10) {x['tost_0_10']}")
    print("wording (primary):", out["wording_primary"])
    print("per fold sync - bigru: " + " / ".join(f"{per_fold[f]['sync_minus_bigru']:+.3f}" for f in folds))
    print("wrote", path)


if __name__ == "__main__":
    main()
