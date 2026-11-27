"""A22 item 1: test of A17's committed prediction P1 for masked feature pretraining. Written before any run below.

Design (A17 items 2, 4 and 5, unchanged): 5-fold CV inside TRAIN (fold seed 0), 10% inner selection set carved from
each fold's training folds (--inner-frac 0.1), 40-epoch cosine, R-recipe otherwise unchanged (multi-rate input,
Huber 0.25, AdamW 1e-3, wd 1e-4, EMA 0.999, batch 16), seeds 0 and 1 per fold, VAL never loaded (--no-val).
  scratch: pe3xd24x1_sync_fx_l3s32_cv40i_f<fold>_s<seed>
  mfm    : pe3xd24x1_sync_fx_l3s32_mfm_cv40i_f<fold>_s<seed>, block pretrained by scripts/pretrain_mfm.py on exactly
           that run's training set (training folds minus the inner set; run mfmi_..._f<fold>_s<seed>).
Each run is read twice on its held-out fold: best_inner.pt (tag inner_c4) and the end-of-schedule EMA weights
(tag last_c4), 4 clips, T 32.
Swing S(arm) = held-out MAE(last) - held-out MAE(inner-selected), with each per-video prediction averaged over the
seeds (per fold, the seeds present in both arms). dS = S(mfm) - S(scratch), paired per video; bootstrap over videos
(10,000, seed 0), 95% CI.
P1 (A17): S(mfm) < S(scratch), i.e. the 95% CI of dS lies below 0. Labels (A17, fixed 2026-11-26):
  closes the gap  : P1 holds and the 95% CI of S(mfm) includes 0
  reduces the gap : P1 holds and that CI stays above 0
  no effect       : the dS CI includes 0
  worse           : the dS CI lies above 0
  untestable      : S(scratch)'s own 95% CI includes 0 (no decay to close) - takes precedence over the labels above
P2 (reported whatever P1 shows): MAE(mfm) - MAE(scratch) at end of schedule and at the inner-selected epoch.
Pretraining diagnostic: final loss / clip-mean reference (ratio < 1 = used temporal context).
--part identity (A17 diagnostic, risk 1; run after the other items): identity head, seed 0 per fold, same design;
reports S(identity) and, for comparison on the same seed, S(scratch, seed 0). Descriptive.
Run each part once with --final. Writes aggregates only -> results/mfm_p1.json / results/mfm_p1_identity.json.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402
from scripts.cv_r20 import FOLDS, boot  # noqa: E402

MR = "pe3xd24x1"
ARMS = {"scratch": f"{MR}_sync_fx_l3s32_cv40i", "mfm": f"{MR}_sync_fx_l3s32_mfm_cv40i"}
IDENT = f"{MR}_identity_cv40i"
TAGS = ("inner_c4", "last_c4")


def load(results, run, tag):
    z = np.load(Path(results) / run / f"cvheld_preds_T32_{tag}.npz", allow_pickle=True)
    V = len(z["names"])
    s, c, y = np.zeros(V), np.zeros(V), np.zeros(V)
    np.add.at(s, z["vid"], z["pred"])
    np.add.at(c, z["vid"], 1)
    y[z["vid"]] = z["ef"]
    assert (c == 4).all(), (run, tag)
    return np.asarray(z["names"]).astype(str), s / c, y


def get(results, stem, seeds):
    """{fold: {seed: {tag: (names, pred, y)}}} for runs with both readings."""
    g = {f: {} for f in FOLDS}
    for f in FOLDS:
        for s in seeds:
            try:
                g[f][s] = {t: load(results, f"{stem}_f{f}_s{s}", t) for t in TAGS}
            except FileNotFoundError:
                pass
    return g


def assemble(arms, folds_seeds):
    """Seed-averaged predictions per arm and tag over the given {fold: seeds}; returns errors and y."""
    err, Y = {}, None
    for a, g in arms.items():
        for t in TAGS:
            N, P, YY = [], [], []
            for f, ss in folds_seeds.items():
                names, _, y = g[f][ss[0]][t]
                for s in ss:
                    assert (g[f][s][t][0] == names).all()
                N.append(names)
                P.append(np.mean([g[f][s][t][1] for s in ss], 0))
                YY.append(y)
            n, p, y = np.concatenate(N), np.concatenate(P), np.concatenate(YY)
            o = np.argsort(n)
            err[a, t] = np.abs(p[o] - y[o])
            Y = y[o] if Y is None else Y
            assert np.allclose(Y, y[o])
    return err


def swing(err, a):
    return err[a, "last_c4"] - err[a, "inner_c4"]


def label(dS, S_mfm, S_scr):
    if S_scr["ci95"][0] <= 0 <= S_scr["ci95"][1]:
        return "untestable (S(scratch) 95% CI includes 0: no decay to close)"
    lo, hi = dS["ci95"]
    if hi < 0:
        return "closes the gap" if S_mfm["ci95"][0] <= 0 <= S_mfm["ci95"][1] else "reduces the gap"
    return "worse" if lo > 0 else "no effect"


def epochs(stem, f, s):
    p = Path(config.RUNS) / f"{stem}_f{f}_s{s}" / "log.jsonl"
    if not p.exists():
        return None
    L = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    m = [r["inner_MAE"] for r in L if "inner_MAE" in r]
    return {"epochs": len(L), "best_inner_epoch_1idx": int(np.argmin(m)) + 1 if m else None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--part", default="p1", choices=["p1", "identity"])
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args(argv)
    if not args.final:
        sys.exit("refusing: run once per part, after its runs (analysis_plan A22 item 1). Pass --final then.")
    results = Path(args.results_dir or config.RESULTS)
    out = {"note": __doc__, "generated": datetime.now().strftime("%Y-%m-%d %H:%M")}
    if args.part == "p1":
        arms = {a: get(results, stem, (0, 1)) for a, stem in ARMS.items()}
        fs = {f: sorted(set(arms["mfm"][f]) & set(arms["scratch"][f])) for f in FOLDS}
        fs = {f: ss for f, ss in fs.items() if ss}
        if not fs:
            sys.exit("no fold has both arms")
        err = assemble(arms, fs)
        S = {a: boot(swing(err, a)) for a in ARMS}
        dS = boot(swing(err, "mfm") - swing(err, "scratch"))
        out.update(folds_seeds=fs, n=int(len(err["mfm", "last_c4"])),
                   MAE={f"{a}_{t}": float(err[a, t].mean()) for a in ARMS for t in TAGS},
                   S=S, dS=dS, label=label(dS, S["mfm"], S["scratch"]),
                   P2={t: boot(err["mfm", t] - err["scratch", t]) for t in TAGS},
                   epochs={a: {f"f{f}_s{s}": epochs(stem, f, s) for f in FOLDS for s in (0, 1)} for a, stem in ARMS.items()},
                   pretraining_ratio={})
        for f in FOLDS:
            for s in (0, 1):
                lg = Path(config.RUNS) / f"mfmi_{MR}_sync_fx_l3s32_cv40i_f{f}_s{s}" / "log.jsonl"
                if lg.exists():
                    L = [json.loads(x) for x in lg.read_text().splitlines() if x.strip()]
                    out["pretraining_ratio"][f"f{f}_s{s}"] = L[-1]["ratio"] if L else None
        path = results / "mfm_p1.json"
        print(f"A22 item 1 (A17 P1): n {out['n']}, folds/seeds {fs}")
        for a in ARMS:
            print(f"  {a:7s} MAE inner {out['MAE'][a + '_inner_c4']:.4f}  last {out['MAE'][a + '_last_c4']:.4f}  "
                  f"S {S[a]['dMAE']:+.4f} [{S[a]['ci95'][0]:+.4f}, {S[a]['ci95'][1]:+.4f}]")
        print(f"  dS = S(mfm) - S(scratch) {dS['dMAE']:+.4f} [{dS['ci95'][0]:+.4f}, {dS['ci95'][1]:+.4f}] p {dS['p']:.4f}"
              f" -> {out['label']}")
        for t in TAGS:
            x = out["P2"][t]
            print(f"  P2 mfm - scratch at {t}: {x['dMAE']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]")
        r = [v for v in out["pretraining_ratio"].values() if v is not None]
        print(f"  pretraining ratio: {min(r):.3f}-{max(r):.3f} over {len(r)} runs" if r else "  pretraining ratio: none")
    else:
        idn = get(results, IDENT, (0,))
        scr = get(results, ARMS["scratch"], (0,))
        fs = {f: [0] for f in FOLDS if 0 in idn[f] and 0 in scr[f]}
        if not fs:
            sys.exit("no fold has identity and scratch seed 0")
        err = assemble({"identity": idn, "scratch": scr}, fs)
        out.update(folds=sorted(fs), n=int(len(err["identity", "last_c4"])),
                   MAE={f"{a}_{t}": float(err[a, t].mean()) for a in ("identity", "scratch") for t in TAGS},
                   S_identity=boot(swing(err, "identity")), S_scratch_seed0=boot(swing(err, "scratch")),
                   epochs={f"f{f}": epochs(IDENT, f, 0) for f in FOLDS})
        path = results / "mfm_p1_identity.json"
        for k in ("S_identity", "S_scratch_seed0"):
            x = out[k]
            print(f"  {k}: {x['dMAE']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]")
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
