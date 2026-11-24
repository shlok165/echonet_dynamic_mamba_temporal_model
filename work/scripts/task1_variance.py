"""Task 1: variance reduction of the paired VAL comparison without retraining.

(a) Evaluation clips: the same 9 lineup checkpoints (best.pt) evaluated with 4, 16 and 32 clips per video at T=32
    (tags "" = the original 4-clip file, c16, c32).
(b) Covariate adjustment (CUPED): d_adj = d - theta (x - mean x), theta = cov(d, x) / var(x), with a model-independent
    per-video covariate x; theta is re-estimated in every bootstrap resample, and the full-sample point estimate is
    unchanged (mean of x - mean x is 0). Covariates (pre-specified in analysis_plan.md): the identity model's per-video
    absolute error (pe3_identity_ema, seeds 0-2 averaged, 4 clips; a different input, so independent of the compared
    models) and the label EF. Joint adjustment on both is reported as exploratory.
Writes only aggregates: results/task1_val.json.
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
B = 10000


def per_video(run, tag=""):
    z = np.load(config.RESULTS / run / f"val_preds_T32{('_' + tag) if tag else ''}.npz", allow_pickle=True)
    V = len(z["names"])
    s, c = np.zeros(V), np.zeros(V)
    np.add.at(s, z["vid"], z["pred"])
    np.add.at(c, z["vid"], 1)
    y = np.zeros(V)
    y[z["vid"]] = z["ef"]
    return z["names"], s / c, y


def errors(base, tag):
    out = []
    for s in SEEDS:
        names, p, y = per_video(f"{base}_s{s}", tag)
        out.append(np.abs(p - y))
    return names, np.mean(out, 0), y


def boot(d, X=None):
    """Mean of d with bootstrap SE / 95% CI / two-sided p; X (n, k) covariates for the CUPED adjustment."""
    n = len(d)
    idx = np.random.default_rng(0).integers(0, n, size=(B, n))
    if X is None:
        b = d[idx].mean(1)
        est = d.mean()
    else:
        Xc = X - X.mean(0)
        th = np.linalg.lstsq(Xc, d - d.mean(), rcond=None)[0]
        est = float((d - Xc @ th).mean())           # = d.mean()
        b = np.empty(B)
        for i in range(B):
            di, xi = d[idx[i]], X[idx[i]]
            xc = xi - xi.mean(0)
            t = np.linalg.lstsq(xc, di - di.mean(), rcond=None)[0]
            b[i] = di.mean() - (xi.mean(0) - X.mean(0)) @ t
    lo, hi = np.percentile(b, [2.5, 97.5])
    lo90, hi90 = np.percentile(b, [5, 95])
    p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
    return dict(dMAE=float(est), se=float(b.std(ddof=1)), ci95=[float(lo), float(hi)], ci90=[float(lo90), float(hi90)],
                p=float(p))


def main():
    names0, ident, y0 = errors("pe3_identity_ema", "")
    cov = {"identity_err": ident[:, None], "label_EF": y0[:, None], "both (exploratory)": np.stack([ident, y0], 1)}
    out = {"note": __doc__, "settings": {}}
    for tag, label in (("", "4 clips"), ("c16", "16 clips"), ("c32", "32 clips")):
        e, mae = {}, {}
        for m, base in MODELS.items():
            names, e[m], y = errors(base, tag)
            assert (names == names0).all() and np.allclose(y, y0)
            mae[m] = float(e[m].mean())
        res = {"seed_avg_MAE": mae}
        for b in ("bigru", "mamba"):
            d = e["sync"] - e[b]
            r = {"plain": boot(d)}
            for k, X in cov.items():
                r[f"cuped_{k}"] = boot(d, X)
                r[f"corr_{k}"] = [float(np.corrcoef(d, X[:, j])[0, 1]) for j in range(X.shape[1])]
            res[f"sync_vs_{b}"] = r
        out["settings"][label] = res
    path = config.RESULTS / "task1_val.json"
    path.write_text(json.dumps(out, indent=1))
    base_se = {b: out["settings"]["4 clips"][f"sync_vs_{b}"]["plain"]["se"] for b in ("bigru", "mamba")}
    for label, res in out["settings"].items():
        print(f"\n{label}: seed-averaged MAE " + ", ".join(f"{m} {v:.3f}" for m, v in res["seed_avg_MAE"].items()))
        for b in ("bigru", "mamba"):
            for k, r in res[f"sync_vs_{b}"].items():
                if k.startswith("corr"):
                    continue
                print(f"  sync-{b:5s} {k:28s} d {r['dMAE']:+.4f}  SE {r['se']:.4f} ({100 * (r['se'] / base_se[b] - 1):+.1f}%)"
                      f"  95% CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]  90% CI [{r['ci90'][0]:+.3f}, {r['ci90'][1]:+.3f}]"
                      f"  p {r['p']:.3f}")
            print(f"  corr(d, covariates): " + ", ".join(f"{k} {v}" for k, v in res[f"sync_vs_{b}"].items() if k.startswith("corr")))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
