"""Paper figures for the A23/A24 TEST look (no video IDs, no labels, no per-video predictions shown).
1. PCA loops: Z_t of seed 0 of the final sync and the tuned BiGRU on the same 4 TEST clips (the clips with the most real
   frames, first clip per video), projected to 2D per clip; colour = frame index, ED/ES marked. No ID or EF printed.
2. Bland-Altman as a density (hexbin counts) of the seed-averaged predictions, sync and BiGRU, with bias and 95% limits.
Writes E:/echo_project/paper_ieee/figs/fig_pca_test.pdf and fig_ba_test.pdf. Run after the TEST readings."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from cardiac import metrics as M  # noqa: E402
from evaluate import load_model, run_pass  # noqa: E402
from test_final import CFG, preds, run  # noqa: E402

OUT = Path("E:/echo_project/paper_ieee/figs")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8})
LAB = {"sync": "Sync (proposed)", "bigru": "BiGRU (baseline)"}


def pca_fig():
    dev = torch.device("cuda")
    R, order = {}, None
    for m in ("sync", "bigru"):
        model, a, _ = load_model(run(m, 0), dev, None, "last")
        r = run_pass(model, a, dev, "TEST", 32, "multi", 1, keep_Z=True, workers=2)
        if order is None:
            first = np.where(r["clip"] == 0)[0]
            order = first[np.argsort(-r["valid"][first].sum(1), kind="stable")][:4]
        R[m] = r
        del model
        torch.cuda.empty_cache()
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.6))
    for row, m in enumerate(("sync", "bigru")):
        r = R[m]
        for col, i in enumerate(order):
            ax = axes[row, col]
            v = r["valid"][i]
            z = r["Z"][i][v].astype(np.float64)
            fi = r["frame_idx"][i][v]
            c, ev = M.pca_2d(z)
            ax.plot(c[:, 0], c[:, 1], "-", color="0.75", lw=0.7, zorder=1)
            sc = ax.scatter(c[:, 0], c[:, 1], c=fi - fi.min(), cmap="viridis", s=7, zorder=2)
            for tf, mk in ((r["ed"][i], "s"), (r["es"][i], "^")):
                if tf >= 0:
                    j = np.argmin(np.abs(fi - tf))
                    if abs(fi[j] - tf) <= r["stride"][i]:
                        ax.scatter(c[j, 0], c[j, 1], marker=mk, s=40, facecolor="none", edgecolor="red", zorder=3)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"clip {col + 1}, PC var {ev[0]:.2f}+{ev[1]:.2f}", fontsize=7)
            if col == 0:
                ax.set_ylabel(LAB[m], fontsize=8)
    cb = fig.colorbar(sc, ax=axes, shrink=0.7, pad=0.02)
    cb.set_label("frame within clip", fontsize=7)
    axes[0, 0].scatter([], [], marker="s", facecolor="none", edgecolor="red", label="ED")
    axes[0, 0].scatter([], [], marker="^", facecolor="none", edgecolor="red", label="ES")
    fig.legend(loc="lower right", fontsize=7, frameon=False)
    fig.savefig(OUT / "fig_pca_test.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_pca_test.png", dpi=200, bbox_inches="tight")


def ba_fig():
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True)
    for ax, m in zip(axes, ("sync", "bigru")):
        P = []
        for s in range(10):
            try:
                _, p, y = preds(run(m, s))
                P.append(p)
            except FileNotFoundError:
                pass
        p = np.mean(P, 0)
        mean, diff = (p + y) / 2, p - y
        b, sd = diff.mean(), diff.std(ddof=1)
        hb = ax.hexbin(mean, diff, gridsize=30, cmap="Blues", mincnt=1)
        for v, ls in ((b, "-"), (b - 1.96 * sd, "--"), (b + 1.96 * sd, "--")):
            ax.axhline(v, color="k", ls=ls, lw=0.8)
        ax.set_title(f"{LAB[m]}: bias {b:+.2f}, limits [{b - 1.96 * sd:+.1f}, {b + 1.96 * sd:+.1f}]", fontsize=8)
        ax.set_xlabel("mean of predicted and labelled EF (%)")
        fig.colorbar(hb, ax=ax, label="videos per cell")
    axes[0].set_ylabel("predicted $-$ labelled EF")
    fig.tight_layout()
    fig.savefig(OUT / "fig_ba_test.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_ba_test.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    ba_fig()
    pca_fig()
    print("ok")
