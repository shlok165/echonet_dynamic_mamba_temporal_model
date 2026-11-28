"""Figures for the presentation (aggregates, plus the user-approved example video of A27/A28).
1. fig_ef_concept: real ED and ES frame of the approved example video, with the EF definition.
2. fig_dataset: EchoNet-Dynamic split sizes and the EF label distribution of TRAIN (histogram, aggregate).
3. fig_results_bars: official TEST MAE (mean over 10 seeds, error bar = SD over seeds) and out-of-fold CV MAE.
Writes to E:/echo_project/slides_ieee/figs/."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cardiac import config  # noqa: E402

OUT = Path("E:/echo_project/slides_ieee/figs")
COL = {"sync": "#2a6fdb", "bigru": "#e8743b", "mamba": "#1a9e77"}
NAME = {"sync": "Sync\n(proposed)", "bigru": "BiGRU\n(baseline)", "mamba": "BiMamba\n(intermediate)"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def ef_concept():
    import torch
    from evaluate import load_model, make_clips
    from pixel_saliency_preview import RUN, frames_224
    model, a, _ = load_model(RUN, torch.device("cpu"), None, "last")
    ds = make_clips(a, "VAL", T=32, stride=a["stride"], pad=a["pad"], mode="multi", n_clips=1, frame_order="normal")
    for idx in range(len(ds)):
        b = ds[idx]
        fi, val = np.asarray(b["frame_idx"]), np.asarray(b["valid"]).astype(bool)
        ok = []
        for tf in (int(b["ed"]), int(b["es"])):
            j = int(np.argmin(np.abs(fi - tf)))
            ok.append(tf >= 0 and abs(fi[j] - tf) <= int(b["stride"]) and val[j])
        if all(ok):
            break
    fr = frames_224(ds.names[int(b["vid"])])
    ed, es = int(b["ed"]), int(b["es"])
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.4))
    for ax, (t, lab) in zip(axes, ((ed, "End-diastole (ED)\nventricle full: EDV"), (es, "End-systole (ES)\nventricle squeezed: ESV"))):
        ax.imshow(fr[t]); ax.set_title(lab, fontsize=12); ax.axis("off")
    fig.text(0.5, 0.02, "Real EchoNet-Dynamic frames (one validation video)", ha="center", fontsize=9, style="italic")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "fig_ef_concept.pdf", bbox_inches="tight"); plt.close(fig)


def dataset():
    fl = pd.read_csv(config.FILELIST)
    split = fl["Split"].str.upper().value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1, 1.7]})
    ax = axes[0]
    names = ["TRAIN", "VAL", "TEST"]
    vals = [int(split.get(n, 0)) for n in names]
    bars = ax.bar(names, vals, color=["#7f8c8d", "#95a5a6", "#2c3e50"], width=0.6)
    for bb, v in zip(bars, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 100, f"{v:,}", ha="center", fontsize=11)
    ax.set_ylabel("videos"); ax.set_title("Official split (10,030 videos)", fontsize=12)
    ax.set_ylim(0, max(vals) * 1.15)
    ax = axes[1]
    ef = fl.loc[fl["Split"].str.upper() == "TRAIN", "EF"].to_numpy()
    for lo, hi, c, t in ((0, 40, "#f4cccc", "reduced"), (40, 50, "#fce5cd", "mildly\nreduced"), (50, 100, "#d9ead3", "normal")):
        ax.axvspan(lo, hi, color=c, zorder=0)
        ax.text((lo + min(hi, 90)) / 2, 0.92, t, transform=ax.get_xaxis_transform(), ha="center", fontsize=9)
    ax.hist(ef, bins=np.arange(5, 95, 2.5), color="#2a6fdb", edgecolor="white", zorder=2)
    ax.set_xlabel("ejection fraction (%)"); ax.set_ylabel("TRAIN videos")
    ax.set_title(f"EF labels: mean {ef.mean():.1f}%, SD {ef.std():.1f}%", fontsize=12); ax.set_xlim(5, 92)
    fig.tight_layout(); fig.savefig(OUT / "fig_dataset.pdf", bbox_inches="tight"); plt.close(fig)
    print("dataset:", dict(zip(names, vals)), "EF mean/sd", round(ef.mean(), 2), round(ef.std(), 2))


def results_bars():
    t = json.loads((config.RESULTS / "test_final.json").read_text())
    cv = json.loads((config.RESULTS / "cv_r20.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    ms = ["sync", "mamba", "bigru"]
    lab = {m: NAME[m].replace("\n", " ") for m in ms}
    for ax, title, get in ((axes[0], "Cross-validation (TRAIN folds)", lambda m: (cv["MAE"][m], None)),
                           (axes[1], "Official TEST set (10 seeds, line = SD)", lambda m: (t["models"][m]["MAE"], t["models"][m]["MAE_sd"]))):
        for i, m in enumerate(ms):
            v, sd = get(m)
            ax.errorbar(v, i, xerr=sd, fmt="o", ms=11, color=COL[m], ecolor=COL[m], elinewidth=2, capsize=4)
            ax.text(v, i + 0.28, f"{v:.3f}", ha="center", fontsize=11, fontweight="bold", color="#222")
        ax.set_yticks(range(3)); ax.set_yticklabels([lab[m] for m in ms], fontsize=11)
        ax.set_xlim(3.86, 4.08); ax.set_ylim(-0.6, 2.7)
        ax.set_title(title, fontsize=11.5); ax.grid(axis="x", color="#ddd", lw=0.8); ax.set_axisbelow(True)
        ax.set_xlabel("MAE (EF points)  -  lower is better")
    fig.tight_layout(); fig.savefig(OUT / "fig_results_bars.pdf", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    dataset()
    results_bars()
    ef_concept()
    print("ok")
