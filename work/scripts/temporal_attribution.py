"""Which frames drive the EF prediction? Gradient x input attribution of the predicted EF with respect to each frame's
input feature vector, for the final sync and tuned BiGRU (R20-last, seed 0, end-of-training EMA weights), on VAL
(descriptive; no new TEST evaluation). One clip per video (first of 4 evenly spaced clips, T 32, stride 2).
Per clip, frame attribution a_t = |sum_c f_tc * dEF/df_tc| over real frames, normalised to sum 1. Aggregated over
videos, aligned to the expert-traced ED and ES frames (offset in sampled frames, for clips that contain the frame).
Writes aggregates only: results/temporal_attribution_val.json and the paper figure (no per-video values)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from cardiac import config  # noqa: E402
from evaluate import load_model, make_clips  # noqa: E402

RUNS = {"sync": "pe3xd24x1_sync_fx_l3s32_ema20_hub_s0", "bigru": "pe3xd24x1_bigru_drop1_ema20_hub_s0"}
OFF = np.arange(-12, 13)


def attribution(run, dev):
    model, a, _ = load_model(run, dev, None, "last")
    model.eval()
    ds = make_clips(a, "VAL", T=32, stride=a["stride"], pad=a["pad"], mode="multi", n_clips=1, frame_order="normal")
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2)
    acc = {k: np.zeros(len(OFF)) for k in ("ED", "ES")}
    cnt = {k: np.zeros(len(OFF)) for k in ("ED", "ES")}
    base = []
    for b in dl:
        v = b["video"].to(dev).float().requires_grad_(True)
        valid = b["valid"].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ef = model(v, valid if a["pool_valid"] else None)["ef"]
        ef.float().sum().backward()
        att = (v.grad * v).sum(-1).abs().detach().cpu().numpy()          # (B, T)
        val = b["valid"].numpy().astype(bool)
        fi, st = b["frame_idx"].numpy(), b["stride"].numpy()
        for i in range(att.shape[0]):
            w = np.where(val[i], att[i], 0.0)
            if w.sum() <= 0:
                continue
            w = w / w.sum()
            base.append(1.0 / val[i].sum())
            for k, tf in (("ED", int(b["ed"][i])), ("ES", int(b["es"][i]))):
                if tf < 0:
                    continue
                j = int(np.argmin(np.abs(fi[i] - tf)))
                if abs(fi[i][j] - tf) > st[i] or not val[i][j]:
                    continue
                for o_i, o in enumerate(OFF):
                    jj = j + o
                    if 0 <= jj < len(w) and val[i][jj]:
                        acc[k][o_i] += w[jj]
                        cnt[k][o_i] += 1
        model.zero_grad(set_to_none=True)
    return {k: (acc[k] / np.maximum(cnt[k], 1)).tolist() for k in acc}, {k: cnt[k].tolist() for k in cnt}, float(np.mean(base))


def main():
    dev = torch.device("cuda")
    torch.backends.cudnn.enabled = False   # cuDNN's GRU has no backward in eval mode; the model stays in eval mode
    out = {"note": __doc__, "offsets": OFF.tolist()}
    for m, r in RUNS.items():
        mean, n, base = attribution(r, dev)
        out[m] = {"mean_attribution": mean, "n_clips": n, "uniform_reference": base}
        print(m, "ED peak offset", OFF[int(np.argmax(mean["ED"]))], "ES peak offset", OFF[int(np.argmax(mean["ES"]))],
              "at ED", round(mean["ED"][12] / base, 2), "x uniform; at ES", round(mean["ES"][12] / base, 2), "x uniform;",
              "clips", int(n["ED"][12]), int(n["ES"][12]))
    (config.RESULTS / "temporal_attribution_val.json").write_text(json.dumps(out, indent=1))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8})
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.1), sharey=True)
    for ax, k in zip(axes, ("ED", "ES")):
        for m, c, lab in (("sync", "#2a6fdb", "Sync (proposed)"), ("bigru", "#e8743b", "BiGRU (baseline)")):
            ax.plot(OFF, np.array(out[m]["mean_attribution"][k]) / out[m]["uniform_reference"], "-o", ms=2.5, color=c, label=lab)
        ax.axhline(1, color="0.5", ls="--", lw=0.8)
        ax.axvline(0, color="red", lw=0.8)
        ax.set_xlabel(f"frame offset from the traced {k} frame (sampled frames)")
        ax.set_title(f"aligned to {'end-diastole' if k == 'ED' else 'end-systole'} ({k})", fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("attribution / uniform")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig("E:/echo_project/paper_ieee/figs/fig_attribution.pdf", bbox_inches="tight")
    fig.savefig("E:/echo_project/paper_ieee/figs/fig_attribution.png", dpi=200, bbox_inches="tight")
    print("ok")


if __name__ == "__main__":
    main()
