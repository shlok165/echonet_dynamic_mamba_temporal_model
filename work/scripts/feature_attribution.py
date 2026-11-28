"""Which input features drive the EF prediction? Aggregate (over videos) feature-level heat maps, VAL, seed 0 of the final
sync and tuned BiGRU (R20-last, end-of-training EMA weights), one clip per video (T 32, stride 2).
1. Stream x time attribution: gradient x input of the predicted EF, summed within each of the four 768-d input streams
   (PanEcho features of the stacks [t-1,t,t+1], [t-2,t,t+2], [t-4,t,t+4] and of frame t alone), |.|, normalised per
   clip to sum 1, aligned to the traced ED and ES frames, averaged over clips, divided by the uniform value.
2. Mean temporal feature matrix Z_t (block output, 256 channels) aligned to ED, averaged over clips; the 24 channels with
   the largest variation over the cycle, each z-scored across offsets.
Aggregates only; no per-video values are written. -> results/feature_attribution_val.json, paper figures."""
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
STREAMS = ["stack ±1", "stack ±2", "stack ±4", "single frame"]
OFF = np.arange(-12, 13)
OUT = Path("E:/echo_project/paper_ieee/figs")


def run(run_name, dev):
    model, a, _ = load_model(run_name, dev, None, "last")
    model.eval()
    ds = make_clips(a, "VAL", T=32, stride=a["stride"], pad=a["pad"], mode="multi", n_clips=1, frame_order="normal")
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2)
    S = {k: np.zeros((4, len(OFF))) for k in ("ED", "ES")}
    C = {k: np.zeros(len(OFF)) for k in ("ED", "ES")}
    Zs, Zc = np.zeros((len(OFF), 256)), np.zeros(len(OFF))
    for b in dl:
        v = b["video"].to(dev).float().requires_grad_(True)
        valid = b["valid"].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(v, valid if a["pool_valid"] else None)
        o["ef"].float().sum().backward()
        gx = (v.grad * v).detach().cpu().numpy()                       # (B, T, 3072)
        att = np.abs(gx.reshape(gx.shape[0], gx.shape[1], 4, 768).sum(-1))  # (B, T, 4)
        Z = o["Z"].float().detach().cpu().numpy()                        # (B, T, 256)
        val = b["valid"].numpy().astype(bool)
        fi, st = b["frame_idx"].numpy(), b["stride"].numpy()
        for i in range(att.shape[0]):
            w = att[i] * val[i][:, None]
            if w.sum() <= 0:
                continue
            w = w / w.sum()
            uni = 1.0 / (4 * val[i].sum())
            for k, tf in (("ED", int(b["ed"][i])), ("ES", int(b["es"][i]))):
                if tf < 0:
                    continue
                j = int(np.argmin(np.abs(fi[i] - tf)))
                if abs(fi[i][j] - tf) > st[i] or not val[i][j]:
                    continue
                for oi, off in enumerate(OFF):
                    jj = j + off
                    if 0 <= jj < w.shape[0] and val[i][jj]:
                        S[k][:, oi] += w[jj] / uni
                        C[k][oi] += 1
                        if k == "ED":
                            Zs[oi] += Z[i, jj]
                            Zc[oi] += 1
        model.zero_grad(set_to_none=True)
    S = {k: (S[k] / np.maximum(C[k], 1)).tolist() for k in S}
    Zm = Zs / np.maximum(Zc, 1)[:, None]
    return {"stream_attr": S, "n": {k: C[k].tolist() for k in C}, "Z_mean_ED": Zm.tolist()}


def main():
    dev = torch.device("cuda")
    torch.backends.cudnn.enabled = False
    res = {"note": __doc__, "offsets": OFF.tolist(), "streams": STREAMS}
    for m, r in RUNS.items():
        res[m] = run(r, dev)
        sa = np.array(res[m]["stream_attr"]["ED"]).mean(1)
        print(m, "mean attribution per stream (x uniform):", dict(zip(STREAMS, np.round(sa, 2))))
    (config.RESULTS / "feature_attribution_val.json").write_text(json.dumps(res))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 7.5})
    # figure 1: stream x time attribution
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 2.9), sharex=True)
    vmax = max(np.max(res[m]["stream_attr"][k]) for m in RUNS for k in ("ED", "ES"))
    for r_i, (m, lab) in enumerate((("sync", "Sync (proposed)"), ("bigru", "BiGRU (baseline)"))):
        for c_i, k in enumerate(("ED", "ES")):
            ax = axes[r_i, c_i]
            im = ax.imshow(np.array(res[m]["stream_attr"][k]), aspect="auto", cmap="magma", vmin=0, vmax=vmax,
                           extent=[OFF[0] - 0.5, OFF[-1] + 0.5, 3.5, -0.5])
            ax.axvline(0, color="cyan", lw=0.8)
            ax.set_yticks(range(4)); ax.set_yticklabels(STREAMS, fontsize=6.5)
            ax.set_title(f"{lab}, aligned to {k}", fontsize=7.5)
            if r_i == 1:
                ax.set_xlabel(f"frame offset from the traced {k} frame")
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02); cb.set_label("attribution / uniform", fontsize=7)
    fig.savefig(OUT / "fig_stream_attr.pdf", bbox_inches="tight"); fig.savefig(OUT / "fig_stream_attr.png", dpi=200, bbox_inches="tight")
    # figure 2: mean feature matrix Z_t around ED
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3), sharey=False)
    for ax, (m, lab) in zip(axes, (("sync", "Sync (proposed)"), ("bigru", "BiGRU (baseline)"))):
        Zm = np.array(res[m]["Z_mean_ED"])                        # (offsets, 256)
        top = np.argsort(-Zm.std(0))[:24]
        Zt = Zm[:, top]
        Zt = (Zt - Zt.mean(0)) / (Zt.std(0) + 1e-8)
        im = ax.imshow(Zt.T, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5, extent=[OFF[0] - 0.5, OFF[-1] + 0.5, 23.5, -0.5])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"{lab}: mean $Z_t$ (24 most varying channels)", fontsize=7.5)
        ax.set_xlabel("frame offset from the traced ED frame"); ax.set_ylabel("channel (sorted)")
        ax.set_yticks([])
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02); cb.set_label("z-score over the cycle", fontsize=7)
    fig.savefig(OUT / "fig_zmatrix.pdf", bbox_inches="tight"); fig.savefig(OUT / "fig_zmatrix.png", dpi=200, bbox_inches="tight")
    print("ok")


if __name__ == "__main__":
    main()
