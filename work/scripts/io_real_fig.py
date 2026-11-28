"""Input -> output figure with REAL frames (user-approved, analysis plan A27/A28): the same VAL video as saliency example 1
(first VAL video whose first evaluation clip contains both traced frames). Input: four frames of that clip from ED to ES.
Output: the final sync model's (seed 0) predicted EF for that clip, the labelled EF, and the clinical bands.
Writes E:/echo_project/paper_ieee/figs/fig_io_real.pdf/.png."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

import cv2  # noqa: E402
from cardiac import config  # noqa: E402
from cardiac.panecho import MEAN, STD, panecho_image_encoder  # noqa: E402
from evaluate import load_model, make_clips  # noqa: E402
from pixel_saliency_preview import RUN, frames_224  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix"})
ARROW = "#3c6fb6"


def main():
    dev = torch.device("cuda")
    model, a, _ = load_model(RUN, dev, None, "last")
    model.eval()
    ds = make_clips(a, "VAL", T=32, stride=a["stride"], pad=a["pad"], mode="multi", n_clips=1, frame_order="normal")
    for idx in range(len(ds)):
        b = ds[idx]
        fi, val = np.asarray(b["frame_idx"]), np.asarray(b["valid"]).astype(bool)
        pos = {}
        for k, tf in (("ED", int(b["ed"])), ("ES", int(b["es"]))):
            if tf < 0:
                continue
            j = int(np.argmin(np.abs(fi - tf)))
            if abs(fi[j] - tf) <= int(b["stride"]) and val[j]:
                pos[k] = j
        if len(pos) == 2:
            break
    v = torch.as_tensor(np.asarray(b["video"]))[None].to(dev).float().requires_grad_(True)
    ef = model(v, torch.as_tensor(val)[None].to(dev))["ef"]
    ef.sum().backward()
    g = v.grad[0].detach()
    pred = float(ef.item()) * config.EF_STD + config.EF_MEAN
    lab = float(b["ef"])
    fr = frames_224(ds.names[int(b["vid"])])
    j0, j1 = sorted((pos["ED"], pos["ES"]))
    js = np.unique(np.round(np.linspace(j0, j1, 4)).astype(int))
    names = {pos["ED"]: "ED", pos["ES"]: "ES"}
    enc = panecho_image_encoder().to(dev).eval()
    for q in enc.parameters():
        q.requires_grad_(False)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    x_all = torch.from_numpy(fr).to(dev).permute(0, 3, 1, 2).float() / 255.0
    n = len(fr)
    sal = {}
    for j in js:
        tt = int(fi[j])
        imgs = [torch.stack([x_all[[max(tt - d, 0), tt, min(tt + d, n - 1)][c], c] for c in range(3)], 0) for d in (1, 2, 4)]
        imgs.append(x_all[tt])
        X = ((torch.stack(imgs) - mean) / std).detach().requires_grad_(True)
        (enc(X) * g[j].view(4, 768)).sum().backward()
        s_ = (X.grad * X).sum(1).abs().sum(0).detach().cpu().numpy()
        s_ = cv2.GaussianBlur(s_, (0, 0), 4)
        sal[j] = s_ / (s_.max() + 1e-12)

    fig = plt.figure(figsize=(7.16, 2.35)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 7.16); ax.set_ylim(0, 2.35); ax.axis("off")
    ax.text(1.3, 2.25, "Input: echo video clip (apical four-chamber)", ha="center", fontsize=7.5, fontweight="bold")
    s = 0.58
    for i, j in enumerate(js):
        x0 = 0.06 + i * 0.63
        ax.imshow(fr[int(fi[j])], extent=[x0, x0 + s, 0.95, 0.95 + s])
        hm = ax.imshow(sal[j], extent=[x0, x0 + s, 0.95, 0.95 + s], cmap="jet", alpha=0.45, vmin=0, vmax=1)
        t = f"frame {int(fi[j])}" + (f" ({names[j]})" if j in names else "")
        ax.text(x0 + s / 2, 0.9, t, ha="center", va="top", fontsize=5.8)
    ax.text(1.3, 0.38, "real EchoNet-Dynamic frames (one VAL video), ED to ES; overlay: pixel\nattribution of the predicted EF (red = contributes most, blue = least)",
            ha="center", fontsize=6, style="italic")
    cax = fig.add_axes([0.5 / 7.16, 0.62 / 2.35, 1.6 / 7.16, 0.045 / 2.35])
    cb = fig.colorbar(hm, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1]); cb.set_ticklabels(["low", "high"]); cb.ax.tick_params(labelsize=5)
    ax.annotate("", (2.95, 1.2), (2.6, 1.2), arrowprops=dict(arrowstyle="-|>", lw=2.2, color=ARROW, mutation_scale=10))
    ax.add_patch(FancyBboxPatch((2.98, 0.72), 1.55, 0.96, boxstyle="round,pad=0.02,rounding_size=0.06", fc="#ececec", ec="#888"))
    ax.text(3.755, 1.5, "Model", ha="center", fontsize=7.5, fontweight="bold")
    for k, (t, c) in enumerate((("frozen PanEcho\nencoder", "#b4c7e7"), ("Sync block\n(3 layers)", "#f9cb9c"), ("pool +\nhead", "#b6d7a8"))):
        ax.add_patch(FancyBboxPatch((3.05 + k * 0.5, 0.82), 0.42, 0.55, boxstyle="round,pad=0.01,rounding_size=0.03", fc=c, ec="#666", lw=0.6))
        ax.text(3.26 + k * 0.5, 1.095, t, ha="center", va="center", fontsize=5.2)
    ax.annotate("", (4.95, 1.2), (4.55, 1.2), arrowprops=dict(arrowstyle="-|>", lw=2.2, color=ARROW, mutation_scale=10))
    ax.text(6.0, 2.25, "Output: ejection fraction", ha="center", fontsize=7.5, fontweight="bold")
    ax.add_patch(FancyBboxPatch((5.0, 1.42), 2.0, 0.6, boxstyle="round,pad=0.02,rounding_size=0.06", fc="#c9b3e0", ec="#6a4a8a"))
    ax.text(6.0, 1.8, rf"predicted $\widehat{{\mathrm{{EF}}}}$ = {pred:.1f} %", ha="center", va="center", fontsize=10, fontweight="bold")
    ax.text(6.0, 1.55, f"labelled EF = {lab:.1f} %", ha="center", va="center", fontsize=7.5)
    y = 0.95
    for lo, hi, c, t in ((0, 40, "#e06666", "reduced\n< 40%"), (40, 50, "#f6b26b", "mildly\nreduced"), (50, 80, "#93c47d", "normal\n≥ 50%")):
        x0 = 5.0 + lo / 80 * 2.0; x1 = 5.0 + hi / 80 * 2.0
        ax.add_patch(Rectangle((x0, y), x1 - x0, 0.16, fc=c, ec="white", lw=0.8))
        ax.text((x0 + x1) / 2, y - 0.05, t, ha="center", va="top", fontsize=5.2)
    for v, c in ((pred, "k"), (lab, "#555")):
        xm = 5.0 + min(v, 79) / 80 * 2.0
        ax.annotate("", (xm, y + 0.17), (xm, y + 0.4), arrowprops=dict(arrowstyle="-|>", lw=1.2, color=c, mutation_scale=8))
    ax.text(6.0, 0.42, "one EF (%) per video (here one clip); black arrow: prediction,\ngrey arrow: label", ha="center", fontsize=6, style="italic")
    for ext in ("pdf", "png"):
        fig.savefig(f"E:/echo_project/paper_ieee/figs/fig_io_real.{ext}", dpi=220)
    print(f"ok: video index {idx}, frames {[int(fi[j]) for j in js]}, predicted {pred:.1f}, labelled {lab:.1f}")


if __name__ == "__main__":
    main()
