"""LOCAL PREVIEW ONLY (contains patient frames; not for the report until the user approves; never leaves this machine).
Pixel-level attribution of the final sync model's EF prediction on real EchoNet-Dynamic frames.
For a VAL video: d EF / d f_t (T x 3072, from the cached features, first evaluation clip, T 32, seed 0), then for the
traced ED and ES frames the chain rule through the frozen PanEcho encoder to the pixels of that frame's four input
images (stacks d = 1, 2, 4 and the single frame): saliency = |sum_channels grad x input|, summed over the four
streams, Gaussian-smoothed. This attributes EF through that frame's features only (not through other frames).
Writes E:/echo_project/private_preview/saliency_<k>.png."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from cardiac import config  # noqa: E402
from cardiac.panecho import MEAN, STD, panecho_image_encoder  # noqa: E402
from evaluate import load_model, make_clips  # noqa: E402

RUN = "pe3xd24x1_sync_fx_l3s32_ema20_hub_s0"
PAPER = "--paper" in sys.argv   # user approved real frames in the report and slides (2026-11-27 ~21:35)
OUT = Path("E:/echo_project/paper_ieee/figs" if PAPER else "E:/echo_project/private_preview")
N_VIDEOS = 2


def frames_224(name):
    cap = cv2.VideoCapture(f"{config.VIDEO_DIR}/{name}.avi")
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.resize(f[..., ::-1], (256, 256), interpolation=cv2.INTER_AREA)[16:240, 16:240])
    cap.release()
    return np.stack(fr)   # (N, 224, 224, 3) uint8


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    model, a, _ = load_model(RUN, dev, None, "last")
    model.eval()
    enc = panecho_image_encoder().to(dev).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    ds = make_clips(a, "VAL", T=32, stride=a["stride"], pad=a["pad"], mode="multi", n_clips=1, frame_order="normal")
    done = 0
    for idx in range(len(ds)):
        b = ds[idx]
        fi, val = np.asarray(b["frame_idx"]), np.asarray(b["valid"]).astype(bool)
        ed, es = int(b["ed"]), int(b["es"])
        pos = {}
        for k, tf in (("ED", ed), ("ES", es)):
            if tf < 0:
                continue
            j = int(np.argmin(np.abs(fi - tf)))
            if abs(fi[j] - tf) <= int(b["stride"]) and val[j]:
                pos[k] = j
        if len(pos) < 2:
            continue
        v = torch.as_tensor(np.asarray(b["video"]))[None].to(dev).float().requires_grad_(True)
        valid = torch.as_tensor(val)[None].to(dev)
        ef = model(v, valid if a["pool_valid"] else None)["ef"]
        ef.sum().backward()
        g = v.grad[0].detach()                                    # (T, 3072)
        pred = float(ef.item()) * config.EF_STD + config.EF_MEAN
        name = ds.names[int(b["vid"]) if "vid" in b else idx]
        fr = frames_224(name)
        n = len(fr)
        x_all = torch.from_numpy(fr).to(dev).permute(0, 3, 1, 2).float() / 255.0   # (N, 3, 224, 224)
        panels = []
        for k, j in pos.items():
            t = int(fi[j])
            imgs = []
            for d in (1, 2, 4):
                nb = [max(t - d, 0), t, min(t + d, n - 1)]
                imgs.append(torch.stack([x_all[nb[c], c] for c in range(3)], 0))
            imgs.append(x_all[t])
            X = ((torch.stack(imgs) - mean) / std).detach().requires_grad_(True)   # (4, 3, 224, 224)
            f = enc(X)                                                             # (4, 768)
            obj = (f * g[j].view(4, 768)).sum()
            obj.backward()
            sal = (X.grad * X).sum(1).abs().sum(0).detach().cpu().numpy()         # (224, 224)
            sal = cv2.GaussianBlur(sal, (0, 0), 4)
            sal = sal / (sal.max() + 1e-12)
            panels.append((k, t, fr[t], sal))
        fig, axes = plt.subplots(2, 2, figsize=(6, 6))
        for r, (k, t, img, sal) in enumerate(panels):
            axes[r, 0].imshow(img); axes[r, 0].set_title(f"input frame {t} ({k})", fontsize=9)
            axes[r, 1].imshow(img); axes[r, 1].imshow(sal, cmap="jet", alpha=0.45)
            axes[r, 1].set_title(f"pixel attribution ({k})", fontsize=9)
            for c in range(2):
                axes[r, c].axis("off")
        if PAPER:
            fig.suptitle(f"Example {done + 1}: predicted EF {pred:.1f}%, labelled EF {float(b['ef']):.1f}%", fontsize=10)
        else:
            fig.suptitle(f"LOCAL PREVIEW - patient data, not for distribution\npredicted EF {pred:.1f}%   "
                         f"labelled EF {float(b['ef']):.1f}%", fontsize=9)
        fig.tight_layout()
        fig.savefig(OUT / f"saliency_{done + 1}.png", dpi=130)
        if PAPER:
            fig.savefig(OUT / f"saliency_{done + 1}.pdf")
        plt.close(fig)
        print(f"wrote saliency_{done + 1}.png (finite: {np.isfinite(panels[0][3]).all() and np.isfinite(panels[1][3]).all()})")
        done += 1
        if done >= N_VIDEOS:
            break


if __name__ == "__main__":
    main()
