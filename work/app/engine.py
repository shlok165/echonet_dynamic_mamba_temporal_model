"""Inference engine for the EchoSync demo app: one echo video in, the final Sync model's EF out.

Reproduces the evaluation pipeline of the paper exactly (scripts/cache_features.py + cardiac/dataset.FeatClips +
scripts/evaluate.run_pass):
  * decode, RGB, resize 256 (INTER_AREA), centre crop 224;
  * per frame t, four PanEcho images: 3-frame stacks (t-d, t, t+d) for d = 1, 2, 4 and the single frame, each through
    the frozen PanEcho ConvNeXt-T encoder (bf16) -> 4 x 768 = 3072-d feature, stored as float16 like the cache;
  * 4 evenly spaced clips of T = 32 frames at stride 2 (loop padding for short videos);
  * the final Sync model (multi-rate, R20-last, end-of-training EMA weights), all 10 seeds, bf16 autocast;
  * video EF = mean over the 4 clips; reported EF = mean over the 10 seeds (their spread is shown too).
Explanations (seed 0, clip 0, as in the paper figures): frame attribution |sum_c f_tc dEF/df_tc|, pixel attribution
through the frozen encoder (|sum_channels grad x input| summed over the 4 images, Gaussian-smoothed), and the first
three principal components of the Sync block output Z_t (the latent heartbeat trajectory).
Nothing is written anywhere except the caller's temporary upload; nothing leaves this machine."""
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from cardiac import config  # noqa: E402
from cardiac.dataset import clip_indices, clip_starts  # noqa: E402
from cardiac.panecho import MEAN, STD, panecho_image_encoder  # noqa: E402
from evaluate import load_model, make_clips  # noqa: E402

RUN = "pe3xd24x1_sync_fx_l3s32_ema20_hub_s{}"
SEEDS = range(10)
T, STRIDE, N_CLIPS, PAD = 32, 2, 4, "loop"
DILATIONS = (1, 2, 4)
MAX_FRAMES = 600          # longer uploads are cut (EchoNet videos have ~50-200 frames)


def decode(path, max_frames=MAX_FRAMES):
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fr = []
    while len(fr) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        if f.ndim == 2:
            f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
        fr.append(cv2.resize(f[..., ::-1], (256, 256), interpolation=cv2.INTER_AREA)[16:240, 16:240])
    cap.release()
    if not fr:
        raise ValueError("could not decode any frame (is it a video file? .avi / .mp4)")
    return np.ascontiguousarray(np.stack(fr)), fps          # (N, 224, 224, 3) uint8 RGB


def _jpeg(img, q=82):
    ok, b = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return b.tobytes()


class Engine:
    def __init__(self, dev="cuda"):
        self.dev = torch.device(dev if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()
        self.models, self.args = [], None
        for s in SEEDS:
            m, a, _ = load_model(RUN.format(s), self.dev, None, "last")
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.models.append(m)
            self.args = a
        assert self.args["stride"] == STRIDE and self.args["pad"] == PAD and self.args["T"] == T
        assert self.args["features"] == "panecho_s3" and self.args["aux_features"] == "panecho_s3d2+panecho_s3d4+panecho"
        self.enc = panecho_image_encoder().to(self.dev).eval().to(memory_format=torch.channels_last)
        for p in self.enc.parameters():
            p.requires_grad_(False)
        self.mean = torch.tensor(MEAN, device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.dev).view(1, 3, 1, 1)
        # learned clock period of each seed, in sampled frames (one shared frequency per model: clock "fixed")
        self.periods = [float(m.temporal.log_period.exp()) for m in self.models]
        self.n_params = sum(p.numel() for p in self.models[0].parameters())

    # ------------------------------------------------------------------ features
    def _images(self, x, t_idx):
        """x: (N, 3, 224, 224) float in [0, 1] on device. Returns (len(t_idx), 4, 3, 224, 224) normalised."""
        n = x.shape[0]
        t = torch.as_tensor(t_idx, device=x.device)
        out = []
        for d in DILATIONS:
            nb = torch.stack([(t - d).clamp_min(0), t, (t + d).clamp_max(n - 1)], 1)
            out.append(torch.stack([x[nb[:, c], c] for c in range(3)], 1))
        out.append(x[t])
        return (torch.stack(out, 1) - self.mean[None]) / self.std[None]

    @torch.no_grad()
    def features(self, frames, chunk=32):
        x = torch.from_numpy(frames).to(self.dev).permute(0, 3, 1, 2).float() / 255.0
        n = x.shape[0]
        out = []
        for i in range(0, n, chunk):
            idx = list(range(i, min(i + chunk, n)))
            im = self._images(x, idx).flatten(0, 1).contiguous(memory_format=torch.channels_last)
            with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
                f = self.enc(im).float()
            out.append(f.view(len(idx), 4 * 768))
        return torch.cat(out).half(), x                                         # (N, 3072) float16

    # ------------------------------------------------------------------ main entry
    def predict(self, path, status=lambda stage, frac=None: None):
        with self.lock:
            return self._predict(path, status)

    def _predict(self, path, status):
        tm = {}
        t0 = time.perf_counter()
        status("decode")
        frames, fps = decode(path)
        n = len(frames)
        tm["decode"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        status("encode")
        F, x = self.features(frames)
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        tm["encode"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        status("sync")
        starts = clip_starts(n, T, STRIDE, N_CLIPS, PAD)
        clips = [clip_indices(n, T, STRIDE, s, PAD) for s in starts]
        idx = np.stack([c[0] for c in clips])                                 # (4, T)
        valid = torch.as_tensor(np.stack([c[1] for c in clips]), device=self.dev)
        v = F[torch.as_tensor(idx, device=self.dev)]                          # (4, T, 3072) float16
        preds = []
        with torch.no_grad():
            for m in self.models:
                with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
                    o = m(v, valid)
                preds.append(o["ef"].float().cpu().numpy() * config.EF_STD + config.EF_MEAN)
        preds = np.stack(preds)                                               # (10 seeds, 4 clips)
        per_seed = preds.mean(1)
        tm["sync"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        status("explain")
        m0 = self.models[0]
        v0 = v[:1].float().clone().requires_grad_(True)
        with torch.enable_grad():
            with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
                o = m0(v0, valid[:1])
            o["ef"].float().sum().backward()
        g = v0.grad[0].detach()                                               # (T, 3072)
        val0 = np.asarray(clips[0][1])
        att = (g * v0[0].detach()).sum(-1).abs().cpu().numpy()
        att = np.where(val0, att, 0.0)
        att = att / max(att.sum(), 1e-12) * val0.sum()                        # 1 = uniform share
        Z = o["Z"][0].detach().float().cpu().numpy()[val0]
        Zc = Z - Z.mean(0)
        _, sv, vt = np.linalg.svd(Zc, full_matrices=False)
        pcs = Zc @ vt[:3].T
        pcs = pcs / (np.abs(pcs).max() + 1e-12)
        var = (sv ** 2 / max((sv ** 2).sum(), 1e-12))[:3]
        # pixel attribution for every frame of clip 0, through the frozen encoder (batched 8 frames = 32 images)
        sal = []
        t_clip = idx[0]
        for i in range(0, T, 8):
            js = list(range(i, min(i + 8, T)))
            X = self._images(x, t_clip[js]).detach().requires_grad_(True)        # (b, 4, 3, 224, 224)
            with torch.enable_grad():
                f = self.enc(X.flatten(0, 1)).view(len(js), 4 * 768)
                (f * g[js]).sum().backward()
            s_ = (X.grad * X).sum(2).abs().sum(1).detach().cpu().numpy()       # (b, 224, 224)
            sal.extend(s_)
        sal = np.stack([cv2.GaussianBlur(s_, (0, 0), 4) for s_ in sal])
        sal = sal / (np.percentile(sal, 99.5) + 1e-12)                        # one scale for the whole clip
        sal = np.clip(sal, 0, 1)
        tm["explain"] = time.perf_counter() - t0

        status("render")
        imgs = [_jpeg(cv2.cvtColor(frames[int(t)], cv2.COLOR_RGB2BGR), 95) for t in t_clip]
        sals = [_jpeg((s_ * 255).astype(np.uint8), 88) for s_ in sal]
        ef = float(per_seed.mean())
        period = float(np.mean(self.periods))
        res = {
            "ef": ef,
            "ef_seed_sd": float(per_seed.std(ddof=1)),
            "ef_seed_min": float(per_seed.min()), "ef_seed_max": float(per_seed.max()),
            "per_seed": per_seed.tolist(),
            "per_clip": preds.mean(0).tolist(),
            "clip_starts": [int(s) for s in starts],
            "category": "reduced" if ef < 40 else ("mildly reduced" if ef < 50 else "normal"),
            "n_frames": n, "fps": fps,
            "clip_frames": [int(t) for t in t_clip], "valid": val0.astype(bool).tolist(),
            "attribution": att.tolist(),
            "latent": pcs.tolist(), "latent_var": var.tolist(),
            "clock_period_sampled": period,
            "clock_period_frames": period * STRIDE,
            "clock_period_s": period * STRIDE / fps if fps > 0 else None,
            "timings": tm,
            "device": torch.cuda.get_device_name(0) if self.dev.type == "cuda" else "CPU",
            "n_params": int(self.n_params),
        }
        return res, imgs, sals

    # ------------------------------------------------------------------ demo examples
    def example_videos(self, k=2):
        """The two VAL videos already shown in the report and slides (user-approved, analysis plan A27/A28): the first
        VAL videos whose first evaluation clip contains both expert-traced frames (same rule as the paper figures)."""
        a = self.args
        ds = make_clips(a, "VAL", T=T, stride=a["stride"], pad=a["pad"], mode="multi", n_clips=1, frame_order="normal")
        out = []
        for i in range(len(ds)):
            b = ds[i]
            fi, val = np.asarray(b["frame_idx"]), np.asarray(b["valid"]).astype(bool)
            ok = 0
            for tf in (int(b["ed"]), int(b["es"])):
                if tf < 0:
                    continue
                j = int(np.argmin(np.abs(fi - tf)))
                ok += abs(fi[j] - tf) <= int(b["stride"]) and val[j]
            if ok == 2:
                out.append({"name": ds.names[int(b["vid"])], "label_ef": float(b["ef"])})
                if len(out) == k:
                    break
        return out

    @torch.no_grad()
    def cached_prediction(self, name):
        """Prediction from the training cache (used only by the self-test, to check the live pipeline matches)."""
        a = self.args
        ds = make_clips(a, "VAL", T=T, stride=a["stride"], pad=a["pad"], mode="multi", n_clips=N_CLIPS,
                        frame_order="normal")
        v = list(ds.names).index(name)
        bs = [ds[v * N_CLIPS + k] for k in range(N_CLIPS)]
        x = torch.stack([b["video"] for b in bs]).to(self.dev)
        valid = torch.stack([b["valid"] for b in bs]).to(self.dev)
        p = []
        for m in self.models:
            with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
                p.append(m(x, valid)["ef"].float().cpu().numpy() * config.EF_STD + config.EF_MEAN)
        return float(np.stack(p).mean()), x
