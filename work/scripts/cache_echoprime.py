r"""Cache frozen EchoPrime video-encoder embeddings of sliding windows over every EchoNet-Dynamic video.

EchoPrime (Vukadinovic, He, Ouyang; Cedars-Sinai Academic Software License: academic research only, no transfer
of the software or derivatives, acknowledgement required) is a torchvision MViT-v2-S video encoder trained on
~12M echocardiography videos (Cedars-Sinai; EchoNet-Dynamic not used). Its released preprocessing
(echo_prime/model.py, utils.crop_and_scale): RGB frames, centre crop to square, `zoom` fraction trimmed from
every border, cubic resize to 224, pixel values 0-255 normalised with mean (29.11, 28.08, 29.10) and std
(47.99, 46.46, 47.20); a clip is 16 frames at stride 2 (a 32-frame window), zero-padded if the video is short.

Here: windows start every --hop frames (0, hop, 2 hop, ... while the window fits; at least one window).
Stored per video: float16 (n_windows, 768) = the class token after the final norm, i.e. the encoder output
before EchoPrime's 768 -> 512 projection head. index.csv: FileName, Split, n_header, n_decoded (= number of
windows, so FeatClips treats windows as time steps), hop. Weights are loaded as tensors only.

Usage: py.cmd scripts\cache_echoprime.py [--hop 8] [--zoom 0.1] [--max-videos N --name pilot_z01]
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cardiac  # noqa: E402,F401
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from cardiac import config  # noqa: E402

WEIGHTS = config.CACHE2 / "third_party" / "echoprime" / "model_data" / "weights" / "echo_prime_encoder.pt"
MEAN = (29.110628, 28.076836, 29.096405)
STD = (47.989223, 46.456997, 47.20083)


def crop_and_scale(img, res=224, zoom=0.1):
    """EchoPrime utils.crop_and_scale for a square output (EchoNet frames are already square)."""
    h, w = img.shape[:2]
    if w > h:
        p = int(round((w - h) / 2))
        img = img[:, p:-p]
    elif h > w:
        p = int(round((h - w) / 2))
        img = img[p:-p]
    if zoom:
        py, px = round(int(img.shape[0] * zoom)), round(int(img.shape[1] * zoom))
        img = img[py:-py, px:-px]
    return cv2.resize(img, (res, res), interpolation=cv2.INTER_CUBIC)


class Videos(Dataset):
    def __init__(self, names, zoom):
        self.names, self.zoom = names, zoom

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        cap = cv2.VideoCapture(f"{config.VIDEO_DIR}/{self.names[i]}.avi")
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(crop_and_scale(np.ascontiguousarray(f[..., ::-1]), zoom=self.zoom))   # BGR -> RGB
        cap.release()
        return self.names[i], torch.from_numpy(np.stack(frames))               # (n, 224, 224, 3) uint8


def encoder(dev):
    m = torchvision.models.video.mvit_v2_s()
    m.head[-1] = torch.nn.Linear(m.head[-1].in_features, 512)
    m.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    m.head = torch.nn.Identity()                                               # keep the 768-d class token
    return m.to(dev).eval()


def window_starts(n, hop, span=32):
    return list(range(0, max(n - span, 0) + 1, hop))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hop", type=int, default=8)
    ap.add_argument("--zoom", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=8, help="windows per forward pass")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-videos", type=int, default=None, help="pilot: first N videos of TRAIN and of VAL")
    ap.add_argument("--name", default=None, help="cache name (default echoprime_h<hop>_z<zoom>)")
    a = ap.parse_args()
    name = a.name or f"echoprime_h{a.hop}_z{int(round(a.zoom * 100)):02d}"
    out_dir = config.CACHE2 / f"feats_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    fl = pd.read_csv(config.FILELIST)
    if a.max_videos:
        fl = pd.concat([fl[fl.Split == s].head(a.max_videos) for s in ("TRAIN", "VAL")])
    todo = [n for n in fl.FileName if not (out_dir / f"{n}.npy").exists()]
    print(f"{len(fl)} videos, {len(todo)} to do -> {out_dir}", flush=True)
    dev = torch.device("cuda")
    enc = encoder(dev)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1, 1)
    dl = DataLoader(Videos(todo, a.zoom), batch_size=None, num_workers=a.workers, pin_memory=True)
    t0, n_win = time.perf_counter(), 0
    for k, (vname, fr) in enumerate(dl):
        x = fr.to(dev, non_blocking=True).permute(3, 0, 1, 2)                   # (3, n, 224, 224) uint8
        n = x.shape[1]
        if n < 32:                                                              # zero-pad as EchoPrime does
            x = torch.cat((x, torch.zeros(3, 32 - n, 224, 224, dtype=x.dtype, device=dev)), 1)
        starts = window_starts(n, a.hop)
        feats = []
        for i in range(0, len(starts), a.batch):
            clips = torch.stack([x[:, s:s + 32:2] for s in starts[i:i + a.batch]])  # (b, 3, 16, 224, 224)
            clips = (clips.float() - mean) / std
            with torch.autocast("cuda", dtype=torch.bfloat16):
                feats.append(enc(clips).float())
        f = torch.cat(feats).cpu().numpy().astype(np.float16)
        tmp = out_dir / f"{vname}.tmp.npy"
        np.save(tmp, f)
        os.replace(tmp, out_dir / f"{vname}.npy")
        n_win += len(f)
        if (k + 1) % 100 == 0 or k + 1 == len(todo):
            dt = time.perf_counter() - t0
            print(f"{k + 1}/{len(todo)} videos, {n_win} windows, {n_win / dt:.1f} windows/s, "
                  f"eta {(len(todo) - k - 1) * dt / (k + 1) / 60:.0f} min", flush=True)
    rows = []
    for n, s, nh in zip(fl.FileName, fl.Split, fl.NumberOfFrames):
        p = out_dir / f"{n}.npy"
        rows.append((n, s, int(nh), int(np.load(p, mmap_mode="r").shape[0]) if p.exists() else -1, a.hop))
    pd.DataFrame(rows, columns=["FileName", "Split", "n_header", "n_decoded", "hop"]).to_csv(out_dir / "index.csv",
                                                                                            index=False)
    print("index written", flush=True)


if __name__ == "__main__":
    main()
