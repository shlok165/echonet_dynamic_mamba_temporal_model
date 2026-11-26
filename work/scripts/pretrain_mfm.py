r"""Masked feature modelling (cardiac/mfm.py): pretrain a temporal block on cached frozen TRAIN features, no labels.

Post-talk plan, analysis_plan.md A17 (the prediction is fixed there before the first run). The pretraining set is
exactly the set the fine-tuning run trains on: with --fold k (and --inner-frac) the held-out fold and the inner
selection set are excluded, so no video used for selection or evaluation is seen, even unlabelled. VAL and TEST are
never loaded. Clips are drawn as in train.py (same T, stride, pad, multi-rate streams, EpochSampler, seed).

Output in <runs-dir>/<run>/: pretrain.pt = {"model": FeatModel state dict (the EF head stays at its random init and
is not trained), "args", "epoch", "loss"} (written after every epoch), log.jsonl, args.json. Fine-tune with
train.py ... --init-block <runs-dir>/<run>/pretrain.pt (same block, features, T/stride/pad and fold settings; the
EF head starts from scratch). There is no resume: a crashed pretraining run is restarted from scratch.

Usage (after the talk):
  py.cmd scripts\pretrain_mfm.py --run mfm_pe3xd24x1_sync_fx_l3s32_f0_s0 --temporal sync --n-layers 3 ^
      --temporal-kw clock=fixed,conv_pad=replicate,d_state=32 --features panecho_s3 ^
      --aux-features panecho_s3d2+panecho_s3d4+panecho --fold 0 --inner-frac 0.1 --seed 0
CPU smoke test: add --device cpu --runs-dir <scratch> --max-videos 32 --epochs 1 --max-train-batches 2 --workers 0
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from cardiac import config  # noqa: E402
from cardiac.dataset import EpochSampler, FeatClips  # noqa: E402
from cardiac.mfm import MFM  # noqa: E402
from cardiac.models import FeatModel, count_params  # noqa: E402
from scripts.train import lr_lambda, parse_kw, save_atomic, seed_all, to_dev  # noqa: E402


def get_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--runs-dir", default=None, help="default: config.RUNS")
    # model: must match the fine-tuning run (train.py checks these when it loads the checkpoint)
    ap.add_argument("--temporal", required=True)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--temporal-kw", default="")
    ap.add_argument("--features", required=True)
    ap.add_argument("--aux-features", default=None)
    ap.add_argument("--T", type=int, default=32)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--pad", default="loop")
    # data split: must match the fine-tuning run
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=0)
    ap.add_argument("--inner-frac", type=float, default=0.0)
    # masking
    ap.add_argument("--mask-ratio", type=float, default=0.5)
    ap.add_argument("--span", type=int, default=4, help="span length in clip positions (4 at stride 2 = 8 frames)")
    ap.add_argument("--n-streams", type=int, default=None, help="default: 1 + number of --aux-features")
    # optimisation
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--max-train-batches", type=int, default=None, help="debug: stop epochs early")
    ap.add_argument("--max-videos", type=int, default=None, help="debug: first N training videos")
    a = ap.parse_args(argv)
    a.temporal_kw = json.dumps(parse_kw(a.temporal_kw), sort_keys=True)  # same normalisation as train.py
    if a.n_streams is None:
        a.n_streams = 1 + (len(a.aux_features.split("+")) if a.aux_features else 0)
    return a


def main(argv=None):
    args = get_args(argv)
    run_dir = Path(args.runs_dir or config.RUNS) / args.run
    if (run_dir / "pretrain.pt").exists() and json.loads((run_dir / "args.json").read_text()).get("done"):
        print(f"{run_dir / 'pretrain.pt'} is complete; not pretraining {args.run}")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    seed_all(args.seed)

    aux = [config.feat_dir(n) for n in args.aux_features.split("+")] if args.aux_features else None
    split = {}
    if args.fold is not None:
        split.update(fold=args.fold, n_folds=args.n_folds, fold_seed=args.fold_seed, fold_part="train")
    if args.inner_frac:
        split.update(inner_frac=args.inner_frac, fold_seed=args.fold_seed)
    ds = FeatClips("TRAIN", config.feat_dir(args.features), aux_dir=aux, mode="random", T=args.T, stride=args.stride,
                   pad=args.pad, max_videos=args.max_videos, **split)
    ds.sample_seed = args.seed
    sampler = EpochSampler(len(ds), seed=args.seed)
    dl = DataLoader(ds, batch_size=args.batch, sampler=sampler, drop_last=True, num_workers=args.workers,
                    pin_memory=dev.type == "cuda", persistent_workers=args.workers > 0,
                    prefetch_factor=2 if args.workers > 0 else None)

    d_in = int(ds[0]["video"].shape[-1])
    fm = FeatModel(args.temporal, d_in, d_model=args.d_model, n_layers=args.n_layers,
                   temporal_kw=json.loads(args.temporal_kw))
    mfm = MFM(fm, d_in, n_streams=args.n_streams, ratio=args.mask_ratio, span=args.span).to(dev)
    opt = torch.optim.AdamW(mfm.trainable(), lr=args.lr, weight_decay=args.wd)
    n_batches = len(dl) if args.max_train_batches is None else min(len(dl), args.max_train_batches)
    total = args.epochs * n_batches
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(total, int(args.warmup_frac * total)))
    gen = torch.Generator().manual_seed(args.seed)

    info = {"n_train_videos": len(ds.names), "d_in": d_in, "params_model": count_params(fm),
            "params_block": count_params(fm.temporal), "fold": args.fold, "inner_frac": args.inner_frac}
    (run_dir / "args.json").write_text(json.dumps({**vars(args), "done": False}, indent=1))
    (run_dir / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))
    log = open(run_dir / "log.jsonl", "w")
    use_amp = dev.type == "cuda"
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        mfm.train()
        t0, losses, bases = time.perf_counter(), [], []
        for i, b in enumerate(dl):
            if i >= n_batches:
                break
            b = to_dev({k: b[k] for k in ("video", "valid", "frame_idx")}, dev)   # no labels are moved or read
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                out = mfm(b["video"], b["valid"], b["frame_idx"], gen=gen)
            loss = out["loss"]
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"non-finite loss at epoch {epoch} batch {i}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mfm.trainable(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
            bases.append(out["base"].item())
        rec = {"epoch": epoch, "loss": float(np.mean(losses)), "base_mean_visible": float(np.mean(bases)),
               "ratio": float(np.mean(losses) / max(np.mean(bases), 1e-12)), "lr": sched.get_last_lr()[0],
               "time_s": time.perf_counter() - t0}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec))
        save_atomic({"model": fm.state_dict(), "args": vars(args), "epoch": epoch, "loss": rec["loss"]},
                    run_dir / "pretrain.pt")
    log.close()
    (run_dir / "args.json").write_text(json.dumps({**vars(args), "done": True}, indent=1))
    print("wrote", run_dir / "pretrain.pt")


if __name__ == "__main__":
    main()
