"""Masked feature modelling (MFM): self-supervised pretraining of a temporal block on cached frozen features.

Post-talk plan, analysis_plan.md A17. A fraction of the frame positions of each training clip is replaced by one
learned mask vector (in input-feature space), in contiguous spans; the temporal block runs on the masked clip and a
linear head on its per-frame output reconstructs the masked frames' features. Only the block (and the stream fusion /
grid adapter, if the model has them) is kept for fine-tuning; the mask vector and the reconstruction head are thrown
away and the EF head starts from scratch (train.py --init-block). No labels: EF, ED/ES are never read.

Span length matters with the multi-rate input: the widest 3-frame stack (spacing 4) at clip position t contains video
frames t*stride +- 4, so a neighbouring unmasked position can see part of a masked frame through its stack. A span of
4 positions at stride 2 covers 8 video frames, so the middle of each span is not visible through any neighbour.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

BLOCK_PREFIXES = ("temporal.", "fuse.", "grid.")     # the parts of a FeatModel that MFM trains and train.py loads
CLIP_CLOCKS = ("hr", "mix", "tempered")              # sync clocks computed from the (here masked) input features


def span_mask(B: int, T: int, ratio: float, span: int, gen: torch.Generator | None = None) -> torch.Tensor:
    """(B, T) bool: round(ratio * T / span) spans of `span` positions, chosen without replacement among the
    ceil(T / span) span slots, with the slot grid shifted by a random offset per clip. When span divides T exactly
    round(ratio * T / span) * span positions are masked in every clip."""
    assert 0 < ratio < 1 and span >= 1
    nb = -(-T // span)
    k = min(nb - 1, max(1, round(ratio * T / span)))     # always leave at least one span visible
    pick = torch.rand(B, nb, generator=gen).argsort(1)[:, :k]
    slots = torch.zeros(B, nb, dtype=torch.bool).scatter_(1, pick, True)
    base = slots.repeat_interleave(span, 1)                                          # (B, nb * span)
    off = torch.randint(0, span, (B, 1), generator=gen)
    pos = (torch.arange(T)[None] + off) % base.shape[1]
    return base.gather(1, pos)


def extend_to_copies(mask: torch.Tensor, frame_idx: torch.Tensor) -> torch.Tensor:
    """Also mask every position that shows the same video frame as a masked position (loop padding repeats frames),
    so a padding copy cannot reveal a masked frame."""
    same = frame_idx[:, :, None] == frame_idx[:, None, :]                           # (B, T, T)
    return (same & mask[:, None, :].to(same.device)).any(-1)


def stream_layer_norm(f: torch.Tensor, n_streams: int) -> torch.Tensor:
    """Reconstruction target: each of the n_streams equal-width streams layer-normalised on its own (no parameters),
    so no stream dominates the loss by its scale."""
    x = f.float().unflatten(-1, (n_streams, -1))
    return F.layer_norm(x, x.shape[-1:]).flatten(-2)


def block_state_dict(sd: dict) -> dict:
    """The block part of a FeatModel state dict (what train.py --init-block loads)."""
    return {k: v for k, v in sd.items() if k.startswith(BLOCK_PREFIXES)}


# a pretrained block may only start a fine-tuning run with the same model, input and TRAIN subset: a block pretrained
# with another fold held out has seen this run's held-out (or inner) videos
MATCH_KEYS = ("temporal", "d_model", "n_layers", "temporal_kw", "features", "aux_features", "T", "stride", "pad",
              "fold", "n_folds", "fold_seed", "inner_frac")


def load_block(model: nn.Module, src: dict, args) -> None:
    """train.py --init-block: check src["args"] (a pretrain_mfm.py checkpoint) against the fine-tuning args, then
    load the block into `model`; the EF head keeps its fresh initialisation."""
    for k in MATCH_KEYS:
        if src["args"][k] != getattr(args, k):
            raise ValueError(f"--init-block: {k} {src['args'][k]!r} (pretraining) != {getattr(args, k)!r}")
    r = model.load_state_dict(block_state_dict(src["model"]), strict=False)
    if r.unexpected_keys or any(k.startswith(BLOCK_PREFIXES) for k in r.missing_keys):
        raise ValueError(f"--init-block: unexpected {r.unexpected_keys}, missing {r.missing_keys}")


class MFM(nn.Module):
    """Wraps a FeatModel (cardiac.models) for masked feature modelling. The FeatModel's EF head is not used."""

    def __init__(self, feat_model: nn.Module, d_in: int, n_streams: int = 1, ratio: float = 0.5, span: int = 4):
        super().__init__()
        assert feat_model.grid is None, "MFM on spatial-grid caches is not implemented"
        assert d_in % n_streams == 0, (d_in, n_streams)
        clock = getattr(feat_model.temporal, "clock", None)
        assert clock not in CLIP_CLOCKS, f"sync clock={clock!r} reads the masked input; use fixed / none / learned"
        self.fm, self.n_streams, self.ratio, self.span = feat_model, n_streams, ratio, span
        self.mask_vec = nn.Parameter(torch.zeros(d_in))
        d_out = getattr(feat_model.temporal, "out_dim", None) or feat_model.head[0].in_features
        self.recon = nn.Linear(d_out, d_in)

    def trainable(self):
        """Parameters MFM trains: the block (+ fusion), the mask vector, the reconstruction head (not the EF head)."""
        return [p for n, p in self.named_parameters() if not n.startswith("fm.head.")]

    def forward(self, video, valid, frame_idx, gen=None, mask=None):
        """Returns dict(loss, base, mask). base = loss of predicting every masked frame by the mean of the clip's
        visible frames (a trivial reference: loss / base < 1 means the block uses the temporal context)."""
        f = video.float()
        B, T, _ = f.shape
        if mask is None:
            mask = span_mask(B, T, self.ratio, self.span, gen)
        mask = extend_to_copies(mask.to(f.device), frame_idx.to(f.device))
        x = torch.where(mask[..., None], self.mask_vec.to(f.dtype), f)
        x = self.fm.in_drop(x)
        z = self.fm.temporal(self.fm.fuse(x) if self.fm.fuse is not None else x)
        pred = self.recon(z).float()
        tgt = stream_layer_norm(f, self.n_streams).detach()
        use = mask & valid.to(f.device).bool()
        err = (pred - tgt).pow(2).mean(-1)                                           # (B, T)
        n = use.sum().clamp_min(1)
        vis = (~mask & valid.to(f.device).bool()).float()[..., None]
        mean_vis = (tgt * vis).sum(1, keepdim=True) / vis.sum(1, keepdim=True).clamp_min(1)
        base = (mean_vis - tgt).pow(2).mean(-1)
        return {"loss": (err * use).sum() / n, "base": ((base * use).sum() / n).detach(), "mask": mask,
                "pred": pred.detach()}
