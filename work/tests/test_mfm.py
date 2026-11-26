"""Masked feature modelling (cardiac/mfm.py): masks, leakage, loss, and the block hand-over to train.py."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac.mfm import MFM, block_state_dict, extend_to_copies, load_block, span_mask, stream_layer_norm  # noqa: E402
from cardiac.models import FeatModel  # noqa: E402

KINDS = [("sync", 2, {"clock": "fixed", "conv_pad": "replicate", "d_state": 8}), ("mamba", 2, {"expand": 1}),
         ("bigru", 2, {}), ("sync", 1, {"clock": "fixed", "streams": 4})]


def clip(B=3, T=32, d=4 * 12, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = torch.randn(B, T, d, generator=g)
    idx = torch.arange(T).repeat(B, 1) * 2
    return f, torch.ones(B, T, dtype=torch.bool), idx


class TestMasks(unittest.TestCase):
    def test_exact_ratio_and_determinism(self):
        m = span_mask(64, 32, 0.5, 4, torch.Generator().manual_seed(1))
        self.assertTrue((m.sum(1) == 16).all())
        self.assertTrue(torch.equal(m, span_mask(64, 32, 0.5, 4, torch.Generator().manual_seed(1))))
        self.assertFalse(torch.equal(m, span_mask(64, 32, 0.5, 4, torch.Generator().manual_seed(2))))

    def test_spans_are_contiguous(self):
        m = span_mask(200, 32, 0.5, 4, torch.Generator().manual_seed(0)).int()
        # runs of masked positions (cyclically: the slot grid wraps around the clip) are multiples of the span
        for row in m:
            r = torch.roll(row, -int(torch.nonzero(row == 0)[0]))       # start at a visible position
            runs = [len(s) for s in "".join(map(str, r.tolist())).split("0") if s]
            self.assertTrue(all(L % 4 == 0 for L in runs), runs)

    def test_never_all_masked(self):
        m = span_mask(50, 10, 0.95, 4, torch.Generator().manual_seed(0))
        self.assertTrue((m.sum(1) < 10).all() and (m.sum(1) > 0).all())

    def test_padding_copies_are_masked(self):
        idx = torch.tensor([[0, 2, 4, 6, 0, 2, 4, 6]])                  # loop padding repeats frames
        m = torch.tensor([[False, True, False, False, False, False, False, False]])
        e = extend_to_copies(m, idx)
        self.assertEqual(e[0].nonzero().flatten().tolist(), [1, 5])

    def test_stream_layer_norm(self):
        f = torch.randn(2, 5, 4 * 6) * torch.tensor([1.0, 10.0, 100.0, 1000.0]).repeat_interleave(6)
        y = stream_layer_norm(f, 4).unflatten(-1, (4, 6))
        self.assertTrue(torch.allclose(y.mean(-1), torch.zeros(2, 5, 4), atol=1e-5))
        self.assertTrue(torch.allclose(y.std(-1, unbiased=False), torch.ones(2, 5, 4), atol=1e-3))


class TestMFM(unittest.TestCase):
    def test_masked_content_is_invisible(self):
        """Changing the features of masked frames changes nothing the block sees."""
        for kind, nl, kw in KINDS:
            torch.manual_seed(0)
            mfm = MFM(FeatModel(kind, 48, 16, nl, kw), 48, n_streams=4).eval()
            f, valid, idx = clip()
            m = span_mask(3, 32, 0.5, 4, torch.Generator().manual_seed(0))
            g = f.clone()
            g[m] = torch.randn(int(m.sum()), 48) * 5
            a, b = mfm(f, valid, idx, mask=m), mfm(g, valid, idx, mask=m)
            self.assertTrue(torch.allclose(a["pred"], b["pred"], atol=1e-5), kind)
            self.assertFalse(torch.allclose(a["loss"], b["loss"]), kind)   # the target did change

    def test_loss_counts_masked_real_frames_only(self):
        torch.manual_seed(0)
        mfm = MFM(FeatModel("sync", 48, 16, 1, {"clock": "fixed"}), 48, n_streams=4).eval()
        f, valid, idx = clip(B=2)
        valid[:, 24:] = False
        m = span_mask(2, 32, 0.5, 4, torch.Generator().manual_seed(3))
        out = mfm(f, valid, idx, mask=m)
        tgt = stream_layer_norm(f, 4)
        use = out["mask"] & valid
        ref = (out["pred"] - tgt).pow(2).mean(-1)[use].mean()
        self.assertTrue(torch.allclose(out["loss"], ref, atol=1e-6))
        self.assertLess(float(out["base"]), 10.0)

    def test_gradients_reach_block_not_head(self):
        for kind, nl, kw in KINDS:
            torch.manual_seed(0)
            fm = FeatModel(kind, 48, 16, nl, kw)
            mfm = MFM(fm, 48, n_streams=4).train()
            f, valid, idx = clip()
            mfm(f, valid, idx, gen=torch.Generator().manual_seed(0))["loss"].backward()
            self.assertTrue(all(p.grad is None for p in fm.head.parameters()), kind)
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in fm.temporal.parameters()), kind)
            self.assertIsNotNone(mfm.mask_vec.grad)
            self.assertEqual({id(p) for p in mfm.trainable()} & {id(p) for p in fm.head.parameters()}, set())

    def test_clip_clock_refused(self):
        for clock in ("hr", "mix", "tempered"):
            with self.assertRaises(AssertionError):
                MFM(FeatModel("sync", 48, 16, 1, {"clock": clock}), 48, n_streams=4)

    def test_block_hand_over(self):
        """What train.py --init-block loads: every block key, nothing of the head."""
        for kind, nl, kw in KINDS:
            torch.manual_seed(0)
            src = FeatModel(kind, 48, 16, nl, kw)
            torch.manual_seed(1)
            dst = FeatModel(kind, 48, 16, nl, kw)
            head0 = {k: v.clone() for k, v in dst.state_dict().items() if k.startswith("head.")}
            r = dst.load_state_dict(block_state_dict(src.state_dict()), strict=False)
            self.assertEqual(r.unexpected_keys, [])
            self.assertTrue(r.missing_keys and all(k.startswith("head.") for k in r.missing_keys), r.missing_keys)
            for k, v in src.state_dict().items():
                if k.startswith(("temporal.", "fuse.")):
                    self.assertTrue(torch.equal(dst.state_dict()[k], v), k)
            for k, v in head0.items():
                self.assertTrue(torch.equal(dst.state_dict()[k], v), k)

    def test_load_block_refuses_other_fold_or_config(self):
        from scripts.train import get_args
        argv = ["--run", "x", "--temporal", "sync", "--n-layers", "1", "--temporal-kw", "clock=fixed",
                "--features", "panecho_s3", "--d-model", "16", "--fold", "0", "--inner-frac", "0.1"]
        a = get_args(argv)
        src = {"model": FeatModel("sync", 48, 16, 1, {"clock": "fixed"}).state_dict(), "args": dict(vars(a))}
        load_block(FeatModel("sync", 48, 16, 1, {"clock": "fixed"}), src, a)          # same settings: loads
        for k, v in (("fold", 1), ("inner_frac", 0.0), ("fold_seed", 1), ("n_layers", 2), ("T", 64)):
            bad = {**src, "args": {**src["args"], k: v}}
            with self.assertRaises(ValueError, msg=k):
                load_block(FeatModel("sync", 48, 16, 1, {"clock": "fixed"}), bad, a)


if __name__ == "__main__":
    unittest.main()
