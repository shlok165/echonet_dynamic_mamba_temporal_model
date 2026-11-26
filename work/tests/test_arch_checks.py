"""A20 item 3 architecture checks: Mamba-3 exponential-trapezoidal discretisation (sync disc=trap) and the
final-state readout (FeatModel pool=final). CPU only."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac.models import FeatModel, count_params  # noqa: E402
from cardiac.sync import SyncMixer, ssd_core  # noqa: E402


def _inputs(Bsz=2, T=7, H=3, P=4, N=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(Bsz, T, H, P, generator=g, dtype=torch.float64)
    dt = torch.rand(Bsz, T, 2 * H, generator=g, dtype=torch.float64) * 0.5 + 0.05
    A = -torch.rand(2 * H, generator=g, dtype=torch.float64) * 2 - 0.1
    Bs = torch.randn(Bsz, T, 2, N, generator=g, dtype=torch.float64)
    Cs = torch.randn(Bsz, T, 2, N, generator=g, dtype=torch.float64)
    D = torch.randn(H, generator=g, dtype=torch.float64)
    lam = torch.rand(Bsz, T, 2 * H, generator=g, dtype=torch.float64)
    return x, dt, A, Bs, Cs, D, lam


def _loop(x, dt, A, Bs, Cs, D, lam):
    """Explicit recurrences of trap_weights' docstring (forward inclusive, backward exclusive of s = t)."""
    Bsz, T, H, P = x.shape
    y = torch.zeros_like(x)
    for h in range(H):
        for d, hh in ((0, h), (1, H + h)):
            a = torch.exp(dt[..., hh] * A[hh])                       # (B, T)
            gam, bet = lam[..., hh] * dt[..., hh], (1 - lam[..., hh]) * dt[..., hh] * a
            Bd, Cd = Bs[:, :, d], Cs[:, :, d]
            st = torch.zeros(Bsz, Bs.shape[-1], P, dtype=x.dtype)
            ts = range(T) if d == 0 else range(T - 1, -1, -1)
            for t in ts:
                u = torch.einsum("bn,bp->bnp", Bd[:, t], x[:, t, h])
                if d == 0:
                    st = a[:, t, None, None] * st + gam[:, t, None, None] * u
                    if t > 0:
                        st = st + bet[:, t, None, None] * torch.einsum("bn,bp->bnp", Bd[:, t - 1], x[:, t - 1, h])
                    y[:, t, h] += torch.einsum("bn,bnp->bp", Cd[:, t], st)
                else:
                    prev = a[:, t, None, None] * st
                    if t < T - 1:
                        prev = prev + bet[:, t, None, None] * torch.einsum("bn,bp->bnp", Bd[:, t + 1], x[:, t + 1, h])
                    y[:, t, h] += torch.einsum("bn,bnp->bp", Cd[:, t], prev)
                    st = prev + gam[:, t, None, None] * u
        y[:, :, h] += D[h] * x[:, :, h]
    return y


def test_trap_matches_explicit_recurrence():
    x, dt, A, Bs, Cs, D, lam = _inputs()
    assert torch.allclose(ssd_core(x, dt, A, Bs, Cs, D, lam), _loop(x, dt, A, Bs, Cs, D, lam), atol=1e-10)


def test_trap_with_lambda_one_is_euler():
    x, dt, A, Bs, Cs, D, lam = _inputs(seed=1)
    one = torch.ones_like(lam)
    assert torch.allclose(ssd_core(x, dt, A, Bs, Cs, D, one), ssd_core(x, dt, A, Bs, Cs, D), atol=1e-10)
    assert torch.allclose(_loop(x, dt, A, Bs, Cs, D, one), ssd_core(x, dt, A, Bs, Cs, D), atol=1e-10)


def test_trap_mixer_keeps_seeded_init_and_runs():
    torch.manual_seed(0)
    e = SyncMixer(64, d_state=8)
    torch.manual_seed(0)
    t = SyncMixer(64, d_state=8, disc="trap")
    se, st = e.state_dict(), t.state_dict()
    assert set(st) - set(se) == {"lam_proj.weight", "lam_proj.bias"}
    assert all(torch.equal(se[k], st[k]) for k in se)
    assert (t.lam_proj.weight == 0).all() and (t.lam_proj.bias == 0).all()   # l = 0.5 at init
    u = torch.randn(2, 9, 64)
    out = t(u, omega=torch.full((2,), 0.3))
    assert out.shape == u.shape and torch.isfinite(out).all()
    out.sum().backward()
    assert t.lam_proj.weight.grad is not None


def test_final_readout_head_and_default_unchanged():
    kw = {"clock": "fixed", "conv_pad": "replicate", "d_state": 8}
    torch.manual_seed(0)
    base = FeatModel("sync", d_in=32, d_model=64, n_layers=1, temporal_kw=dict(kw))
    torch.manual_seed(0)
    fin = FeatModel("sync", d_in=32, d_model=64, n_layers=1, temporal_kw=dict(kw, pool="final"))
    assert base.head[0].in_features == 64 and fin.head[0].in_features == 3 * 64
    assert count_params(fin) - count_params(base) == 2 * 64 * 64
    sb, sf = base.state_dict(), fin.state_dict()
    assert all(torch.equal(sb[k], sf[k]) for k in sb if not k.startswith("head."))
    v = torch.randn(2, 10, 32)
    valid = torch.ones(2, 10, dtype=torch.bool)
    valid[1, 6:] = False
    out = fin(v, valid)["ef"]
    assert out.shape == (2,) and torch.isfinite(out).all()


class ArchChecks(__import__("unittest").TestCase):
    test_trap_matches_explicit_recurrence = staticmethod(test_trap_matches_explicit_recurrence)
    test_trap_with_lambda_one_is_euler = staticmethod(test_trap_with_lambda_one_is_euler)
    test_trap_mixer_keeps_seeded_init_and_runs = staticmethod(test_trap_mixer_keeps_seeded_init_and_runs)
    test_final_readout_head_and_default_unchanged = staticmethod(test_final_readout_head_and_default_unchanged)
