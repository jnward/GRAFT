"""Unit tests for SplitMomentAdamW.

Pins two properties:
  (1) When the pre-routing gradient equals .grad, SplitMomentAdamW reproduces
      torch.optim.AdamW bit-for-bit (it's a strict generalization).
  (2) The second moment v is driven by ._pre_routing_grad, not .grad — verified
      by hand against the closed-form first step.
"""

import math
import os
import sys

import torch
from torch.optim import AdamW

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from split_moment import SplitMomentAdamW, clip_pre_routing_grads_  # noqa: E402


def _run(opt_cls, *, split, steps=6, seed=0):
    torch.manual_seed(seed)
    p = torch.nn.Parameter(torch.randn(5, 4))
    opt = opt_cls([p], lr=3e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.02)
    torch.manual_seed(seed + 1)
    for _ in range(steps):
        opt.zero_grad()
        g = torch.randn(5, 4)
        p.grad = g.clone()
        if split:
            p._pre_routing_grad = g.clone()  # pre == post -> must equal AdamW
        opt.step()
    return p.detach().clone()


def test_matches_adamw_when_pre_equals_post():
    a = _run(AdamW, split=False)
    b = _run(SplitMomentAdamW, split=True)
    torch.testing.assert_close(a, b, rtol=0, atol=1e-6)


def test_v_uses_pre_routing_grad():
    # One step, no weight decay: closed form is checkable by hand.
    torch.manual_seed(3)
    p = torch.nn.Parameter(torch.randn(3, 3))
    p0 = p.detach().clone()
    lr, b1, b2, eps = 1e-2, 0.9, 0.999, 1e-8
    opt = SplitMomentAdamW([p], lr=lr, betas=(b1, b2), eps=eps, weight_decay=0.0)
    g_m = torch.randn(3, 3)          # routed grad -> first moment
    g_v = torch.randn(3, 3) * 5.0    # pre-routing grad -> second moment (different)
    opt.zero_grad()
    p.grad = g_m.clone()
    p._pre_routing_grad = g_v.clone()
    opt.step()

    # Hand-computed AdamW step with m<-g_m, v<-g_v:
    m = (1 - b1) * g_m
    v = (1 - b2) * (g_v * g_v)
    mhat = m / (1 - b1)
    vhat = v / (1 - b2)
    expected = p0 - lr * mhat / (vhat.sqrt() + eps)
    torch.testing.assert_close(p.detach(), expected, rtol=0, atol=1e-6)

    # And it must DIFFER from the all-g_m optimizer (v from g_m), proving v used g_v.
    torch.manual_seed(3)
    p2 = torch.nn.Parameter(p0.clone())
    opt2 = SplitMomentAdamW([p2], lr=lr, betas=(b1, b2), eps=eps, weight_decay=0.0)
    p2.grad = g_m.clone()
    p2._pre_routing_grad = g_m.clone()
    opt2.step()
    assert (p2.detach() - p.detach()).abs().max() > 1e-5


def test_clip_matches_dotgrad_clip():
    # The pre-routing grad (v) must be scaled by the EXACT same coefficient that
    # torch.nn.utils.clip_grad_norm_ applies to .grad (m), so clipping is one
    # shared event across both moments.
    from torch.nn.utils import clip_grad_norm_
    torch.manual_seed(5)
    p = torch.nn.Parameter(torch.randn(10, 10))
    g_post = torch.randn(10, 10) * 4.0   # large norm -> clip bites
    g_pre = torch.randn(10, 10) * 4.0    # different gradient for v
    p.grad = g_post.clone()
    p._pre_routing_grad = g_pre.clone()
    max_norm = 1.0

    before = p.grad.clone()
    total_norm = clip_grad_norm_([p], max_norm)         # clips .grad in place
    applied_to_grad = (p.grad / before).flatten()[0].item()
    assert applied_to_grad < 1.0, "clip did not engage; pick a larger grad"

    coef = clip_pre_routing_grads_([{"params": [p]}], max_norm, total_norm)
    # recomputed coef == coef torch applied to .grad
    assert abs(coef - applied_to_grad) < 1e-6, (coef, applied_to_grad)
    torch.testing.assert_close(p._pre_routing_grad, g_pre * applied_to_grad,
                               rtol=0, atol=1e-6)


def test_clip_noop_when_under_threshold():
    p = torch.nn.Parameter(torch.zeros(4))
    p.grad = torch.full((4,), 0.01)
    p._pre_routing_grad = torch.full((4,), 0.01)
    pre = p._pre_routing_grad.clone()
    # tiny norm, max_norm large -> coef would be >1 -> no scaling
    coef = clip_pre_routing_grads_([{"params": [p]}], max_norm=1.0,
                                   total_norm=torch.tensor(0.02))
    assert coef is None
    torch.testing.assert_close(p._pre_routing_grad, pre, rtol=0, atol=0)


# bf16 parameters (the Countdown recipe: bf16=True, lr 5e-4/3, betas (0.9, 0.99),
# wd 0.1). A separate in-place p.mul_(1 - lr*wd) on a bf16 tensor rounds back to
# p whenever lr*wd is below half a bf16 ulp (2**-9), so weight decay was dropped
# entirely. Folding it into the one fp32 update, as torch's fused AdamW does,
# lets it act through the step's rounding, so with .grad == _pre_routing_grad
# SplitMomentAdamW again matches the fused AdamW the single-policy runs use.
_CD_LR, _CD_WD, _CD_BETAS = 5e-4 / 3, 0.1, (0.9, 0.99)


def _bf16_run(opt_factory, wd, steps):
    torch.manual_seed(0)
    w = torch.empty(64, 256)
    torch.nn.init.kaiming_uniform_(w, a=math.sqrt(5))
    p = torch.nn.Parameter(w.to(torch.bfloat16))
    opt = opt_factory(p, wd)
    g = torch.Generator().manual_seed(1)
    for _ in range(steps):
        gr = (torch.randn(p.shape, generator=g) * 1e-3).to(torch.bfloat16)
        p.grad = gr
        p._pre_routing_grad = gr.clone()
        opt.step()
    return p.detach().float()


def _split(p, wd):
    return SplitMomentAdamW([{"params": [p], "graft_role": "retain"}],
                            lr=_CD_LR, betas=_CD_BETAS, weight_decay=wd)


def _fused(p, wd):
    return AdamW([p], lr=_CD_LR, betas=_CD_BETAS, weight_decay=wd, fused=True)


def test_bf16_weight_decay_takes_effect():
    no_wd = _bf16_run(_split, 0.0, 400)
    wd = _bf16_run(_split, _CD_WD, 400)
    assert not torch.equal(no_wd, wd), "weight decay had no effect on bf16 params"
    assert wd.norm() < no_wd.norm()


def test_bf16_weight_decay_matches_fused_adamw():
    try:
        _fused(torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16)), 0.0)
    except (RuntimeError, ValueError) as e:  # CPU fused AdamW needs a recent torch
        import pytest
        pytest.skip(f"fused AdamW unavailable on CPU: {e}")
    steps = 400
    split = (_bf16_run(_split, _CD_WD, steps).norm()
             / _bf16_run(_split, 0.0, steps).norm()).item()
    fused = (_bf16_run(_fused, _CD_WD, steps).norm()
             / _bf16_run(_fused, 0.0, steps).norm()).item()
    # Same realized decay as fused AdamW (not bitwise: fused keeps denom in fp32).
    assert abs(split - fused) < 0.25 * (1.0 - fused), (split, fused)


if __name__ == "__main__":
    test_matches_adamw_when_pre_equals_post()
    test_v_uses_pre_routing_grad()
    test_clip_matches_dotgrad_clip()
    test_clip_noop_when_under_threshold()
    test_bf16_weight_decay_takes_effect()
    test_bf16_weight_decay_matches_fused_adamw()
    print("PASS ✓")
