"""Regression tests for learnable alpha-entmax near the alpha=1 endpoint.

The unit exponent must recover softmax (to double-precision accuracy), the
forward map and both Jacobians must stay continuous and finite as alpha -> 1,
the alpha-direction gradient must agree with one-sided finite differences to
1e-4, and an alpha shared by several heads/rows must receive the accumulated
gradient.  Ordinary alpha values keep the behaviour covered by
``test_root_finding.py``.
"""

import pytest
import torch
from torch.nn.functional import softmax
from torch.autograd import grad, gradcheck

from entmax.root_finding import entmax_bisect

DT = torch.float64


def test_alpha_one_matches_softmax_within_1e_9():
    # The task contract: at alpha == 1 the probabilities agree with softmax
    # to within one part in 1e9 in double precision (in practice exact).
    for seed in range(5):
        torch.manual_seed(seed)
        x = torch.randn(8, 16, dtype=DT)

        p_float = entmax_bisect(x, 1.0, dim=-1)
        p_tensor = entmax_bisect(x, torch.tensor(1.0, dtype=DT), dim=-1)
        ref = softmax(x, dim=-1)

        assert (p_float - ref).abs().max().item() <= 1e-9
        assert (p_tensor - ref).abs().max().item() <= 1e-9
        # The endpoint path calls torch.softmax directly on the same input.
        assert torch.equal(p_tensor, ref)

    x3 = torch.randn(3, 5, 7, dtype=DT)
    for dim in (0, 1, 2):
        p = entmax_bisect(x3, 1.0, dim=dim)
        assert (p - softmax(x3, dim=dim)).abs().max().item() <= 1e-9


@pytest.mark.parametrize("d", [1e-6, 1e-9, 1e-12])
def test_probabilities_continuous_at_endpoint(d):
    torch.manual_seed(7)
    x = torch.randn(5, 10, dtype=DT)
    p0 = entmax_bisect(x, 1.0, n_iter=200)
    pd = entmax_bisect(x, 1.0 + d, n_iter=200)

    assert torch.isfinite(pd).all()
    # dp/d alpha is O(1) near the endpoint; allow a generous linear bound and
    # a small numerical floor.
    assert (pd - p0).abs().max().item() <= 5.0 * d + 1e-10


def test_input_gradient_at_one_matches_softmax_backward():
    torch.manual_seed(3)
    x = torch.randn(4, 9, dtype=DT, requires_grad=True)
    alpha = torch.tensor(1.0, dtype=DT, requires_grad=True)
    dY = torch.randn_like(x)

    p = entmax_bisect(x, alpha)
    ga, gx = grad((p * dY).sum(), [alpha, x])

    assert torch.isfinite(ga).all()
    assert torch.isfinite(gx).all()

    q = softmax(x.detach(), dim=-1)
    gx_softmax = q * (dY - (q * dY).sum(dim=-1, keepdim=True))
    assert (gx - gx_softmax).abs().max().item() < 1e-10


@pytest.mark.parametrize("a", [1.0, 1.0 + 1e-9, 1.0 + 1e-6, 1.0 + 1e-4, 1.01])
def test_alpha_gradient_one_sided_accuracy(a):
    torch.manual_seed(123)
    x = torch.randn(4, 8, dtype=DT)
    v = torch.randn(4, 8, dtype=DT)

    alpha = torch.tensor(a, dtype=DT, requires_grad=True)
    p = entmax_bisect(x, alpha, n_iter=200)
    (ga,) = grad((p * v).sum(), [alpha])
    assert torch.isfinite(ga).all()

    h = 1e-6
    f0 = (entmax_bisect(x, a, n_iter=200) * v).sum()
    fp = (entmax_bisect(x, a + h, n_iter=200) * v).sum()
    fd_one_sided = (fp - f0) / h

    # Task requirement: one-sided exponent-gradient error <= 1e-4.
    assert abs(ga.item() - fd_one_sided.item()) <= 1e-4

    # Our analytic gradient is the exact derivative; cross-check with a
    # central difference (much smaller truncation error).
    fc = (
        (entmax_bisect(x, a + 1e-6, n_iter=200) * v).sum()
        - (entmax_bisect(x, a - 1e-6, n_iter=200) * v).sum()
    ) / (2e-6)
    assert abs(ga.item() - fc.item()) < 1e-7


def test_alpha_endpoint_gradcheck():
    alpha = torch.tensor(1.0, dtype=DT, requires_grad=True)
    x = torch.randn(4, 6, dtype=DT, requires_grad=True)
    gradcheck(entmax_bisect, (x, alpha), eps=1e-5)


def test_shared_alpha_accumulates_across_heads_and_rows():
    torch.manual_seed(7)
    B, H, Q, K = 2, 3, 4, 8
    x = torch.randn(B, H, Q, K, dtype=DT)
    v = torch.randn(B, H, Q, K, dtype=DT)
    alpha_values = [1.0, 1.0 + 1e-7, 1.3]

    # One alpha per head (leaf shape (H,)), broadcast over batch and queries.
    alpha = torch.tensor(alpha_values, dtype=DT, requires_grad=True)
    p = entmax_bisect(x, alpha.view(1, H, 1, 1), dim=-1, n_iter=200)
    (g_alpha,) = grad((p * v).sum(), [alpha])

    reference = torch.zeros(H, dtype=DT)
    for h in range(H):
        for b in range(B):
            for q in range(Q):
                a_hq = torch.tensor(alpha_values[h], dtype=DT, requires_grad=True)
                p_hq = entmax_bisect(x[b, h, q], a_hq, dim=-1, n_iter=200)
                (g_hq,) = grad((p_hq * v[b, h, q]).sum(), [a_hq])
                reference[h] += g_hq.item()

    assert (g_alpha - reference).abs().max().item() < 1e-10


def test_scalar_alpha_at_one_accumulates_over_whole_batch():
    torch.manual_seed(8)
    x = torch.randn(3, 4, 5, dtype=DT)
    v = torch.randn_like(x)

    alpha = torch.tensor(1.0, dtype=DT, requires_grad=True)
    p = entmax_bisect(x, alpha, dim=-1, n_iter=200)
    (g_alpha,) = grad((p * v).sum(), [alpha])
    assert torch.isfinite(g_alpha).all()

    reference = 0.0
    for ix in range(x.shape[0]):
        for iy in range(x.shape[1]):
            a = torch.tensor(1.0, dtype=DT, requires_grad=True)
            p_row = entmax_bisect(x[ix, iy], a, dim=-1, n_iter=200)
            (g_row,) = grad((p_row * v[ix, iy]).sum(), [a])
            reference += g_row.item()

    assert abs(g_alpha.item() - reference) < 1e-10


def test_mixed_alphas_in_one_batch_are_all_finite():
    torch.manual_seed(5)
    H, Q, K = 6, 5, 12
    x = torch.randn(H, Q, K, dtype=DT, requires_grad=True)
    alpha = torch.tensor(
        [[1.0], [1.0 + 1e-9], [1.0 + 1e-6], [1.01], [1.5], [2.0]],
        dtype=DT,
        requires_grad=True,
    )

    # alpha shape (H, 1, 1) broadcasts over queries Q.
    p = entmax_bisect(x, alpha.unsqueeze(1), dim=-1, n_iter=200)
    assert torch.isfinite(p).all()

    dY = torch.randn_like(p)
    g_alpha, g_x = grad((p * dY).sum(), [alpha, x])
    assert torch.isfinite(g_alpha).all()
    assert torch.isfinite(g_x).all()

    # The head whose exponent is exactly 1 is exactly softmax.
    assert (p[0] - softmax(x.detach()[0], dim=-1)).abs().max().item() <= 1e-9


def test_float32_endpoint_is_exact_softmax_and_finite_grad():
    x = torch.randn(3, 7, dtype=torch.float32)
    p = entmax_bisect(x, 1.0)
    assert torch.equal(p, softmax(x, dim=-1))

    alpha = torch.tensor(1.0, dtype=torch.float32, requires_grad=True)
    xg = x.clone().requires_grad_(True)
    p = entmax_bisect(xg, alpha)
    g_alpha, g_x = grad((p * torch.randn_like(p)).sum(), [alpha, xg])
    assert torch.isfinite(g_alpha).all()
    assert torch.isfinite(g_x).all()
