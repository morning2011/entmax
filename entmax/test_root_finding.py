import pytest
from itertools import product
from functools import partial

import torch
from torch.autograd import gradcheck

from entmax.root_finding import (sparsemax_bisect, entmax_bisect,
                                 normmax_bisect, budget_bisect)
from entmax.activations import sparsemax, entmax15


# @pytest.mark.parametrize("dim", (0, 1, 2))
# def test_dim(dim, Map):
# for _ in range(10):
# x = torch.randn(5, 6, 7, requires_grad=True, dtype=torch.float64)
# # gradcheck(f, (x,))


def test_sparsemax():
    x = 0.5 * torch.randn(4, 6, dtype=torch.float32)
    p1 = sparsemax(x, 1)
    p2 = sparsemax_bisect(x)
    assert torch.sum((p1 - p2) ** 2) < 1e-7


def test_entmax15():
    x = 0.5 * torch.randn(4, 6, dtype=torch.float32)
    p1 = entmax15(x, 1)
    p2 = entmax_bisect(x, alpha=1.5)
    assert torch.sum((p1 - p2) ** 2) < 1e-7


def test_normmax():
    x = torch.tensor([0, .25, .5, .75, 1], dtype=torch.float32)
    p1 = normmax_bisect(x, alpha=2, dim=0)
    p2 = torch.tensor([0.0000, 0.0239, 0.1746, 0.3254, 0.4761],
                      dtype=torch.float32)
    assert torch.sum((p1 - p2) ** 2) < 1e-7
    p1 = normmax_bisect(x, alpha=1000, dim=0)
    p2 = torch.tensor([0.0000, 0.0000, 0.3330, 0.3334, 0.3336],
                      dtype=torch.float32)
    assert torch.sum((p1 - p2) ** 2) < 1e-7


def test_budget():
    x = torch.tensor([0, .25, .5, .75, 1], dtype=torch.float32)
    p1 = budget_bisect(x, budget=2, dim=0)
    p2 = torch.tensor([0.0000, 0.1250, 0.3750, 0.6250, 0.8750],
                      dtype=torch.float32)
    assert torch.sum((p1 - p2) ** 2) < 1e-7
    p1 = budget_bisect(2*x, budget=3, dim=0)
    p2 = torch.tensor([0.0000, 0.2500, 0.7500, 1.0000, 1.0000],
                      dtype=torch.float32)
    assert torch.sum((p1 - p2) ** 2) < 1e-7
    for c in (1, 2, 3, 4, 5):
        p1 = budget_bisect(c*x, budget=1, dim=0)
        p2 = sparsemax(c*x, dim=0)
        assert torch.sum((p1 - p2) ** 2) < 1e-7


def test_sparsemax_grad():
    x = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    gradcheck(sparsemax_bisect, (x,), eps=1e-5)


@pytest.mark.parametrize("alpha", (0.2, 0.5, 0.75, 1.2, 1.5, 1.75, 2.25))
def test_entmax_grad(alpha):
    alpha = torch.tensor(alpha, dtype=torch.float64, requires_grad=True)
    x = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    gradcheck(entmax_bisect, (x, alpha), eps=1e-5)


@pytest.mark.parametrize("alpha", (1.2, 1.5, 2, 5, 10))
def test_normmax_grad(alpha):
    alpha = torch.tensor(alpha, dtype=torch.float64)
    x = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    gradcheck(normmax_bisect, (x, alpha), eps=1e-5)


@pytest.mark.parametrize("k", (0.5, 1.5, 2.5, 3.5, 4.5, 5.5))
def test_budget_grad(k):
    k = torch.tensor(k, dtype=torch.float64, requires_grad=True)
    x = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    gradcheck(budget_bisect, (x, k), eps=1e-5)


def test_entmax_correct_multiple_alphas():
    n = 4
    x = torch.randn(n, 6, dtype=torch.float64, requires_grad=True)
    alpha = 0.05 + 2.5*torch.rand((n, 1), dtype=torch.float64, requires_grad=True)

    p1 = entmax_bisect(x, alpha)
    p2_ = [
        entmax_bisect(x[i].unsqueeze(0), alpha[i].item()).squeeze()
        for i in range(n)
    ]
    p2 = torch.stack(p2_)

    assert torch.allclose(p1, p2)


def test_entmax_grad_multiple_alphas():

    n = 4
    x = torch.randn(n, 6, dtype=torch.float64, requires_grad=True)
    alpha = 0.05 + 2.5*torch.rand((n, 1), dtype=torch.float64, requires_grad=True)
    gradcheck(entmax_bisect, (x, alpha), eps=1e-5)


def test_normmax_grad_multiple_alphas():
    n = 4
    x = torch.randn(n, 6, dtype=torch.float64, requires_grad=True)
    alpha = 1 + 2.5*torch.rand((n, 1), dtype=torch.float64)
    gradcheck(normmax_bisect, (x, alpha), eps=1e-5)


def test_budget_grad_multiple_k():
    n = 4
    x = torch.randn(n, 6, dtype=torch.float64, requires_grad=True)
    k = 6 * torch.rand((n, 1), dtype=torch.float64, requires_grad=True)
    gradcheck(budget_bisect, (x, k), eps=1e-5)


def test_budget_output_feasible():
    # Every selection stays in [0, 1] and each row spends exactly its quota.
    torch.manual_seed(0)
    x = torch.randn(5, 7, dtype=torch.float64)
    for k in (0.0, 0.3, 1.0, 2.7, 4.0, 6.9, 7.0):
        p = budget_bisect(x, budget=k, dim=-1)
        assert torch.all(p >= 0) and torch.all(p <= 1)
        assert torch.allclose(p.sum(dim=-1),
                              torch.full((5,), k, dtype=torch.float64),
                              atol=1e-8)


def test_budget_budget_grad_analytic():
    # Explicit finite-difference check of the budget derivative itself,
    # in double precision, inside the smooth region.
    torch.manual_seed(1)
    x = torch.randn(4, 6, dtype=torch.float64)
    k = torch.tensor(2.3, dtype=torch.float64, requires_grad=True)
    p = budget_bisect(x, k)
    g = torch.autograd.grad(p.sum(), k)[0]

    eps = 1e-6
    p_plus = budget_bisect(x, k.detach() + eps)
    p_minus = budget_bisect(x, k.detach() - eps)
    fd = (p_plus.sum() - p_minus.sum()) / (2 * eps)

    assert abs(g.item() - fd.item()) < 1e-5


def test_budget_shared_budget_accumulates():
    # A scalar budget shared by several rows/users must receive the sum of
    # every row's individual gradient contribution.
    torch.manual_seed(2)
    n, d = 5, 8
    x = torch.randn(n, d, dtype=torch.float64)
    k_shared = torch.tensor(3.2, dtype=torch.float64, requires_grad=True)
    p = budget_bisect(x, k_shared)
    g_shared = torch.autograd.grad(p.sum(), k_shared)[0]

    g_rows = []
    for i in range(n):
        ki = torch.tensor(3.2, dtype=torch.float64, requires_grad=True)
        pi = budget_bisect(x[i:i + 1], ki)
        g_rows.append(torch.autograd.grad(pi.sum(), ki)[0])
    assert torch.allclose(g_shared, torch.stack(g_rows).sum(), atol=1e-10)


def test_budget_batch_composition_invariant():
    # Adding/removing rows or changing the selection axis must not change
    # the selection (nor its derivatives) of any individual sample.
    torch.manual_seed(3)
    d = 6
    x1 = torch.randn(d, dtype=torch.float64)
    x2 = torch.randn(3, d, dtype=torch.float64)
    k = 2.4

    p_single = budget_bisect(x1, budget=k, dim=0)
    p_batch = budget_bisect(torch.stack([x1] + list(x2)), budget=k, dim=-1)
    assert torch.allclose(p_single, p_batch[0], atol=1e-12)

    # same, but normalizing along axis 0 with one column per sample
    xt = torch.stack([x1] + list(x2)).t()
    p_axis0 = budget_bisect(xt, budget=k, dim=0)
    assert torch.allclose(p_axis0[:, 0], p_single, atol=1e-12)

    x1g = x1.clone().requires_grad_(True)
    kg = torch.tensor(k, dtype=torch.float64, requires_grad=True)
    pg = budget_bisect(x1g, kg, dim=0)
    gx1, gk1 = torch.autograd.grad(pg.sum(), (x1g, kg))

    xbg = xt.clone().requires_grad_(True)
    kbg = torch.tensor(k, dtype=torch.float64, requires_grad=True)
    pbg = budget_bisect(xbg, kbg, dim=0)
    gxb, gkb = torch.autograd.grad(pbg[:, 0].sum(), (xbg, kbg))
    assert torch.allclose(gx1, gxb[:, 0], atol=1e-10)
    assert abs(gk1.item() - gkb.item()) < 1e-10


def test_budget_boundary_finite():
    # Legal budgets 0 <= k <= d always yield finite outputs and gradients,
    # including the pure k-subset cases where the active set is empty.
    torch.manual_seed(4)
    d = 6
    x = torch.randn(4, d, dtype=torch.float64, requires_grad=True)
    for k in (0.0, 1.0, 3.0, 6.0):
        kg = torch.tensor(k, dtype=torch.float64, requires_grad=True)
        p = budget_bisect(x, kg)
        assert torch.isfinite(p).all()
        gx, gk = torch.autograd.grad(p.sum(), (x, kg))
        assert torch.isfinite(gx).all() and torch.isfinite(gk).all()


def test_budget_float32_feasible():
    torch.manual_seed(5)
    x = torch.randn(4, 20, dtype=torch.float32)
    k = torch.tensor(7.3, dtype=torch.float32)
    p = budget_bisect(x, k)
    assert torch.all(p >= 0) and torch.all(p <= 1)
    err = (p.sum(dim=-1) - k).abs().max().item()
    assert err < 1e-5


def test_budget_no_budget_grad_preserves_input_grad():
    # Calls that only differentiate w.r.t. the input keep their old meaning,
    # including a plain (non-tensor) budget argument.
    torch.manual_seed(6)
    x = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    p = budget_bisect(x, 2.5)
    (gx,) = torch.autograd.grad(p.sum(), x)
    assert torch.isfinite(gx).all()

    x2 = x.detach().clone().requires_grad_(True)
    k_const = torch.tensor(2.5, dtype=torch.float64)  # requires_grad=False
    p2 = budget_bisect(x2, k_const)
    (gx2,) = torch.autograd.grad(p2.sum(), x2)
    assert torch.allclose(gx, gx2)
    assert k_const.grad is None


@pytest.mark.parametrize("dim", (0, 1, 2, 3))
def test_arbitrary_dimension(dim):
    shape = [3, 4, 2, 5]
    X = torch.randn(*shape, dtype=torch.float64)

    alpha_shape = shape
    alpha_shape[dim] = 1

    alphas = 0.05 + 2.5*torch.rand(alpha_shape, dtype=torch.float64)

    P = entmax_bisect(X, alpha=alphas, dim=dim)

    ranges = [
        list(range(k)) if i != dim else [slice(None)]
        for i, k in enumerate(shape)
    ]

    for ix in product(*ranges):
        x = X[ix].unsqueeze(0)
        alpha = alphas[ix].item()
        p_true = entmax_bisect(x, alpha=alpha, dim=-1)
        assert torch.allclose(P[ix], p_true)


@pytest.mark.parametrize("dim", (0, 1, 2, 3))
def test_arbitrary_dimension_grad(dim):
    shape = [3, 4, 2, 5]

    alpha_shape = shape
    alpha_shape[dim] = 1

    f = partial(entmax_bisect, dim=dim)

    X = torch.randn(*shape, dtype=torch.float64, requires_grad=True)
    alphas = 0.05 + 2.5*torch.rand(
        alpha_shape, dtype=torch.float64, requires_grad=True
    )
    gradcheck(f, (X, alphas), eps=1e-5)
