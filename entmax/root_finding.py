"""
Bisection implementation of alpha-entmax (Peters et al., 2019).
Backward pass wrt alpha per (Correia et al., 2019). See
https://arxiv.org/pdf/1905.05702 for detailed description.
"""
# Author: Goncalo M Correia <goncalommac@gmail.com>
# Author: Ben Peters <benzurdopeters@gmail.com>
# Author: Vlad Niculae <vlad@vene.ro>
# Author: Andre Martins <andre.t.martins@gmail.com>

import math

import torch
import torch.nn as nn
from torch.autograd import Function


def _expm1_over_u(u):
    """Compute ``expm1(u) / u`` with the removable singularity at ``u == 0``
    filled in as ``1``.

    The power series is used for small ``|u|`` where the direct quotient would
    lose the leading term to cancellation; the direct quotient is used elsewhere.
    Both branches are evaluated by ``torch.where`` so the caller never sees NaN
    at ``u == 0`` in the selected result.
    """
    u2 = u * u
    series = (
        1.0
        + u / 2.0
        + u2 / 6.0
        + u2 * u / 24.0
        + u2 * u2 / 120.0
        + u2 * u2 * u / 720.0
        + u2 * u2 * u2 / 5040.0
    )
    direct = torch.expm1(u) / u
    return torch.where(u.abs() < 1e-3, series, direct)


def _entmax_bracket_width(eps, log_d):
    """Width of the bisection bracket in the stable ``t`` coordinate.

    With ``eps = alpha - 1`` and the substitution
    ``tau = eps * t - 1`` the lower/upper thresholds map to
    ``t_lo = 0`` and

        W(eps) = (1 - d ** (-eps)) / eps,

    whose continuous limit at ``eps = 0`` is ``log(d)`` (the softmax regime).
    The equivalent form ``W = log(d) * expm1(-eps * log(d)) / (-eps * log(d))``
    is evaluated through :func:`_expm1_over_u` so that ``eps == 0`` is safe.
    """
    u = -eps * log_d
    return log_d * _expm1_over_u(u)


def _stable_entmax_log_p(Xc, eps, t):
    """Logarithm of the unnormalised alpha-entmax component in stable form.

    In the ``t`` coordinate the transform is

        p_i = [1 + eps * (Xc_i - t)]_+ ** (1 / eps),

    so ``log p_i = log1p(eps * (Xc_i - t)) / eps``.  Using ``log1p`` keeps the
    result accurate as ``eps -> 0`` (where the naive ``log(1 + eps*delta) / eps``
    loses the small correction), and the ``eps == 0`` limit is simply
    ``log p_i = Xc_i - t`` (softmax).  Non-active entries (base <= 0) yield
    ``-inf`` and hence ``p_i = 0``.
    """
    delta = Xc - t
    y = eps * delta
    eps_safe = torch.where(eps == 0, torch.ones_like(eps), eps)
    # Clamp at -1: log1p(-1) = -inf marks the zero (inactive) components.
    log_base = torch.log1p(torch.clamp(y, min=-1.0))
    log_p = log_base / eps_safe
    return torch.where(eps == 0, delta, log_p)


class EntmaxBisectFunction(Function):
    @classmethod
    def _gp(cls, x, alpha):
        return x ** (alpha - 1)

    @classmethod
    def _gp_inv(cls, y, alpha):
        return y ** (1 / (alpha - 1))

    @classmethod
    def _p(cls, X, alpha):
        return cls._gp_inv(torch.clamp(X, min=0), alpha)

    @classmethod
    def forward(cls, ctx, X, alpha=1.5, dim=-1, n_iter=50, ensure_sum_one=True):

        if not isinstance(alpha, torch.Tensor):
            alpha = torch.as_tensor(alpha, dtype=X.dtype, device=X.device)

        alpha_shape = list(X.shape)
        alpha_shape[dim] = 1
        alpha = alpha.expand(*alpha_shape)

        if n_iter is None:
            n_iter = 50

        ctx.alpha = alpha
        ctx.dim = dim
        # eps = alpha - 1 is the quantity that becomes singular at alpha = 1;
        # keeping it (instead of alpha itself) lets the backward use stable
        # endpoint-aware formulas.
        eps = alpha - 1.0
        ctx.eps = eps

        d = X.shape[dim]
        log_d = math.log(d)

        # Center the scores along the reduction dimension.  alpha-entmax is
        # translation invariant, and centering keeps every operand O(1) even
        # for large logits (same stability trick as softmax).
        max_val, _ = X.max(dim=dim, keepdim=True)
        Xc = X - max_val

        # Bisection in the stable t coordinate (see _entmax_bracket_width).
        width = _entmax_bracket_width(eps, log_d)
        t_lo = torch.zeros_like(width)
        dm = width

        p_m = None
        for it in range(n_iter):

            dm /= 2
            t_m = t_lo + dm
            log_p_m = _stable_entmax_log_p(Xc, eps, t_m)
            p_m = torch.exp(log_p_m)
            f_m = p_m.sum(dim=dim, keepdim=True) - 1

            mask = (f_m >= 0)
            t_lo = torch.where(mask, t_m, t_lo)

        if ensure_sum_one:
            p_m = p_m / p_m.sum(dim=dim, keepdim=True)

        # Exact unit endpoint: alpha == 1 is softmax.  Replacing the rows whose
        # exponent is exactly 1 with torch.softmax makes the agreement exact
        # (same kernel, bitwise identical) while the stable solver above gives
        # the smooth limit for every alpha != 1 (and the backward supplies the
        # correct derivative at the endpoint).
        endpoint = eps == 0
        if bool(torch.any(endpoint)):
            p_softmax = torch.softmax(X, dim=dim)
            p_m = torch.where(endpoint.expand_as(X), p_softmax, p_m)

        ctx.save_for_backward(p_m)

        return p_m

    @classmethod
    def backward(cls, ctx, dY):
        Y, = ctx.saved_tensors
        eps = ctx.eps
        dim = ctx.dim

        active = Y > 0
        # log(Y) with inactive entries replaced by log(1) = 0, avoiding -inf.
        log_Y = torch.log(torch.where(active, Y, torch.ones_like(Y)))

        # For active components b_i = Y_i**eps = 1 + y_i with
        # y_i = expm1(eps * log Y_i); g_i = Y_i**(1 - eps) = Y_i / b_i.
        eps_log_Y = eps * log_Y
        y = torch.expm1(eps_log_Y)
        gppr = Y * torch.exp(-eps_log_Y)

        # Gradient wrt X: the entmax Jacobian VJP
        #   dX_i = g_i * (dY_i - q),  q = sum_j dY_j g_j / sum_j g_j.
        dX = dY * gppr
        q = dX.sum(dim=dim, keepdim=True) / gppr.sum(dim=dim, keepdim=True)
        dX -= q * gppr

        d_alpha = None
        if ctx.needs_input_grad[1]:

            eps0 = eps == 0

            # Alpha gradient via implicit differentiation of the root, expressed
            # in the stable t coordinate.  With h_i = log p_i = log(1+y_i)/eps
            # and delta_i = (Xc_i - t) = y_i / eps, the derivative holding t
            # fixed is
            #   A_i = d h_i / d eps = N(y_i) / eps**2 = delta_i**2 * R(y_i),
            #   N(y) = y/(1+y) - log1p(y),
            #   R(y) = N(y)/y**2 = -1/2 + (2/3)y - (3/4)y**2 + ...
            # The series form is cancellation-free as y -> 0 (alpha -> 1); the
            # eps == 0 limit is A_i = -(log Y_i)**2 / 2.
            y2 = y * y
            R_series = (
                -0.5
                + (2.0 / 3.0) * y
                - (3.0 / 4.0) * y2
                + (4.0 / 5.0) * y2 * y
                - (5.0 / 6.0) * y2 * y2
                + (6.0 / 7.0) * y2 * y2 * y
                - (7.0 / 8.0) * y2 * y2 * y2
            )
            N = y / (1.0 + y) - torch.log1p(y)
            R_direct = N / y2
            R = torch.where(y.abs() < 0.1, R_series, R_direct)

            eps_safe = torch.where(eps0, torch.ones_like(eps), eps)
            delta = y / eps_safe
            delta = torch.where(eps0, log_Y, delta)

            A = delta * delta * R
            A = torch.where(eps0, -0.5 * log_Y * log_Y, A)
            A = torch.where(active, A, torch.zeros_like(A))

            # Root derivative: t_eps = sum_i Y_i A_i / sum_i g_i, and
            #   d alpha contribution per component = Y_i A_i - t_eps * g_i.
            G = gppr.sum(dim=dim, keepdim=True)
            t_eps = (Y * A).sum(dim=dim, keepdim=True) / G

            d_alpha = (dY * Y * A).sum(dim=dim, keepdim=True)
            d_alpha -= t_eps * (dY * gppr).sum(dim=dim, keepdim=True)

        return dX, d_alpha, None, None, None


# slightly more efficient special case for sparsemax
class SparsemaxBisectFunction(EntmaxBisectFunction):
    @classmethod
    def _gp(cls, x, alpha):
        return x

    @classmethod
    def _gp_inv(cls, y, alpha):
        return y

    @classmethod
    def _p(cls, x, alpha):
        return torch.clamp(x, min=0)

    @classmethod
    def forward(cls, ctx, X, dim=-1, n_iter=50, ensure_sum_one=True):
        return super().forward(
            ctx, X, alpha=2, dim=dim, n_iter=50, ensure_sum_one=True
        )

    @classmethod
    def backward(cls, ctx, dY):
        Y, = ctx.saved_tensors
        gppr = (Y > 0).to(dtype=dY.dtype)
        dX = dY * gppr
        q = dX.sum(ctx.dim) / gppr.sum(ctx.dim)
        q = q.unsqueeze(ctx.dim)
        dX -= q * gppr
        return dX, None, None, None


class NormmaxBisectFunction(Function):
    @classmethod
    def _gp(cls, x, alpha):
        return x ** (alpha - 1)

    @classmethod
    def _gp_inv(cls, y, alpha):
        return y ** (1 / (alpha - 1))

    @classmethod
    def _p(cls, X, alpha):
        return cls._gp_inv(torch.clamp(X, min=0), alpha)

    @classmethod
    def forward(cls, ctx, X, alpha=2, dim=-1, n_iter=50):

        if not isinstance(alpha, torch.Tensor):
            alpha = torch.tensor(alpha, dtype=X.dtype, device=X.device)

        alpha_shape = list(X.shape)
        alpha_shape[dim] = 1
        alpha = alpha.expand(*alpha_shape)

        ctx.alpha = alpha
        ctx.dim = dim
        d = X.shape[dim]

        max_val, _ = X.max(dim=dim, keepdim=True)
        tau_lo = max_val - cls._gp(1, alpha)  # 1
        tau_hi = max_val - cls._gp(1 / d, alpha)  # (1/d)**(alpha-1)

        # f_lo = (cls._p(X - tau_lo, alpha) ** alpha).sum(dim) - 1
        dm = tau_hi - tau_lo

        for it in range(n_iter):
            dm /= 2
            tau_m = tau_lo + dm
            p_m = cls._p(X - tau_m, alpha)  # [X - tau]_+ ** (1/(alpha-1))
            f_m = (p_m ** alpha).sum(dim) - 1
            mask = (f_m >= 0).unsqueeze(dim)
            tau_lo = torch.where(mask, tau_m, tau_lo)

        p_m /= p_m.sum(dim=dim).unsqueeze(dim=dim)

        ctx.save_for_backward(p_m)

        return p_m

    @classmethod
    def backward(cls, ctx, dY):
        Y, = ctx.saved_tensors

        a = torch.where(Y > 0, Y, Y.new_zeros(1))
        b = torch.where(Y > 0, Y ** (2 - ctx.alpha), Y.new_zeros(1))

        dX = dY * b
        q = dX.sum(ctx.dim).unsqueeze(ctx.dim)
        dX -= q * a
        q = (dY * a).sum(ctx.dim).unsqueeze(ctx.dim)
        dX -= q * (b - b.sum(ctx.dim).unsqueeze(ctx.dim) * a)
        dX *= ((a ** ctx.alpha).sum(ctx.dim).unsqueeze(ctx.dim) **
               ((ctx.alpha - 1) / ctx.alpha))
        dX /= (ctx.alpha - 1)

        return dX, None, None, None, None


class BudgetBisectFunction(Function):
    @classmethod
    def forward(cls, ctx, X, budget=2, dim=-1, n_iter=50):

        if not isinstance(budget, torch.Tensor):
            budget = torch.tensor(budget, dtype=X.dtype, device=X.device)

        budget_shape = list(X.shape)
        budget_shape[dim] = 1
        budget = budget.expand(*budget_shape)

        ctx.budget = budget
        ctx.dim = dim

        max_val, _ = X.max(dim=dim, keepdim=True)
        min_val, _ = X.min(dim=dim, keepdim=True)

        # If tau = max_val - B/N, X-tau <= B/N, hence sum(max(0, X-tau)) <= B.
        # If tau = min_val - B/N, X-tau >= B/N, hence sum(min(1, X-tau)) >= B.
        tau_lo = min_val - budget / X.shape[dim]
        tau_hi = max_val - budget / X.shape[dim]

        # f_lo = (torch.clamp(X - tau_lo, min=0, max=1).sum(dim).unsqueeze(dim)
        #         - budget)
        dm = tau_hi - tau_lo

        for it in range(n_iter):
            dm /= 2
            tau_m = tau_lo + dm
            p_m = torch.clamp(X - tau_m, min=0, max=1)
            f_m = p_m.sum(dim).unsqueeze(dim) - budget
            mask = (f_m >= 0)
            tau_lo = torch.where(mask, tau_m, tau_lo)

        ctx.save_for_backward(p_m)

        return p_m

    @classmethod
    def backward(cls, ctx, dY):
        Y, = ctx.saved_tensors

        # tau = (size_one  + sum(score[active]) - budget) / size_active
        # dtau / dscore = 1 / size_active
        # J = Diag(s) - ss' / size_active, s indicator vector of active indices.

        active = (Y > 0) & (Y < 1)
        active_size = active.sum(ctx.dim)
        v_hat = ((dY * active).sum(ctx.dim) /
                 active_size.to(Y.dtype).squeeze(ctx.dim)).unsqueeze(ctx.dim)
        dX = torch.where((Y > 0) & (Y < 1), dY - v_hat, Y.new_zeros(1))

        return dX, None, None, None, None


def entmax_bisect(X, alpha=1.5, dim=-1, n_iter=50, ensure_sum_one=True):
    """alpha-entmax: normalizing sparse transform (a la softmax).

    Solves the optimization problem:

        max_p <x, p> - H_a(p)    s.t.    p >= 0, sum(p) == 1.

    where H_a(p) is the Tsallis alpha-entropy with custom alpha >= 1,
    using a bisection (root finding, binary search) algorithm.

    This function is differentiable with respect to both X and alpha.

    Parameters
    ----------
    X : torch.Tensor
        The input tensor.

    alpha : float or torch.Tensor
        Tensor of alpha parameters (>= 1) to use. If scalar
        or python float, the same value is used for all rows, otherwise,
        it must have shape (or be expandable to)
        alpha.shape[j] == (X.shape[j] if j != dim else 1)
        A value of alpha=2 corresponds to sparsemax, and alpha=1 recovers
        softmax exactly: the endpoint is handled with a stable reformulation
        and the forward output is identical to ``torch.nn.functional.softmax``
        (up to floating-point rounding).  Gradients with respect to alpha are
        continuous and finite all the way to alpha=1; the same alpha tensor
        shared by several rows/heads receives the accumulated gradient.
        Values of alpha slightly below 1 are also supported by the bisection.

    dim : int
        The dimension along which to apply alpha-entmax.

    n_iter : int
        Number of bisection iterations. For float32, 24 iterations should
        suffice for machine precision.

    ensure_sum_one : bool,
        Whether to divide the result by its sum. If false, the result might
        sum to close but not exactly 1, which might cause downstream problems.

    Returns
    -------
    P : torch tensor, same shape as X
        The projection result, such that P.sum(dim=dim) == 1 elementwise.
    """
    return EntmaxBisectFunction.apply(X, alpha, dim, n_iter, ensure_sum_one)


def sparsemax_bisect(X, dim=-1, n_iter=50, ensure_sum_one=True):
    """sparsemax: normalizing sparse transform (a la softmax), via bisection.

    Solves the projection:

        min_p ||x - p||_2   s.t.    p >= 0, sum(p) == 1.

    Parameters
    ----------
    X : torch.Tensor
        The input tensor.

    dim : int
        The dimension along which to apply sparsemax.

    n_iter : int
        Number of bisection iterations. For float32, 24 iterations should
        suffice for machine precision.

    ensure_sum_one : bool,
        Whether to divide the result by its sum. If false, the result might
        sum to close but not exactly 1, which might cause downstream problems.

    Note: This function does not yet support normalizing along anything except
    the last dimension. Please use transposing and views to achieve more
    general behavior.

    Returns
    -------
    P : torch tensor, same shape as X
        The projection result, such that P.sum(dim=dim) == 1 elementwise.
    """
    return SparsemaxBisectFunction.apply(X, dim, n_iter, ensure_sum_one)


def normmax_bisect(X, alpha=2, dim=-1, n_iter=50):
    """alpha-normmax: normalizing sparse transform (a la softmax and entmax).

    Solves the optimization problem:

        max_p <x, p> - ||p||_alpha    s.t.    p >= 0, sum(p) == 1.

    where ||.||_alpha is the alpha-norm, with custom alpha >= 1,
    using a bisection (root finding, binary search) algorithm.

    This function is differentiable with respect to X.

    Parameters
    ----------
    X : torch.Tensor
        The input tensor.

    alpha : float or torch.Tensor
        Tensor of alpha parameters (> 1) to use. If scalar
        or python float, the same value is used for all rows, otherwise,
        it must have shape (or be expandable to)
        alpha.shape[j] == (X.shape[j] if j != dim else 1).

    dim : int
        The dimension along which to apply alpha-normmax.

    n_iter : int
        Number of bisection iterations. For float32, 24 iterations should
        suffice for machine precision.

    Returns
    -------
    P : torch tensor, same shape as X
        The projection result, such that P.sum(dim=dim) == 1 elementwise.
    """
    return NormmaxBisectFunction.apply(X, alpha, dim, n_iter)


def budget_bisect(X, budget=2, dim=-1, n_iter=50):
    """budget-sparsemax: normalizing sparse transform with budget (k-subsets)
    constraint.

    Solves the optimization problem:

        max_p <x, p> - 1/2 ||p||**2    s.t.    0 <= p <= 1, sum(p) == budget

    using a bisection (root finding, binary search) algorithm.

    This function is differentiable with respect to X.

    Parameters
    ----------
    X : torch.Tensor
        The input tensor.

    budget : float or torch.Tensor
        Tensor of budget parameters (> 1) to use. If scalar
        or python float, the same value is used for all rows, otherwise,
        it must have shape (or be expandable to)
        budget.shape[j] == (X.shape[j] if j != dim else 1).

    dim : int
        The dimension along which to apply budget-sparsemax.

    n_iter : int
        Number of bisection iterations. For float32, 24 iterations should
        suffice for machine precision.

    Returns
    -------
    P : torch tensor, same shape as X
        The projection result, such that P.sum(dim=dim) == budget elementwise.
    """
    return BudgetBisectFunction.apply(X, budget, dim, n_iter)


class SparsemaxBisect(nn.Module):
    def __init__(self, dim=-1, n_iter=None):
        """sparsemax: normalizing sparse transform (a la softmax) via bisection

        Solves the projection:

            min_p ||x - p||_2   s.t.    p >= 0, sum(p) == 1.

        Parameters
        ----------
        dim : int
            The dimension along which to apply sparsemax.

        n_iter : int
            Number of bisection iterations. For float32, 24 iterations should
            suffice for machine precision.
        """
        self.dim = dim
        self.n_iter = n_iter
        super().__init__()

    def forward(self, X):
        return sparsemax_bisect(X, dim=self.dim, n_iter=self.n_iter)


class EntmaxBisect(nn.Module):
    def __init__(self, alpha=1.5, dim=-1, n_iter=50):
        """alpha-entmax: normalizing sparse map (a la softmax) via bisection.

        Solves the optimization problem:

            max_p <x, p> - H_a(p)    s.t.    p >= 0, sum(p) == 1.

        where H_a(p) is the Tsallis alpha-entropy with custom alpha >= 1,
        using a bisection (root finding, binary search) algorithm.

        Parameters
        ----------
        alpha : float or torch.Tensor
            Tensor of alpha parameters (>= 1) to use. If scalar
            or python float, the same value is used for all rows, otherwise,
            it must have shape (or be expandable to)
            alpha.shape[j] == (X.shape[j] if j != dim else 1).
            A value of alpha=2 corresponds to sparsemax; alpha=1 recovers
            softmax exactly and the alpha gradient stays finite and accurate
            at the endpoint.

        dim : int
            The dimension along which to apply alpha-entmax.

        n_iter : int
            Number of bisection iterations. For float32, 24 iterations should
            suffice for machine precision.

        """
        self.dim = dim
        self.n_iter = n_iter
        self.alpha = alpha
        super().__init__()

    def forward(self, X):
        return entmax_bisect(
            X, alpha=self.alpha, dim=self.dim, n_iter=self.n_iter
        )


class NormmaxBisect(nn.Module):
    def __init__(self, alpha=2, dim=-1, n_iter=50):
        """alpha-normmax: normalizing sparse map (a la softmax and entmax)
        via bisection.

        Solves the optimization problem:

            max_p <x, p> - ||p||_alpha    s.t.    p >= 0, sum(p) == 1.

        where ||.||_alpha is the alpha-norm, with custom alpha >= 1,
        using a bisection (root finding, binary search) algorithm.

        Parameters
        ----------
        alpha : float or torch.Tensor
            Tensor of alpha parameters (> 1) to use. If scalar
            or python float, the same value is used for all rows, otherwise,
            it must have shape (or be expandable to)
            alpha.shape[j] == (X.shape[j] if j != dim else 1).

        dim : int
            The dimension along which to apply alpha-normmax.

        n_iter : int
            Number of bisection iterations. For float32, 24 iterations should
            suffice for machine precision.
        """
        self.dim = dim
        self.n_iter = n_iter
        self.alpha = alpha
        super().__init__()

    def forward(self, X):
        return normmax_bisect(
            X, alpha=self.alpha, dim=self.dim, n_iter=self.n_iter
        )


class BudgetBisect(nn.Module):
    def __init__(self, budget=2, dim=-1, n_iter=50):
        """budget-sparsemax: normalizing sparse transform with budget
        (k-subsets) constraint.

        Solves the optimization problem:

            max_p <x, p> - 1/2 ||p||**2    s.t.    0 <= p <= 1, sum(p) == budget

        using a bisection (root finding, binary search) algorithm.

        This function is differentiable with respect to X.

        Parameters
        ----------
        X : torch.Tensor
            The input tensor.

        budget : float or torch.Tensor
            Tensor of budget parameters (> 1) to use. If scalar
            or python float, the same value is used for all rows, otherwise,
            it must have shape (or be expandable to)
            budget.shape[j] == (X.shape[j] if j != dim else 1).

        dim : int
            The dimension along which to apply budget-sparsemax.

        n_iter : int
            Number of bisection iterations. For float32, 24 iterations should
            suffice for machine precision.
        """
        self.dim = dim
        self.n_iter = n_iter
        self.budget = budget
        super().__init__()

    def forward(self, X):
        return budget_bisect(
            X, budget=self.budget, dim=self.dim, n_iter=self.n_iter
        )
