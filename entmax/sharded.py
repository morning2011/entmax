"""Vocabulary-sharded sparsemax for multi-process CPU training.

The plain :func:`entmax.sparsemax` solves the simplex projection over the
whole last dimension.  When the vocabulary (the dimension along which
sparsemax is applied) is split across several processes, naively running
sparsemax on each shard makes every shard normalize to total mass 1 on its
own fragment -- so stitching the shards gives row mass ``world_size`` (2 for
two processes) and the backward pass is wrong.

This module implements the *joint* sparsemax over sharded vocabulary slices.
Each process keeps only its own slice ``X_r`` and the collective protocol
exchanges only a few per-row scalars:

* a per-row maximum (for the same max-centering trick as the exact algorithm);
* per-row sums of ``max(Z - tau, 0)`` during a bisection for the global
  threshold;
* per-row active counts and active sums for the exact threshold formula
  ``tau = (sum_active Z - 1) / support_size``;
* in the backward pass, the per-row sum of upstream gradients on the active
  support and the global support size.

No full vocabulary and no full logits tensor ever leaves a process: every
collective operates on tensors with one entry per batch row (at most
``2 * B`` elements for the packed statistics).

The math is the same projection as :func:`entmax.activations.sparsemax`;
with float64 inputs the stitched forward outputs and input gradients agree
with the unsharded computation to far below ``1e-8`` max absolute error.
Shard widths may differ and empty shards are supported.

The collective entry point is :func:`sharded_sparsemax` (and the
:class:`ShardedSparsemax` module).  It is a collective: every rank of the
process group must call it with its own vocabulary fragment in the same
order.  If no process group is initialized it transparently falls back to the
exact single-tensor :func:`entmax.sparsemax`.

For single-process coordination of an explicit list of shards (e.g. custom
IPC), :func:`sharded_sparsemax_parts` runs the same protocol locally.
"""

# Author: task/392
# License: MIT

from typing import List, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.autograd import Function

from .activations import sparsemax as _exact_sparsemax


# ---------------------------------------------------------------------------
# Shape helpers: move the normalization dimension to the last axis and flatten
# all remaining axes into a single batch dimension B.
# ---------------------------------------------------------------------------

def _dim_permutation(dim: int, ndim: int) -> Tuple[int, list, list]:
    if dim < 0:
        dim += ndim
    if not 0 <= dim < ndim:
        raise ValueError(f"dim {dim} is out of range for tensor with {ndim} dims")
    perm = [i for i in range(ndim) if i != dim] + [dim]
    inv = [0] * ndim
    for i, p in enumerate(perm):
        inv[p] = i
    return dim, perm, inv


def _flatten_along_dim(X: torch.Tensor, dim: int):
    """Return ``(Xf, lead_shape, d, perm, inv)`` where ``Xf`` is ``(B, d)``
    with ``dim`` moved to the last axis and all other axes flattened."""
    dim, perm, inv = _dim_permutation(dim, X.dim())
    Xm = X.permute(perm)
    lead_shape = tuple(Xm.shape[:-1])
    d = int(Xm.shape[-1])
    B = 1
    for size in lead_shape:
        B *= int(size)
    # Use an explicit B: ``reshape(-1, 0)`` is ambiguous for empty shards.
    Xf = Xm.reshape(B, d)
    return Xf, lead_shape, d, perm, inv


def _unflatten_last(Xf: torch.Tensor, lead_shape, d: int, perm, inv) -> torch.Tensor:
    Xm = Xf.reshape(*lead_shape, d)
    return Xm.permute(inv)


def _all_reduce(tensor: torch.Tensor, group, op=dist.ReduceOp.SUM) -> torch.Tensor:
    if group is None:
        # Single-process fallback group: the tensor is already the global value.
        return tensor
    dist.all_reduce(tensor, op=op, group=group)
    return tensor


def _resolve_group(process_group):
    if process_group is not None:
        return process_group
    if dist.is_available() and dist.is_initialized():
        return dist.group.WORLD
    return None


# ---------------------------------------------------------------------------
# Collective forward protocol.  All collective tensors have shape (B,) or
# (2, B); their contents are per-row scalar statistics.
# ---------------------------------------------------------------------------

def _sharded_sparsemax_forward(
    X: torch.Tensor,
    dim: int,
    group,
    n_iter: int,
    refine_iter: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    Xf, lead_shape, d, perm, inv = _flatten_along_dim(X, dim)
    B = int(Xf.shape[0])
    dtype = Xf.dtype
    device = Xf.device

    if not X.is_floating_point():
        raise TypeError("sharded_sparsemax expects a floating-point input")

    one = torch.tensor(1.0, dtype=dtype, device=device)

    # 1) Global per-row maximum.  Centering by it is the same numerical
    #    stability trick used by the exact sparsemax and keeps all working
    #    values <= 0 with a fixed bisection bracket tau in [-1, 0].
    if d == 0:
        gmax = torch.full((B,), float("-inf"), dtype=dtype, device=device)
    else:
        gmax = Xf.max(dim=1).values
    gmax = _all_reduce(gmax.clone(), group, op=dist.ReduceOp.MAX)

    Z = Xf - gmax.unsqueeze(1)

    # 2) Bisection for the threshold tau satisfying
    #       F(tau) = sum_j max(Z_j - tau, 0) = 1.
    #    F is decreasing; F(-1) >= 1 (the global max is exactly 0 after
    #    centering and contributes 1 at tau=-1) and F(0) = 0.
    tau_lo = torch.full((B,), -1.0, dtype=dtype, device=device)
    tau_hi = torch.zeros((B,), dtype=dtype, device=device)

    for _ in range(n_iter):
        tau_m = (tau_lo + tau_hi) * 0.5
        local_f = torch.clamp(Z - tau_m.unsqueeze(1), min=0.0).sum(dim=1)
        global_f = _all_reduce(local_f.clone(), group, op=dist.ReduceOp.SUM)
        root_at_or_above_mid = global_f >= one
        tau_lo = torch.where(root_at_or_above_mid, tau_m, tau_lo)
        tau_hi = torch.where(root_at_or_above_mid, tau_hi, tau_m)

    tau = (tau_lo + tau_hi) * 0.5

    # 3) Support reconciliation.  Given the active set S = {j: Z_j > tau},
    #    the exact sparsemax threshold is
    #       tau* = (sum_{j in S} Z_j - 1) / |S|,
    #    identical to the formula in
    #    ``_sparsemax_threshold_and_support``.  Recomputing the mask a few
    #    times makes the active set converge to the exact global support even
    #    for tied / boundary values.  The reduction packs count and sum into
    #    one (2, B) collective.
    for _ in range(refine_iter):
        active = Z > tau.unsqueeze(1)
        n_local = active.sum(dim=1).to(dtype)
        sum_local = torch.where(
            active, Z, torch.zeros((), dtype=dtype, device=device)
        ).sum(dim=1)
        stats = torch.stack((n_local, sum_local), dim=0)  # (2, B)
        _all_reduce(stats, group, op=dist.ReduceOp.SUM)
        n_global = stats[0]
        sum_global = stats[1]
        tau = (sum_global - one) / n_global.clamp_min(one)

    # Guard against any unexpected non-finite state so outputs stay finite.
    tau = torch.nan_to_num(tau, nan=0.0, posinf=0.0, neginf=-1.0)

    # 4) Local attention shard and the global support size (one count per
    #    row, placed on the normalization axis like the exact API).
    Pm = torch.clamp(Z - tau.unsqueeze(1), min=0.0)
    active = Pm > 0
    support_local = active.sum(dim=1)
    support_global = _all_reduce(
        support_local.clone(), group, op=dist.ReduceOp.SUM
    ).to(torch.long)

    P = _unflatten_last(Pm, lead_shape, d, perm, inv)
    support_m = support_global.reshape(*lead_shape, 1)
    support = support_m.permute(inv)
    return P, support


class ShardedSparsemaxFunction(Function):
    """Autograd function for the collective vocabulary-sharded sparsemax."""

    @staticmethod
    def forward(ctx, X, dim, group, n_iter, refine_iter):
        ctx.dim = dim
        ctx.group = group
        P, support = _sharded_sparsemax_forward(
            X, dim, group, n_iter, refine_iter
        )
        ctx.save_for_backward(P)
        return P, support

    @staticmethod
    def backward(ctx, grad_output, grad_support):
        P, = ctx.saved_tensors
        dim = ctx.dim
        group = ctx.group

        Pf, lead_shape, d, perm, inv = _flatten_along_dim(P, dim)
        Gf, _, _, _, _ = _flatten_along_dim(grad_output, dim)

        active = Pf > 0
        active_mask = active.to(Gf.dtype)

        # Numerator of the support mean, and the global support size.
        sum_grad_active = (Gf * active_mask).sum(dim=1)
        count_local = active.sum(dim=1).to(Gf.dtype)
        stats = torch.stack((sum_grad_active, count_local), dim=0)  # (2, B)
        _all_reduce(stats, group, op=dist.ReduceOp.SUM)

        support_count = stats[1].clamp_min(1.0)
        mean_grad = (stats[0] / support_count).unsqueeze(1)  # (B, 1)

        # Same Jacobian as SparsemaxFunction.backward:
        #   dX_j = dY_j - mean_{i in support} dY_i  for supported j,
        #   dX_j = 0                              otherwise.
        grad_input_flat = torch.where(active, Gf - mean_grad, torch.zeros_like(Gf))
        grad_input = _unflatten_last(
            grad_input_flat, lead_shape, d, perm, inv
        )
        return grad_input, None, None, None, None


def sharded_sparsemax(
    X: torch.Tensor,
    dim: int = -1,
    process_group=None,
    n_iter: int = 60,
    refine_iter: int = 4,
    return_support_size: bool = False,
):
    """Joint sparsemax over a vocabulary dimension split across processes.

    Every rank in ``process_group`` (default: ``torch.distributed`` world
    group) must call this function with its own shard of ``X`` and the same
    ``dim`` / iteration arguments.  Each call is collective and returns the
    *local* attention fragment ``P_r``; concatenating the returned fragments
    along ``dim`` yields exactly the full sparsemax result (within floating
    point tolerance of :func:`entmax.sparsemax`).  Autograd through the
    collective operation is supported: the backward pass coordinates the
    global support mean using only scalar reductions.

    Parameters
    ----------
    X : torch.Tensor
        This process's vocabulary fragment.  All dimensions other than
        ``dim`` must match across ranks; the width along ``dim`` may differ
        between ranks (an empty width is allowed).

    dim : int
        The dimension along which the vocabulary is sharded.  Default ``-1``.

    process_group : torch.distributed.ProcessGroup or None
        The process group to coordinate on.  If ``None`` and
        ``torch.distributed`` is initialized, the world group is used.  If
        distributed is not initialized, the call falls back to the exact
        single-tensor :func:`entmax.sparsemax` (treating ``X`` as the whole
        vocabulary).

    n_iter : int
        Number of coordinated bisection iterations for the threshold.  60 is
        ample for float64 (the subsequent support correction removes
        residual threshold error).

    refine_iter : int
        Number of global active-set / threshold correction rounds.

    return_support_size : bool
        If ``True``, also return the global support size per row, shaped like
        ``X`` with size 1 along ``dim`` (identical on every rank).

    Returns
    -------
    P : torch.Tensor
        The local sparsemax fragment, same shape as ``X``.  The concatenation
        over ranks sums to 1 along ``dim`` for every row and matches
        ``sparsemax(torch.cat(shards, dim=dim))`` to within ``1e-8`` max
        absolute error for float64 inputs, including gradients.

    support : torch.LongTensor, optional
        The global support size (only if ``return_support_size=True``).

    Notes
    -----
    Only per-row scalar statistics are communicated (``all_reduce`` of
    tensors with at most ``2 * B`` elements, where ``B`` is the number of
    rows); full shards, the complete vocabulary, and all logits are never
    exchanged.
    """
    # Ergonomic single-process calling convention: a list/tuple of shards is
    # coordinated locally by sharded_sparsemax_parts.
    if isinstance(X, (list, tuple)) and len(X) > 0 and isinstance(X[0], torch.Tensor):
        return sharded_sparsemax_parts(
            X,
            dim=dim,
            n_iter=n_iter,
            refine_iter=refine_iter,
            return_support_size=return_support_size,
        )

    group = _resolve_group(process_group)
    if group is None:
        return _exact_sparsemax(
            X, dim=dim, return_support_size=return_support_size
        )

    P, support = ShardedSparsemaxFunction.apply(
        X, dim, group, n_iter, refine_iter
    )
    if return_support_size:
        return P, support
    return P


# ---------------------------------------------------------------------------
# Single-process coordination over an explicit list of shards.  Implements the
# same protocol without any distributed runtime; useful for in-process tests
# and for applications that coordinate shards through their own IPC.
# ---------------------------------------------------------------------------

def sharded_sparsemax_parts(
    parts: Sequence[torch.Tensor],
    dim: int = -1,
    n_iter: int = 60,
    refine_iter: int = 4,
    return_support_size: bool = False,
) -> Union[List[torch.Tensor], Tuple[List[torch.Tensor], torch.Tensor]]:
    """Joint sparsemax over a list of vocabulary shards in one process.

    The shards share every dimension except ``dim`` and may have different
    widths along ``dim`` (empty shards allowed).  The protocol aggregates
    per-row statistics across the list and never concatenates the logits
    along ``dim``.  Returns a list of output fragments with the same shapes as
    ``parts``; with ``return_support_size=True`` also returns the global
    support tensor shaped like a shard with size 1 along ``dim``.
    """
    parts = list(parts)
    if len(parts) == 0:
        raise ValueError("sharded_sparsemax_parts expects at least one shard")

    flat_infos = [_flatten_along_dim(t, dim) for t in parts]
    Xfs = [info[0] for info in flat_infos]
    # All shards share the non-sharded dimensions, so the shape bookkeeping
    # of the first shard applies to the global support tensor.
    lead_shape = flat_infos[0][1]
    perm = flat_infos[0][3]
    inv = flat_infos[0][4]
    B = int(Xfs[0].shape[0])
    dtype = Xfs[0].dtype
    device = Xfs[0].device
    one = torch.tensor(1.0, dtype=dtype, device=device)

    row_max = []
    for Xf in Xfs:
        if Xf.shape[1] == 0:
            row_max.append(torch.full((B,), float("-inf"), dtype=dtype, device=device))
        else:
            row_max.append(Xf.max(dim=1).values)
    gmax = torch.stack(row_max, dim=0).max(dim=0).values

    Zs = [Xf - gmax.unsqueeze(1) for Xf in Xfs]

    tau_lo = torch.full((B,), -1.0, dtype=dtype, device=device)
    tau_hi = torch.zeros((B,), dtype=dtype, device=device)
    for _ in range(n_iter):
        tau_m = (tau_lo + tau_hi) * 0.5
        f_global = torch.zeros((B,), dtype=dtype, device=device)
        for Z in Zs:
            f_global = f_global + torch.clamp(
                Z - tau_m.unsqueeze(1), min=0.0
            ).sum(dim=1)
        mask = f_global >= one
        tau_lo = torch.where(mask, tau_m, tau_lo)
        tau_hi = torch.where(mask, tau_hi, tau_m)
    tau = (tau_lo + tau_hi) * 0.5

    for _ in range(refine_iter):
        n_global = torch.zeros((B,), dtype=dtype, device=device)
        sum_global = torch.zeros((B,), dtype=dtype, device=device)
        for Z in Zs:
            active = Z > tau.unsqueeze(1)
            n_global = n_global + active.sum(dim=1).to(dtype)
            sum_global = sum_global + torch.where(
                active, Z, torch.zeros((), dtype=dtype, device=device)
            ).sum(dim=1)
        tau = (sum_global - one) / n_global.clamp_min(one)
    tau = torch.nan_to_num(tau, nan=0.0, posinf=0.0, neginf=-1.0)

    P_parts: List[torch.Tensor] = []
    support_global = torch.zeros((B,), dtype=torch.long, device=device)
    for Z, info in zip(Zs, flat_infos):
        _, lead, d, _, inv_i = info
        Pm = torch.clamp(Z - tau.unsqueeze(1), min=0.0)
        support_global = support_global + (Pm > 0).sum(dim=1).to(torch.long)
        P_parts.append(_unflatten_last(Pm, lead, d, info[3], inv_i))

    if return_support_size:
        support = support_global.reshape(*lead_shape, 1).permute(inv)
        return P_parts, support
    return P_parts


class ShardedSparsemax(nn.Module):
    """Vocabulary-sharded sparsemax module (collective across processes).

    See :func:`sharded_sparsemax` for the full description.  Each process
    constructs the module identically and calls it with its own vocabulary
    fragment; the module's forward is a collective.
    """

    def __init__(
        self,
        dim: int = -1,
        process_group=None,
        n_iter: int = 60,
        refine_iter: int = 4,
        return_support_size: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.process_group = process_group
        self.n_iter = n_iter
        self.refine_iter = refine_iter
        self.return_support_size = return_support_size

    def forward(self, X: torch.Tensor):
        return sharded_sparsemax(
            X,
            dim=self.dim,
            process_group=self.process_group,
            n_iter=self.n_iter,
            refine_iter=self.refine_iter,
            return_support_size=self.return_support_size,
        )

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, n_iter={self.n_iter}, "
            f"refine_iter={self.refine_iter}, "
            f"return_support_size={self.return_support_size}"
        )


# Convenience aliases for the most common alternative naming.
sparsemax_sharded = sharded_sparsemax
distributed_sparsemax = sharded_sparsemax
SparsemaxSharded = ShardedSparsemax
DistributedSparsemax = ShardedSparsemax
