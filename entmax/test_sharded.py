"""Tests for vocabulary-sharded sparsemax (task/392).

Includes:

* fast in-process checks of :func:`entmax.sharded.sharded_sparsemax_parts`
  against the exact full-tensor :func:`entmax.sparsemax`, with unequal shard
  widths, several normalization dims and adversarial edge cases;
* a world-size-1 gloo check of the collective autograd function (forward +
  backward + support size);
* a real two-CPU-process gloo spawn check that mimics the training scenario:
  each process keeps one vocabulary fragment, runs the collective
  ``sharded_sparsemax`` with autograd, and the parent stitches the attention
  and input gradients.  It asserts max absolute error <= 1e-8 against the
  unsharded ``sparsemax`` and verifies that only per-row scalar tensors are
  communicated.

The distributed test can also be executed directly for a quick standalone
verification::

    .venv/bin/python -m pytest entmax/test_sharded.py -q
    .venv/bin/python verify_sharded.py
"""

import os
import sys
import math
import socket
import datetime
import traceback

# Allow direct execution from a checkout (``python entmax/test_sharded.py``).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from entmax.activations import sparsemax
from entmax.sharded import (
    sharded_sparsemax,
    sharded_sparsemax_parts,
    ShardedSparsemax,
)

TOL = 1e-8


# ---------------------------------------------------------------------------
# Deterministic case definitions (rebuilt independently in parent and workers
# from seeds, so no full logits are handed to the worker processes by the
# feature under test).
# ---------------------------------------------------------------------------

def _free_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _build_case(spec):
    """Return ``(x, grad_output)`` float64 tensors for a case spec."""
    shape = tuple(spec["shape"])
    seed = int(spec["seed"])
    kind = spec["kind"]
    gen_x = torch.Generator().manual_seed(seed)
    gen_g = torch.Generator().manual_seed(seed + 7919)

    def rand():
        return torch.randn(*shape, dtype=torch.float64, generator=gen_x)

    g = torch.randn(*shape, dtype=torch.float64, generator=gen_g)

    if kind == "randn":
        x = rand()
    elif kind == "scale":
        x = 1000.0 * rand()
    elif kind == "tiny":
        x = 1e-12 * rand()
    elif kind == "zeros":
        x = torch.zeros(*shape, dtype=torch.float64)
    elif kind == "constant":
        x = torch.full(shape, 2.5, dtype=torch.float64)
    elif kind == "dominant":
        x = torch.zeros(*shape, dtype=torch.float64)
        b = shape[0]
        idx = torch.randint(0, shape[-1], (b,), generator=torch.Generator().manual_seed(seed + 1))
        x[torch.arange(b), idx] = 7.0
    elif kind == "ties":
        x = torch.zeros(*shape, dtype=torch.float64)
        v = shape[-1]
        x[0] = 1.0
        if shape[0] > 1:
            pattern = [3.0, 3.0, 2.0, 2.0, 1.0, 1.0, 0.0, 0.0, -1.0, -1.0]
            row1 = torch.tensor(
                [pattern[i % len(pattern)] for i in range(v)], dtype=torch.float64
            )
            x[1] = row1
        if shape[0] > 2:
            row = torch.randn(v, dtype=torch.float64,
                              generator=torch.Generator().manual_seed(seed + 2))
            row[0] = 5.0
            if v > 2:
                row[1] = 4.0 + 1e-12
                row[2] = 4.0 - 1e-12
            x[2] = row
        if shape[0] > 3:
            x[3] = torch.randn(
                v, dtype=torch.float64,
                generator=torch.Generator().manual_seed(seed + 3),
            )
    else:  # pragma: no cover
        raise ValueError(kind)
    return x, g


# Case list used by the real two-process test.  ``widths`` are the vocabulary
# slice widths for ranks 0 and 1 (intentionally unequal in every case).
DIST_SPECS = [
    {"name": "randn_unequal_7_10", "kind": "randn", "shape": (5, 17),
     "widths": [7, 10], "seed": 101},
    {"name": "randn_3d_4_7", "kind": "randn", "shape": (2, 3, 11),
     "widths": [4, 7], "seed": 202},
    {"name": "scale1000_8_15", "kind": "scale", "shape": (4, 23),
     "widths": [8, 15], "seed": 303},
    {"name": "tiny_2_8", "kind": "tiny", "shape": (2, 8),
     "widths": [3, 5], "seed": 404},
    {"name": "zeros_3_8", "kind": "zeros", "shape": (3, 8),
     "widths": [3, 5], "seed": 505},
    {"name": "constant_3_6", "kind": "constant", "shape": (3, 6),
     "widths": [2, 4], "seed": 606},
    {"name": "dominant_6_9", "kind": "dominant", "shape": (6, 9),
     "widths": [4, 5], "seed": 707},
    {"name": "ties_4_12", "kind": "ties", "shape": (4, 12),
     "widths": [5, 7], "seed": 808},
    {"name": "empty_rank0_3_10", "kind": "randn", "shape": (3, 10),
     "widths": [0, 10], "seed": 909},
    {"name": "dim1_axis_3_12_4", "kind": "randn", "shape": (3, 12, 4),
     "dim": 1, "widths": [5, 7], "seed": 1010},
]


# ---------------------------------------------------------------------------
# Fast in-process tests of the shard protocol math
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("widths", [[5, 7], [2, 4, 6], [0, 6], [1, 1, 1, 1]])
def test_parts_forward_matches_full(widths):
    torch.manual_seed(42)
    v = sum(widths)
    x = torch.randn(3, v, dtype=torch.float64)
    cuts = [0]
    for w in widths:
        cuts.append(cuts[-1] + w)
    parts = [x[:, cuts[i]:cuts[i + 1]].clone() for i in range(len(widths))]

    P_parts, support = sharded_sparsemax_parts(parts, dim=-1, return_support_size=True)
    P_cat = torch.cat(P_parts, dim=-1)
    P_ref, supp_ref = sparsemax(x, return_support_size=True)

    err = (P_cat - P_ref).abs().max().item()
    assert err <= TOL, f"forward max abs diff {err}"
    assert torch.equal(support.reshape(-1), supp_ref.reshape(-1))
    assert torch.allclose(P_cat.sum(dim=-1), torch.ones(3, dtype=torch.float64), atol=1e-12)
    for P in P_parts:
        assert torch.isfinite(P).all()


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_parts_arbitrary_dim_and_3d(dim):
    torch.manual_seed(7)
    x = torch.randn(4, 5, 6, dtype=torch.float64)
    widths = [2, 3] if dim != 2 else [2, 4]
    cuts = [0, widths[0], sum(widths)]
    # build slices along ``dim``
    parts = []
    for i in range(2):
        sl = [slice(None)] * x.dim()
        sl[dim] = slice(cuts[i], cuts[i + 1])
        parts.append(x[tuple(sl)].clone())

    P_parts = sharded_sparsemax_parts(parts, dim=dim)
    P_cat = torch.cat(P_parts, dim=dim)
    P_ref = sparsemax(x, dim=dim)
    err = (P_cat - P_ref).abs().max().item()
    assert err <= TOL, f"dim={dim} forward max abs diff {err}"
    assert torch.allclose(P_cat.sum(dim=dim), torch.ones_like(P_cat.sum(dim=dim)), atol=1e-12)


@pytest.mark.parametrize("kind", ["zeros", "constant", "dominant", "ties", "tiny", "scale"])
def test_parts_edge_cases_finite(kind):
    spec = {"name": kind, "kind": kind, "shape": (4, 12), "seed": 11}
    x, _ = _build_case(spec)
    widths = [5, 7]
    parts = [x[:, :5].clone(), x[:, 5:].clone()]
    P_parts = sharded_sparsemax_parts(parts)
    P_cat = torch.cat(P_parts, dim=-1)
    P_ref = sparsemax(x)
    assert torch.isfinite(P_cat).all()
    err = (P_cat - P_ref).abs().max().item()
    assert err <= TOL, f"{kind}: max abs diff {err}"


def test_list_dispatch_and_module_api():
    x = torch.randn(2, 8, dtype=torch.float64)
    parts = [x[:, :3], x[:, 3:]]
    # list/tuple calling convention dispatches to the parts protocol
    out = sharded_sparsemax(parts, dim=-1)
    assert isinstance(out, list) and len(out) == 2
    P_cat = torch.cat(out, dim=-1)
    assert (P_cat - sparsemax(x)).abs().max() <= TOL

    mod = ShardedSparsemax(dim=-1)
    assert "dim=-1" in mod.extra_repr()


def test_uninitialized_distributed_falls_back_to_exact():
    # In the pytest process no process group is initialized by the other
    # tests (the world-1 test initializes and destroys its own group).
    if dist.is_available() and dist.is_initialized():
        pytest.skip("process group already initialized in this process")
    x = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
    P = sharded_sparsemax(x, dim=-1)
    assert torch.equal(P, sparsemax(x.detach()))
    P.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


# ---------------------------------------------------------------------------
# World-size-1 gloo: exercises the collective autograd Function end-to-end,
# including its all-reduced backward, without spawning processes.
# ---------------------------------------------------------------------------

def test_collective_function_world1_forward_backward_support():
    port = _free_port()
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1,
        timeout=datetime.timedelta(seconds=60),
    )
    try:
        x = torch.randn(4, 9, dtype=torch.float64, requires_grad=True)
        g = torch.randn(4, 9, dtype=torch.float64)

        P, support = sharded_sparsemax(
            x, dim=-1, return_support_size=True, n_iter=50
        )
        P.backward(g)

        x_ref = x.detach().clone().requires_grad_(True)
        P_ref, supp_ref = sparsemax(x_ref, return_support_size=True)
        P_ref.backward(g)

        fwd_err = (P.detach() - P_ref).abs().max().item()
        grad_err = (x.grad - x_ref.grad).abs().max().item()
        assert fwd_err <= TOL, f"world1 forward err {fwd_err}"
        assert grad_err <= TOL, f"world1 grad err {grad_err}"
        assert torch.equal(support.reshape(-1), supp_ref.reshape(-1))
        assert torch.isfinite(x.grad).all()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Real two-process CPU gloo test (the core requirement).
# ---------------------------------------------------------------------------

def _dist_worker(rank, port, specs, queue):
    """Runs on each spawned CPU process; keeps only its vocabulary slice."""
    try:
        torch.set_num_threads(1)
        dist.init_process_group(
            "gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=2,
            timeout=datetime.timedelta(seconds=180),
        )

        # Instrument collective payload sizes to prove no full-logit
        # tensor is ever communicated by the sharded protocol.
        comm_max_per_case = {}
        original_all_reduce = dist.all_reduce

        def counting_all_reduce(tensor, *args, **kwargs):
            sizes.append(int(tensor.numel()))
            return original_all_reduce(tensor, *args, **kwargs)

        sizes = []
        dist.all_reduce = counting_all_reduce  # type: ignore[assignment]

        rank_results = {}
        for spec in specs:
            sizes.clear()
            x_full, g_full = _build_case(spec)
            dim = int(spec.get("dim", -1))
            if dim < 0:
                dim += x_full.dim()
            w0, w1 = spec["widths"]
            width = w0 if rank == 0 else w1
            start = 0 if rank == 0 else w0

            def _slice(t):
                sl = [slice(None)] * t.dim()
                sl[dim] = slice(start, start + width)
                return t[tuple(sl)].contiguous().clone()

            x_shard = _slice(x_full)
            g_shard = _slice(g_full)
            x_shard.requires_grad_(True)

            P_shard, support = sharded_sparsemax(
                x_shard, dim=dim, return_support_size=True, n_iter=60
            )
            P_shard.backward(g_shard)

            rank_results[spec["name"]] = {
                "P": P_shard.detach().tolist(),
                "grad": x_shard.grad.detach().tolist(),
                "support": support.detach().flatten().tolist(),
                "shape": list(P_shard.shape),
            }
            comm_max_per_case[spec["name"]] = max(sizes, default=0)

        dist.all_reduce = original_all_reduce  # type: ignore[assignment]
        if dist.is_initialized():
            dist.destroy_process_group()
        queue.put(("result", rank, rank_results, comm_max_per_case))
    except Exception:  # noqa: BLE001 - report any worker failure to parent
        queue.put(("error", rank, traceback.format_exc()))


def run_distributed_two_process_check(verbose=True):
    """Spawn two gloo CPU processes and verify every DIST_SPECS case.

    Returns a list of diagnostic dicts; raises AssertionError on any mismatch.
    """
    ctx = mp.get_context("spawn")
    port = _free_port()
    queue = ctx.Queue()
    procs = [
        ctx.Process(target=_dist_worker, args=(rank, port, DIST_SPECS, queue),
                    name=f"sharded-sparsemax-rank{rank}")
        for rank in range(2)
    ]
    for p in procs:
        p.start()

    collected = {}
    worker_errors = []
    for _ in range(2):
        kind, *payload = queue.get(timeout=240)
        if kind == "error":
            worker_errors.append(payload[0])
        else:
            rank, results, comm_max = payload
            collected[rank] = (results, comm_max)

    for p in procs:
        p.join(timeout=120)
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(timeout=15)

    assert not worker_errors, "worker traceback:\n" + "\n".join(worker_errors)
    assert len(collected) == 2, f"only collected results from ranks {list(collected)}"
    bad_exit = {p.name: p.exitcode for p in procs if p.exitcode != 0}
    assert not bad_exit, f"worker exit codes: {bad_exit}"

    diagnostics = []
    for spec in DIST_SPECS:
        name = spec["name"]
        x_full, g_full = _build_case(spec)
        shape = tuple(spec["shape"])
        dim = int(spec.get("dim", -1))
        if dim < 0:
            dim += len(shape)
        b = math.prod(s for i, s in enumerate(shape) if i != dim)

        p0 = torch.tensor(collected[0][0][name]["P"], dtype=torch.float64).reshape(
            collected[0][0][name]["shape"]
        )
        p1 = torch.tensor(collected[1][0][name]["P"], dtype=torch.float64).reshape(
            collected[1][0][name]["shape"]
        )
        g0 = torch.tensor(collected[0][0][name]["grad"], dtype=torch.float64).reshape(
            collected[0][0][name]["shape"]
        )
        g1 = torch.tensor(collected[1][0][name]["grad"], dtype=torch.float64).reshape(
            collected[1][0][name]["shape"]
        )
        P_cat = torch.cat([p0, p1], dim=dim)
        G_cat = torch.cat([g0, g1], dim=dim)

        x_ref = x_full.clone().requires_grad_(True)
        P_ref, supp_ref = sparsemax(x_ref, dim=dim, return_support_size=True)
        P_ref.backward(g_full)

        fwd_err = (P_cat - P_ref.detach()).abs().max().item()
        grad_err = (G_cat - x_ref.grad).abs().max().item()
        mass_err = (P_cat.sum(dim=dim) - 1.0).abs().max().item()
        supp0 = torch.tensor(collected[0][0][name]["support"], dtype=torch.long)
        supp_match = torch.equal(supp0, supp_ref.flatten())
        finite = bool(torch.isfinite(P_cat).all() and torch.isfinite(G_cat).all())

        comm_max = max(collected[0][1][name], collected[1][1][name])
        # Packed stats are (2, B); every collective is at most 2*B elements,
        # whereas the full logits tensor has B*V elements.
        comm_ok = comm_max <= 2 * b and comm_max < x_full.numel()

        diag = {
            "name": name, "fwd_err": fwd_err, "grad_err": grad_err,
            "mass_err": mass_err, "support_match": supp_match,
            "finite": finite, "comm_max_numel": comm_max,
            "full_logits_numel": int(x_full.numel()), "comm_ok": comm_ok,
        }
        diagnostics.append(diag)
        if verbose:
            print(
                f"[sharded] {name:24s} fwd_max|d|={fwd_err:.3e} "
                f"grad_max|d|={grad_err:.3e} mass_err={mass_err:.3e} "
                f"support={supp_match} finite={finite} "
                f"comm_max={comm_max}/{x_full.numel()} elems"
            )

        assert finite, f"{name}: non-finite sharded forward/backward"
        assert fwd_err <= TOL, f"{name}: forward max abs diff {fwd_err} > {TOL}"
        assert grad_err <= TOL, f"{name}: gradient max abs diff {grad_err} > {TOL}"
        assert mass_err <= 1e-12, f"{name}: stitched row mass error {mass_err}"
        assert supp_match, f"{name}: global support size mismatch"
        assert comm_ok, (
            f"{name}: communicated tensor too large ({comm_max} elems; "
            f"full logits {x_full.numel()}, B={b})"
        )

    return diagnostics


def test_distributed_two_processes_matches_unsharded():
    if not (dist.is_available() and hasattr(dist, "is_gloo_available") and dist.is_gloo_available()):
        pytest.skip("gloo backend not available")
    run_distributed_two_process_check(verbose=True)


if __name__ == "__main__":
    # Direct standalone verification (the pytest entry point is preferred).
    print("== in-process parts checks ==")
    for widths in ([5, 7], [2, 4, 6], [0, 6]):
        torch.manual_seed(42)
        v = sum(widths)
        x = torch.randn(3, v, dtype=torch.float64)
        cuts = [0]
        for w in widths:
            cuts.append(cuts[-1] + w)
        parts = [x[:, cuts[i]:cuts[i + 1]].clone() for i in range(len(widths))]
        P_cat = torch.cat(sharded_sparsemax_parts(parts), dim=-1)
        err = (P_cat - sparsemax(x)).abs().max().item()
        print(f"parts widths={widths}: max abs diff = {err:.3e}")
        assert err <= TOL

    print("== two-process gloo end-to-end ==")
    diags = run_distributed_two_process_check(verbose=True)
    worst_f = max(d["fwd_err"] for d in diags)
    worst_g = max(d["grad_err"] for d in diags)
    print(f"PASS: worst forward diff {worst_f:.3e}, worst grad diff {worst_g:.3e} "
          f"(threshold {TOL:.0e})")
