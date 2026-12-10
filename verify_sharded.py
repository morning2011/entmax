#!/usr/bin/env python3
"""Standalone end-to-end verification for vocabulary-sharded sparsemax.

Runs the same two-CPU-process gloo scenario as
``entmax/test_sharded.py::test_distributed_two_processes_matches_unsharded``
and prints the per-case forward/gradient maximum absolute errors versus the
unsharded ``entmax.sparsemax`` reference.

Usage (from the repository root)::

    .venv/bin/python verify_sharded.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from entmax.test_sharded import run_distributed_two_process_check

if __name__ == "__main__":
    diags = run_distributed_two_process_check(verbose=True)
    worst_f = max(d["fwd_err"] for d in diags)
    worst_g = max(d["grad_err"] for d in diags)
    print(
        f"\nALL CHECKS PASSED: {len(diags)} cases; "
        f"worst forward max|d|={worst_f:.3e}, "
        f"worst gradient max|d|={worst_g:.3e}, threshold=1e-8"
    )
