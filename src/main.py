"""Parallel Performance Analyzer — Phase 1: Serial Monte-Carlo Pi Baseline.

Workload (Option 3):
    Monte-Carlo estimation of pi using n uniformly distributed 2D samples
    in the unit square [0, 1) x [0, 1).

Phase 1 implements the fastest single-threaded serial implementation (T_S)
using NumPy's high-throughput SFC64 BitGenerator, preallocated L3-cache-sized
buffers, and in-place vectorized arithmetic so peak memory stays ~2 MB while
avoiding per-batch allocator overhead even at n = 10^8.
"""

from __future__ import annotations

import argparse
import statistics
import time
from typing import Sequence

import numpy as np

WORKLOAD_NAME = "monte_carlo_pi"
PROBLEM_SIZES: tuple[int, ...] = (10**6, 10**7, 10**8)
DEFAULT_REPEATS = 5
CHUNK_SIZE = 131_072


def count_points_inside_circle(n: int, seed: int | np.random.SeedSequence = 42) -> int:
    """Count how many of n random points in [0, 1)^2 fall inside the unit quarter-circle.

    Reuses preallocated cache-friendly float64 buffers and in-place vectorized
    operations so memory stays ~2 MB per worker and allocator overhead is avoided.
    """
    if n <= 0:
        raise ValueError(f"Sample count n must be positive, got {n}")

    rng = np.random.Generator(np.random.SFC64(seed))
    buf_len = min(n, CHUNK_SIZE)
    x = np.empty(buf_len, dtype=np.float64)
    y = np.empty(buf_len, dtype=np.float64)
    inside = 0
    remaining = n

    while remaining > 0:
        batch = min(remaining, CHUNK_SIZE)
        xb = x[:batch]
        yb = y[:batch]
        rng.random(batch, dtype=np.float64, out=xb)
        rng.random(batch, dtype=np.float64, out=yb)
        xb *= xb
        yb *= yb
        xb += yb
        inside += int(np.count_nonzero(xb <= 1.0))
        remaining -= batch

    return inside


def estimate_pi_serial(n: int, seed: int = 42) -> float:
    """Estimate pi serially using n Monte-Carlo samples."""
    inside = count_points_inside_circle(n, seed=seed)
    return 4.0 * inside / n


def benchmark_serial(
    problem_sizes: Sequence[int] = PROBLEM_SIZES,
    repeats: int = DEFAULT_REPEATS,
    base_seed: int = 2026,
) -> list[dict[str, float | int | str]]:
    """Run timed serial trials for each problem size and return raw timing rows."""
    if repeats <= 0:
        raise ValueError(f"repeats must be positive, got {repeats}")

    # Warm up NumPy RNG & ufunc dispatch before taking timed measurements
    _ = estimate_pi_serial(10_000, seed=base_seed)

    rows: list[dict[str, float | int | str]] = []
    print(f"Workload: {WORKLOAD_NAME} (Serial T_S baseline)")
    print(f"{'n':>12} | {'Median T_S (s)':>14} | {'Last pi est':>12}")
    print("-" * 45)

    for n in problem_sizes:
        run_times: list[float] = []
        pi_est = 0.0
        for run_idx in range(1, repeats + 1):
            t0 = time.perf_counter()
            pi_est = estimate_pi_serial(n, seed=base_seed + run_idx)
            elapsed = time.perf_counter() - t0
            run_times.append(elapsed)
            rows.append(
                {
                    "workload": WORKLOAD_NAME,
                    "n": n,
                    "p": 0,  # 0 denotes pure serial baseline T_S
                    "run": run_idx,
                    "time_sec": elapsed,
                }
            )
        med = statistics.median(run_times)
        print(f"{n:>12,d} | {med:>14.6f} | {pi_est:>12.6f}")

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parallel Performance Analyzer (Phase 1: Serial Monte-Carlo pi baseline)"
    )
    parser.add_argument(
        "--serial-check",
        action="store_true",
        help="Run serial baseline timings for n = 10^6, 10^7, 10^8.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help="Number of repetitions per problem size (default: 5).",
    )
    args = parser.parse_args()

    # In Phase 1, running `python src/main.py` executes the serial baseline check.
    _ = benchmark_serial(repeats=args.repeats)


if __name__ == "__main__":
    main()
