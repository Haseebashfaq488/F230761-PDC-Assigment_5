"""Parallel Performance Analyzer — Monte-Carlo Estimation of Pi.

Workload (Option 3):
    Monte-Carlo estimation of pi using n uniformly distributed 2D samples
    in the unit square [0, 1) x [0, 1).

Implements both:
    - Single-threaded serial baseline (T_S) using NumPy's SFC64 BitGenerator,
      preallocated L3-cache-sized buffers, and in-place vectorized arithmetic.
    - Multiprocessing parallel worker pool using independent SeedSequence
      streams per worker process.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import multiprocessing.pool
from pathlib import Path
import statistics
import time
from typing import Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_CSV = REPO_ROOT / "results" / "raw_timings.csv"
WORKLOAD_NAME = "monte_carlo_pi"
PROBLEM_SIZES: tuple[int, ...] = (10**6, 10**7, 10**8)
PROCESS_COUNTS: tuple[int, ...] = (1, 2, 4, 8)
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


def split_work(n: int, p: int) -> list[int]:
    """Divide n total samples across p workers as evenly as possible."""
    if n <= 0:
        raise ValueError(f"Sample count n must be positive, got {n}")
    if p <= 0:
        raise ValueError(f"Process count p must be positive, got {p}")
    base, rem = divmod(n, p)
    return [base + (1 if idx < rem else 0) for idx in range(p)]


def _worker_count_inside(task: tuple[int, np.random.SeedSequence]) -> int:
    """Top-level multiprocessing worker computing quarter-circle hits for one chunk."""
    chunk_n, child_seed = task
    return count_points_inside_circle(chunk_n, seed=child_seed)


def estimate_pi_parallel(
    n: int,
    p: int,
    seed: int = 42,
    pool: multiprocessing.pool.Pool | None = None,
) -> float:
    """Estimate pi in parallel using p worker processes and independent SeedSequences."""
    chunks = [c for c in split_work(n, p) if c > 0]
    child_seeds = np.random.SeedSequence(seed).spawn(len(chunks))
    tasks = list(zip(chunks, child_seeds))

    if pool is not None:
        counts = pool.map(_worker_count_inside, tasks)
    else:
        with multiprocessing.Pool(processes=len(tasks)) as local_pool:
            counts = local_pool.map(_worker_count_inside, tasks)

    total_inside = sum(counts)
    return 4.0 * total_inside / n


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


def benchmark_parallel(
    problem_sizes: Sequence[int] = PROBLEM_SIZES,
    process_counts: Sequence[int] = PROCESS_COUNTS,
    repeats: int = DEFAULT_REPEATS,
    base_seed: int = 2026,
) -> list[dict[str, float | int | str]]:
    """Run timed parallel trials for each (n, p) pair and return raw timing rows."""
    if repeats <= 0:
        raise ValueError(f"repeats must be positive, got {repeats}")

    rows: list[dict[str, float | int | str]] = []
    print(f"\nWorkload: {WORKLOAD_NAME} (Parallel T_P sweep)")
    print(f"{'p':>4} | {'n':>12} | {'Median T_P (s)':>14} | {'Last pi est':>12}")
    print("-" * 52)

    for p in process_counts:
        with multiprocessing.Pool(processes=p) as pool:
            # Warm up all worker processes and NumPy imports before timed trials
            _ = estimate_pi_parallel(max(p * 10_000, 10_000), p=p, seed=base_seed, pool=pool)
            for n in problem_sizes:
                run_times: list[float] = []
                pi_est = 0.0
                for run_idx in range(1, repeats + 1):
                    t0 = time.perf_counter()
                    pi_est = estimate_pi_parallel(
                        n, p=p, seed=base_seed + run_idx, pool=pool
                    )
                    elapsed = time.perf_counter() - t0
                    run_times.append(elapsed)
                    rows.append(
                        {
                            "workload": WORKLOAD_NAME,
                            "n": n,
                            "p": p,
                            "run": run_idx,
                            "time_sec": elapsed,
                        }
                    )
                med = statistics.median(run_times)
                print(f"{p:>4d} | {n:>12,d} | {med:>14.6f} | {pi_est:>12.6f}")

    return rows


def save_raw_timings(
    rows: Sequence[dict[str, float | int | str]],
    output_csv: Path = DEFAULT_RAW_CSV,
) -> Path:
    """Write raw benchmark measurements to CSV with required schema."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["workload", "n", "p", "run", "time_sec"]
    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "workload": row["workload"],
                    "n": row["n"],
                    "p": row["p"],
                    "run": row["run"],
                    "time_sec": f"{float(row['time_sec']):.8f}",
                }
            )
    return output_csv


def run_benchmarks(
    problem_sizes: Sequence[int] = PROBLEM_SIZES,
    process_counts: Sequence[int] = PROCESS_COUNTS,
    repeats: int = DEFAULT_REPEATS,
    output_csv: Path = DEFAULT_RAW_CSV,
) -> Path:
    """Execute full serial + parallel benchmark sweep and save raw_timings.csv."""
    serial_rows = benchmark_serial(problem_sizes=problem_sizes, repeats=repeats)
    parallel_rows = benchmark_parallel(
        problem_sizes=problem_sizes,
        process_counts=process_counts,
        repeats=repeats,
    )
    saved = save_raw_timings([*serial_rows, *parallel_rows], output_csv=output_csv)
    print(f"\nSaved {len(serial_rows) + len(parallel_rows)} raw runs to {saved}")
    return saved


def _import_pipeline_modules():
    """Import sibling metrics and plot modules lazily (avoids worker import overhead)."""
    try:
        import metrics
        import plot
    except ImportError:
        from src import metrics, plot
    return metrics, plot


def run_end_to_end(
    repeats: int = DEFAULT_REPEATS,
    skip_bench: bool = False,
) -> None:
    """Execute benchmarks -> metrics engine -> automated plots end-to-end."""
    if not skip_bench:
        _ = run_benchmarks(repeats=repeats)

    metrics_mod, plot_mod = _import_pipeline_modules()
    _ = metrics_mod.run_metrics()
    plot_paths = plot_mod.generate_all_plots()
    print("\nGenerated plots:")
    for path in plot_paths:
        print(f"  - {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parallel Performance Analyzer (Monte-Carlo pi)"
    )
    parser.add_argument(
        "--serial-check",
        action="store_true",
        help="Run serial baseline timings for n = 10^6, 10^7, 10^8.",
    )
    parser.add_argument(
        "--parallel-check",
        action="store_true",
        help="Run a quick accuracy & timing verification across p = 1, 2, 4, 8.",
    )
    parser.add_argument(
        "--skip-bench",
        action="store_true",
        help="Reuse existing results/raw_timings.csv and regenerate metrics & plots.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help="Number of repetitions per problem size (default: 5).",
    )
    args = parser.parse_args()

    if args.serial_check:
        _ = benchmark_serial(repeats=args.repeats)
    elif args.parallel_check:
        test_n = 10_000_000
        print(f"Workload: {WORKLOAD_NAME} (Parallel check, n = {test_n:,d})")
        for p in PROCESS_COUNTS:
            t0 = time.perf_counter()
            pi_est = estimate_pi_parallel(test_n, p=p, seed=2026)
            elapsed = time.perf_counter() - t0
            print(f"  p={p} | time={elapsed:.6f}s | pi={pi_est:.6f}")
    else:
        run_end_to_end(repeats=args.repeats, skip_bench=args.skip_bench)


if __name__ == "__main__":
    main()
