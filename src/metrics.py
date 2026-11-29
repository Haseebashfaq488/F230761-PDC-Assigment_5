"""Parallel Performance Analyzer — Metrics Engine.

Reads raw timing measurements from results/raw_timings.csv, computes median
execution times T_S and T_P, and evaluates standard parallel performance metrics:
    - Speedup:                  S = T_S / T_P
    - Efficiency:               E = S / p
    - Cost:                     C = p * T_P
    - Total Overhead:           T_o = p * T_P - T_S
    - Amdahl's Serial Fraction: f = (1/S - 1/p) / (1 - 1/p)
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
import statistics

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_CSV = REPO_ROOT / "results" / "raw_timings.csv"
DEFAULT_METRICS_CSV = REPO_ROOT / "results" / "metrics.csv"


def compute_speedup(t_s: float, t_p: float) -> float:
    """Compute speedup S = T_S / T_P."""
    if t_s <= 0.0 or t_p <= 0.0:
        raise ValueError(f"Execution times must be positive: t_s={t_s}, t_p={t_p}")
    return t_s / t_p


def compute_efficiency(speedup: float, p: int) -> float:
    """Compute parallel efficiency E = S / p."""
    if p <= 0:
        raise ValueError(f"Process count p must be positive, got {p}")
    return speedup / p


def compute_cost(p: int, t_p: float) -> float:
    """Compute parallel cost C = p * T_P."""
    if p <= 0 or t_p <= 0.0:
        raise ValueError(f"p and t_p must be positive: p={p}, t_p={t_p}")
    return p * t_p


def compute_total_overhead(p: int, t_p: float, t_s: float) -> float:
    """Compute total overhead T_o = p * T_P - T_S."""
    if p <= 0 or t_p <= 0.0 or t_s <= 0.0:
        raise ValueError(f"Inputs must be positive: p={p}, t_p={t_p}, t_s={t_s}")
    return p * t_p - t_s


def compute_serial_fraction(speedup: float, p: int) -> float | None:
    """Compute Amdahl's experimentally determined serial fraction f.

    Formula: f = (1/S - 1/p) / (1 - 1/p) for p > 1.
    Returns None when p <= 1 because the denominator (1 - 1/p) is zero at p = 1.
    """
    if p <= 0 or speedup <= 0.0:
        raise ValueError(f"p and speedup must be positive: p={p}, speedup={speedup}")
    if p == 1:
        return None
    return (1.0 / speedup - 1.0 / p) / (1.0 - 1.0 / p)


def load_raw_medians(
    raw_csv: Path = DEFAULT_RAW_CSV,
) -> tuple[str, dict[tuple[int, int], float]]:
    """Read raw_timings.csv and return (workload_name, {(n, p): median_time_sec})."""
    if not raw_csv.exists():
        raise FileNotFoundError(f"Raw timings file not found: {raw_csv}")

    grouped: dict[tuple[int, int], list[float]] = defaultdict(list)
    workload_name = "unknown"

    with raw_csv.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required = {"workload", "n", "p", "run", "time_sec"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"CSV missing required columns {sorted(required)}: {reader.fieldnames}"
            )
        for row in reader:
            workload_name = row["workload"].strip()
            n_val = int(row["n"])
            p_val = int(row["p"])
            t_val = float(row["time_sec"])
            grouped[(n_val, p_val)].append(t_val)

    medians = {key: statistics.median(vals) for key, vals in grouped.items()}
    return workload_name, medians


def compute_metrics_rows(
    raw_csv: Path = DEFAULT_RAW_CSV,
) -> list[dict[str, float | int | str | None]]:
    """Compute all parallel performance metrics for each (n, p) pair in raw_timings.csv."""
    workload_name, medians = load_raw_medians(raw_csv)
    problem_sizes = sorted({n for (n, _) in medians})
    rows: list[dict[str, float | int | str | None]] = []

    for n in problem_sizes:
        # Prefer pure single-threaded T_S (p=0); fall back to p=1 if p=0 absent
        if (n, 0) in medians:
            t_s = medians[(n, 0)]
        elif (n, 1) in medians:
            t_s = medians[(n, 1)]
        else:
            raise ValueError(f"Missing baseline T_S (p=0 or p=1) for n={n}")

        p_values = sorted(p for (nsize, p) in medians if nsize == n and p > 0)
        for p in p_values:
            t_p = medians[(n, p)]
            speedup = compute_speedup(t_s, t_p)
            efficiency = compute_efficiency(speedup, p)
            cost = compute_cost(p, t_p)
            overhead = compute_total_overhead(p, t_p, t_s)
            serial_frac = compute_serial_fraction(speedup, p)
            rows.append(
                {
                    "workload": workload_name,
                    "n": n,
                    "p": p,
                    "t_s": t_s,
                    "t_p": t_p,
                    "speedup": speedup,
                    "efficiency": efficiency,
                    "cost": cost,
                    "total_overhead": overhead,
                    "serial_fraction": serial_frac,
                }
            )

    return rows
