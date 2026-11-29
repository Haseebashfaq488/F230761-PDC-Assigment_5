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
import math
from pathlib import Path
import statistics
from typing import Sequence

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


def save_metrics_csv(
    rows: Sequence[dict[str, float | int | str | None]],
    output_csv: Path = DEFAULT_METRICS_CSV,
) -> Path:
    """Write computed performance metrics to results/metrics.csv."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "workload",
        "n",
        "p",
        "t_s",
        "t_p",
        "speedup",
        "efficiency",
        "cost",
        "total_overhead",
        "serial_fraction",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            sf = row["serial_fraction"]
            writer.writerow(
                {
                    "workload": row["workload"],
                    "n": row["n"],
                    "p": row["p"],
                    "t_s": f"{float(row['t_s']):.8f}",
                    "t_p": f"{float(row['t_p']):.8f}",
                    "speedup": f"{float(row['speedup']):.6f}",
                    "efficiency": f"{float(row['efficiency']):.6f}",
                    "cost": f"{float(row['cost']):.8f}",
                    "total_overhead": f"{float(row['total_overhead']):.8f}",
                    "serial_fraction": "" if sf is None else f"{float(sf):.6f}",
                }
            )
    return output_csv


def format_metrics_table(rows: Sequence[dict[str, float | int | str | None]]) -> str:
    """Format all computed metrics as an aligned ASCII table for terminal display."""
    header = (
        f"{'n':>12} | {'p':>3} | {'T_S (s)':>9} | {'T_P (s)':>9} | "
        f"{'Speedup':>8} | {'Eff.':>7} | {'Cost (s)':>9} | {'T_o (s)':>9} | {'Amdahl f':>9}"
    )
    sep = "-" * len(header)
    lines = [header, sep]

    for row in rows:
        sf = row["serial_fraction"]
        sf_str = "N/A" if sf is None else f"{float(sf):.4f}"
        lines.append(
            f"{int(row['n']):>12,d} | "
            f"{int(row['p']):>3d} | "
            f"{float(row['t_s']):>9.5f} | "
            f"{float(row['t_p']):>9.5f} | "
            f"{float(row['speedup']):>8.3f} | "
            f"{float(row['efficiency']):>7.3f} | "
            f"{float(row['cost']):>9.5f} | "
            f"{float(row['total_overhead']):>9.5f} | "
            f"{sf_str:>9}"
        )

    return "\n".join(lines)


def print_metrics_table(rows: Sequence[dict[str, float | int | str | None]]) -> None:
    """Print the formatted metrics table to stdout."""
    print("\n=== Parallel Performance Metrics Summary ===")
    print(format_metrics_table(rows))


def estimate_isoefficiency_problem_sizes(
    rows: Sequence[dict[str, float | int | str | None]],
    target_efficiency: float = 0.6,
) -> list[dict[str, float | int | str]]:
    """Estimate the minimum problem size n needed to maintain E >= target_efficiency as p doubles.

    Uses the isoefficiency condition T_S >= (E / (1 - E)) * T_o together with
    empirical efficiency interpolation across measured problem sizes n and
    log-linear scaling extrapolation when p doubles beyond measured counts.
    """
    if not (0.0 < target_efficiency < 1.0):
        raise ValueError(f"target_efficiency must be in (0, 1), got {target_efficiency}")

    by_p: dict[int, list[dict[str, float | int | str | None]]] = defaultdict(list)
    for row in rows:
        p = int(row["p"])
        if p > 1:
            by_p[p].append(row)

    k_factor = target_efficiency / (1.0 - target_efficiency)
    estimates: list[dict[str, float | int | str]] = []
    fit_points: list[tuple[float, float]] = []

    for p in sorted(by_p):
        pts = sorted(by_p[p], key=lambda r: int(r["n"]))
        n_est: int | None = None
        method = ""

        # Check if observed efficiencies bracket target_efficiency
        for idx in range(len(pts) - 1):
            n1, e1 = int(pts[idx]["n"]), float(pts[idx]["efficiency"])
            n2, e2 = int(pts[idx + 1]["n"]), float(pts[idx + 1]["efficiency"])
            if e1 < target_efficiency <= e2 and e2 > e1:
                frac = (target_efficiency - e1) / (e2 - e1)
                log_n = math.log10(n1) + frac * (math.log10(n2) - math.log10(n1))
                n_est = int(round(10.0**log_n))
                method = "interpolated"
                break

        if n_est is None:
            smallest = pts[0]
            largest = pts[-1]
            if float(smallest["efficiency"]) >= target_efficiency:
                # Already above target at smallest n; estimate threshold via T_S = K * T_o
                n_small = int(smallest["n"])
                t_s_small = float(smallest["t_s"])
                t_o_small = max(float(smallest["total_overhead"]), 1e-9)
                sec_per_sample = t_s_small / n_small
                n_est = max(1, int(round((k_factor * t_o_small) / sec_per_sample)))
                method = "isoefficiency_bound"
            else:
                # Still below target at largest n; project via T_S = K * T_o
                n_large = int(largest["n"])
                t_s_large = float(largest["t_s"])
                t_o_large = max(float(largest["total_overhead"]), 1e-9)
                sec_per_sample = t_s_large / n_large
                n_est = int(round((k_factor * t_o_large) / sec_per_sample))
                method = "extrapolated_overhead"

        estimates.append({"p": p, "min_n": n_est, "method": method})
        fit_points.append((math.log2(p), math.log10(max(n_est, 1))))

    # Project one doubling step beyond the largest measured p (e.g., p=8 -> p=16)
    if fit_points:
        max_p = max(int(e["p"]) for e in estimates)
        next_p = max_p * 2
        if len(fit_points) >= 2:
            xs = [pt[0] for pt in fit_points]
            ys = [pt[1] for pt in fit_points]
            x_mean = statistics.mean(xs)
            y_mean = statistics.mean(ys)
            denom = sum((x - x_mean) ** 2 for x in xs)
            slope = (
                sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denom
                if denom > 0
                else 1.0
            )
            intercept = y_mean - slope * x_mean
            proj_n = int(round(10.0 ** (intercept + slope * math.log2(next_p))))
        else:
            proj_n = int(estimates[-1]["min_n"]) * 2
        estimates.append({"p": next_p, "min_n": proj_n, "method": "doubled_p_projection"})

    return estimates


def format_isoefficiency_report(
    estimates: Sequence[dict[str, float | int | str]],
    target_efficiency: float = 0.6,
) -> str:
    """Format the Bonus E >= 0.6 scaling estimate for terminal output."""
    k_factor = target_efficiency / (1.0 - target_efficiency)
    lines = [
        f"\n=== Bonus: Isoefficiency Scaling Estimate (E >= {target_efficiency:.1f}) ===",
        f"Condition: E = T_S / (T_S + T_o) >= {target_efficiency:.1f}  <=>  T_S >= {k_factor:.2f} * T_o",
        f"{'p':>4} | {'Estimated Min n':>18} | {'Growth vs Prev p':>16} | {'Basis'}",
        "-" * 68,
    ]
    prev_n: int | None = None
    for item in estimates:
        p = int(item["p"])
        min_n = int(item["min_n"])
        growth = "-" if prev_n is None or prev_n == 0 else f"{min_n / prev_n:.2f}x"
        lines.append(
            f"{p:>4d} | {min_n:>18,d} | {growth:>16} | {item['method']}"
        )
        prev_n = min_n
    return "\n".join(lines)


def run_metrics(
    raw_csv: Path = DEFAULT_RAW_CSV,
    metrics_csv: Path = DEFAULT_METRICS_CSV,
    target_efficiency: float = 0.6,
) -> list[dict[str, float | int | str | None]]:
    """Compute all metrics, write results/metrics.csv, and print tables."""
    rows = compute_metrics_rows(raw_csv=raw_csv)
    saved = save_metrics_csv(rows, output_csv=metrics_csv)
    print_metrics_table(rows)
    estimates = estimate_isoefficiency_problem_sizes(
        rows, target_efficiency=target_efficiency
    )
    print(format_isoefficiency_report(estimates, target_efficiency=target_efficiency))
    print(f"\nSaved metrics table to {saved}")
    return rows


def main() -> None:
    _ = run_metrics()


if __name__ == "__main__":
    main()
