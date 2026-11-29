"""Parallel Performance Analyzer — Automated Visualization.

Reads computed performance metrics from results/metrics.csv and generates
publication-quality matplotlib figures into figures/:
    - execution_time_vs_p.png : Execution time T_P (s) vs. process count p
    - speedup_vs_p.png        : Speedup S vs. p with ideal linear speedup line
    - efficiency_vs_p.png     : Efficiency E vs. p
    - overhead_vs_p.png       : Total overhead T_o (s) vs. p
    - dashboard.png           : Combined 2x2 summary dashboard of all 4 plots
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_METRICS_CSV = REPO_ROOT / "results" / "metrics.csv"
DEFAULT_FIGURES_DIR = REPO_ROOT / "figures"

SERIES_STYLES: dict[int, tuple[str, str, str]] = {
    10**6: ("#2563EB", "o", "n = 10^6"),
    10**7: ("#059669", "s", "n = 10^7"),
    10**8: ("#DC2626", "^", "n = 10^8"),
}


def load_metrics_series(
    metrics_csv: Path = DEFAULT_METRICS_CSV,
) -> dict[int, list[dict[str, float | int]]]:
    """Load metrics.csv grouped by problem size n, sorted by process count p."""
    if not metrics_csv.exists():
        raise FileNotFoundError(f"Metrics file not found: {metrics_csv}")

    grouped: dict[int, list[dict[str, float | int]]] = defaultdict(list)
    with metrics_csv.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required = {
            "n",
            "p",
            "t_s",
            "t_p",
            "speedup",
            "efficiency",
            "cost",
            "total_overhead",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"CSV missing required columns {sorted(required)}: {reader.fieldnames}"
            )
        for row in reader:
            n_val = int(row["n"])
            grouped[n_val].append(
                {
                    "n": n_val,
                    "p": int(row["p"]),
                    "t_s": float(row["t_s"]),
                    "t_p": float(row["t_p"]),
                    "speedup": float(row["speedup"]),
                    "efficiency": float(row["efficiency"]),
                    "cost": float(row["cost"]),
                    "total_overhead": float(row["total_overhead"]),
                }
            )

    for n_val in grouped:
        grouped[n_val].sort(key=lambda item: int(item["p"]))

    return dict(sorted(grouped.items()))


def _style_for_n(n_val: int) -> tuple[str, str, str]:
    if n_val in SERIES_STYLES:
        return SERIES_STYLES[n_val]
    return ("#64748B", "D", f"n = {n_val:,d}")


def _all_p_ticks(series: dict[int, list[dict[str, float | int]]]) -> list[int]:
    return sorted({int(row["p"]) for rows in series.values() for row in rows})


def draw_execution_time(
    ax: plt.Axes,
    series: dict[int, list[dict[str, float | int]]],
) -> None:
    """Plot Execution Time T_P (seconds, log scale) vs. process count p."""
    for n_val, rows in series.items():
        color, marker, label = _style_for_n(n_val)
        ps = [int(r["p"]) for r in rows]
        tps = [float(r["t_p"]) for r in rows]
        ax.plot(
            ps,
            tps,
            color=color,
            marker=marker,
            linewidth=2.0,
            markersize=6,
            label=label,
        )
    ax.set_yscale("log")
    ax.set_xticks(_all_p_ticks(series))
    ax.set_title("Execution Time vs. Process Count (p)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Number of Processes (p)", fontsize=10)
    ax.set_ylabel("Median Execution Time T_P (seconds, log)", fontsize=10)
    ax.grid(True, which="both", linestyle=":", alpha=0.55)
    ax.legend(frameon=True, fontsize=9)


def draw_speedup(
    ax: plt.Axes,
    series: dict[int, list[dict[str, float | int]]],
) -> None:
    """Plot Speedup S = T_S / T_P vs. p alongside the ideal linear speedup line."""
    p_ticks = _all_p_ticks(series)
    ax.plot(
        p_ticks,
        p_ticks,
        color="#1E293B",
        linestyle="--",
        linewidth=1.6,
        label="Ideal Linear (S = p)",
    )
    for n_val, rows in series.items():
        color, marker, label = _style_for_n(n_val)
        ps = [int(r["p"]) for r in rows]
        speedups = [float(r["speedup"]) for r in rows]
        ax.plot(
            ps,
            speedups,
            color=color,
            marker=marker,
            linewidth=2.0,
            markersize=6,
            label=label,
        )
    ax.set_xticks(p_ticks)
    ax.set_title("Speedup vs. Process Count (p)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Number of Processes (p)", fontsize=10)
    ax.set_ylabel("Speedup S = T_S / T_P (dimensionless)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(frameon=True, fontsize=9)


def draw_efficiency(
    ax: plt.Axes,
    series: dict[int, list[dict[str, float | int]]],
) -> None:
    """Plot Parallel Efficiency E = S / p vs. p."""
    p_ticks = _all_p_ticks(series)
    for n_val, rows in series.items():
        color, marker, label = _style_for_n(n_val)
        ps = [int(r["p"]) for r in rows]
        effs = [float(r["efficiency"]) for r in rows]
        ax.plot(
            ps,
            effs,
            color=color,
            marker=marker,
            linewidth=2.0,
            markersize=6,
            label=label,
        )
    ax.axhline(
        1.0, color="#1E293B", linestyle="--", linewidth=1.2, alpha=0.7, label="Ideal (E = 1.0)"
    )
    ax.axhline(
        0.6, color="#D97706", linestyle="-.", linewidth=1.2, alpha=0.8, label="Target (E = 0.6)"
    )
    ax.set_xticks(p_ticks)
    ax.set_ylim(0.0, 1.18)
    ax.set_title("Parallel Efficiency vs. Process Count (p)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Number of Processes (p)", fontsize=10)
    ax.set_ylabel("Efficiency E = S / p (dimensionless)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(frameon=True, fontsize=8.5, loc="lower left")


def draw_overhead(
    ax: plt.Axes,
    series: dict[int, list[dict[str, float | int]]],
) -> None:
    """Plot Total Overhead T_o = p * T_P - T_S (seconds) vs. p."""
    p_ticks = _all_p_ticks(series)
    for n_val, rows in series.items():
        color, marker, label = _style_for_n(n_val)
        ps = [int(r["p"]) for r in rows]
        overheads = [float(r["total_overhead"]) for r in rows]
        ax.plot(
            ps,
            overheads,
            color=color,
            marker=marker,
            linewidth=2.0,
            markersize=6,
            label=label,
        )
    ax.axhline(0.0, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xticks(p_ticks)
    ax.set_title("Total Parallel Overhead vs. Process Count (p)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Number of Processes (p)", fontsize=10)
    ax.set_ylabel("Total Overhead T_o = p*T_P - T_S (seconds)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(frameon=True, fontsize=9)


def _save_single_plot(
    draw_fn: Callable[[plt.Axes, dict[int, list[dict[str, float | int]]]], None],
    series: dict[int, list[dict[str, float | int]]],
    output_path: Path,
) -> Path:
    """Render one axis helper as a standalone high-DPI PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=160)
    draw_fn(ax, series)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_individual_plots(
    metrics_csv: Path = DEFAULT_METRICS_CSV,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
) -> list[Path]:
    """Generate all 4 individual performance plots into figures/."""
    series = load_metrics_series(metrics_csv)
    specs = [
        (draw_execution_time, figures_dir / "execution_time_vs_p.png"),
        (draw_speedup, figures_dir / "speedup_vs_p.png"),
        (draw_efficiency, figures_dir / "efficiency_vs_p.png"),
        (draw_overhead, figures_dir / "overhead_vs_p.png"),
    ]
    return [_save_single_plot(fn, series, path) for fn, path in specs]


def generate_dashboard_plot(
    metrics_csv: Path = DEFAULT_METRICS_CSV,
    output_path: Path = DEFAULT_FIGURES_DIR / "dashboard.png",
) -> Path:
    """Generate a single 2x2 summary dashboard figure combining all 4 plots."""
    series = load_metrics_series(metrics_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), dpi=160)
    draw_execution_time(axes[0, 0], series)
    draw_speedup(axes[0, 1], series)
    draw_efficiency(axes[1, 0], series)
    draw_overhead(axes[1, 1], series)

    fig.suptitle(
        "Parallel Performance Analyzer Dashboard — Monte-Carlo Pi Estimation",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96), h_pad=2.4, w_pad=2.2)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_plots(
    metrics_csv: Path = DEFAULT_METRICS_CSV,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
) -> list[Path]:
    """Generate all 4 individual plots plus the 2x2 summary dashboard."""
    paths = generate_individual_plots(metrics_csv=metrics_csv, figures_dir=figures_dir)
    paths.append(
        generate_dashboard_plot(
            metrics_csv=metrics_csv,
            output_path=figures_dir / "dashboard.png",
        )
    )
    return paths


def main() -> None:
    paths = generate_all_plots()
    print("Generated all performance plots:")
    for path in paths:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
