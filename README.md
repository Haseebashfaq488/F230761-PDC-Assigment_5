# Parallel Performance Analyzer — Monte-Carlo Estimation of π

**Course:** Parallel & Distributed Computing (PDC) — Assignment 5 / Question 3  
**Name:** Muhammad Haseeb (`F230761`, Class `7A`)  
**Repository:** `https://github.com/Haseebashfaq488/F230761-PDC-Assigment_5`  
**Chosen Workload:** Option 3 — Monte-Carlo estimation of $\pi$ with $n$ samples ($n \in \{10^6, 10^7, 10^8\}$, $p \in \{1, 2, 4, 8\}$)

## Project Description

This project benchmarks and analyzes the parallel scalability of a compute-bound Monte-Carlo $\pi$ estimator in Python. The serial baseline ($T_S$) uses NumPy's `SFC64` BitGenerator with preallocated cache-friendly buffers (`CHUNK_SIZE = 131,072`) and in-place vectorized arithmetic. The parallel implementation partitions $n$ samples evenly across $p$ worker processes via `multiprocessing.Pool` with independent `numpy.random.SeedSequence` child streams, evaluates speedup, efficiency, cost, total overhead, Amdahl's serial fraction, and isoefficiency scaling ($E \ge 0.6$), and generates all performance figures automatically.

## Machine Specifications

- **CPU:** AMD Ryzen 5 3600 6-Core Processor (6 physical cores / 12 logical threads)
- **RAM:** 24 GB (23.89 GB usable)
- **OS:** Microsoft Windows 10 Pro
- **Python:** Python 3.13.0

## Repository Structure

```text
F230761-PDC-Assigment_5/
├── src/
│   ├── main.py        # End-to-end runner (benchmarks + metrics + plots)
│   ├── metrics.py     # Performance metrics engine & E >= 0.6 estimator
│   └── plot.py        # Automated matplotlib plots & 2x2 dashboard
├── results/
│   ├── raw_timings.csv
│   └── metrics.csv
├── figures/
│   ├── execution_time_vs_p.png
│   ├── speedup_vs_p.png
│   ├── efficiency_vs_p.png
│   ├── overhead_vs_p.png
│   └── dashboard.png
├── PHASES.md
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation & One-Command Execution

```bash
pip install -r requirements.txt
python src/main.py
```

Running `python src/main.py` executes 5 repetitions per $(n, p)$ configuration, exports raw medians to `results/raw_timings.csv`, computes metrics into `results/metrics.csv`, prints the summary and isoefficiency tables, and generates all 5 plots in `figures/`.

## Results Table (Terminal Output)

```text
=== Parallel Performance Metrics Summary ===
           n |   p |   T_S (s) |   T_P (s) |  Speedup |    Eff. |  Cost (s) |   T_o (s) |  Amdahl f
---------------------------------------------------------------------------------------------------
   1,000,000 |   1 |   0.00660 |   0.00771 |    0.856 |   0.856 |   0.00771 |   0.00111 |       N/A
   1,000,000 |   2 |   0.00660 |   0.00482 |    1.368 |   0.684 |   0.00964 |   0.00304 |    0.4615
   1,000,000 |   4 |   0.00660 |   0.00364 |    1.813 |   0.453 |   0.01455 |   0.00796 |    0.4020
   1,000,000 |   8 |   0.00660 |   0.00391 |    1.687 |   0.211 |   0.03128 |   0.02469 |    0.5346
  10,000,000 |   1 |   0.06612 |   0.06550 |    1.010 |   1.010 |   0.06550 |  -0.00062 |       N/A
  10,000,000 |   2 |   0.06612 |   0.03596 |    1.839 |   0.919 |   0.07191 |   0.00579 |    0.0876
  10,000,000 |   4 |   0.06612 |   0.02348 |    2.816 |   0.704 |   0.09393 |   0.02781 |    0.1402
  10,000,000 |   8 |   0.06612 |   0.01845 |    3.583 |   0.448 |   0.14762 |   0.08150 |    0.1761
 100,000,000 |   1 |   0.66046 |   0.67105 |    0.984 |   0.984 |   0.67105 |   0.01059 |       N/A
 100,000,000 |   2 |   0.66046 |   0.36302 |    1.819 |   0.910 |   0.72605 |   0.06559 |    0.0993
 100,000,000 |   4 |   0.66046 |   0.21543 |    3.066 |   0.766 |   0.86170 |   0.20124 |    0.1016
 100,000,000 |   8 |   0.66046 |   0.14167 |    4.662 |   0.583 |   1.13338 |   0.47292 |    0.1023

=== Bonus: Isoefficiency Scaling Estimate (E >= 0.6) ===
Condition: E = T_S / (T_S + T_o) >= 0.6  <=>  T_S >= 1.50 * T_o
   p |    Estimated Min n | Growth vs Prev p | Basis
--------------------------------------------------------------------
   2 |            692,299 |                - | isoefficiency_bound
   4 |          3,848,741 |            5.56x | interpolated
   8 |        107,407,492 |           27.91x | extrapolated_overhead
  16 |      1,022,405,539 |            9.52x | doubled_p_projection
```

## Figures

### Summary Dashboard
![Parallel Performance Dashboard](figures/dashboard.png)

### Individual Performance Plots
![Execution Time vs Process Count](figures/execution_time_vs_p.png)
![Speedup vs Process Count](figures/speedup_vs_p.png)
![Parallel Efficiency vs Process Count](figures/efficiency_vs_p.png)
![Total Parallel Overhead vs Process Count](figures/overhead_vs_p.png)

## Performance Analysis

The benchmark measurements across $n \in \{10^6, 10^7, 10^8\}$ and $p \in \{1, 2, 4, 8\}$ demonstrate classic parallel scaling behavior governed by communication overhead, hardware core topology, and Amdahl's Law. Although Monte-Carlo $\pi$ estimation is embarrassingly parallel at the algorithmic level—requiring only a single `SeedSequence.spawn(p)` fan-out and a scalar integer reduction—practical speedup deviates noticeably from the ideal linear curve ($S = p$), especially for small problem sizes.

**Overhead Sources:** At $n = 10^6$, serial execution takes only $T_S = 6.60\text{ ms}$. Dispatching work through Python's `multiprocessing.Pool` introduces inter-process communication (IPC) serialization (`pickle`), queue synchronization, OS process scheduling latency, and final reduction aggregation. Consequently, total overhead $T_o = p \cdot T_P - T_S$ grows from $1.11\text{ ms}$ at $p=1$ to $24.69\text{ ms}$ at $p=8$, causing $T_P$ to actually degrade between $p=4$ ($3.64\text{ ms}$) and $p=8$ ($3.91\text{ ms}$). Beyond process IPC, running $p=8$ workers on an AMD Ryzen 5 3600 (which has only 6 physical cores and 12 SMT threads) introduces Simultaneous Multithreading (SMT) execution-unit contention and shared L3 cache / memory-bus pressure, raising per-core work time and inflating $T_o$ to $0.473\text{ s}$ at $n = 10^8, p = 8$.

**Efficiency Trends & Scalability Limits:** Parallel efficiency $E = S / p$ consistently improves as problem size $n$ increases because useful computation scales as $\Theta(n)$ while fixed dispatch overhead remains roughly constant, shifting the computation-to-communication ratio in favor of parallelism. For $n = 10^6$, efficiency drops sharply from $0.684$ ($p=2$) to $0.211$ ($p=8$). Increasing the workload to $n = 10^8$ keeps efficiency high at $0.910$ ($p=2$) and $0.766$ ($p=4$), reaching a peak speedup of $4.662\times$ at $p=8$ ($E = 0.583$). This confirms that maintaining constant efficiency $E \ge 0.6$ requires scaling $n$ aggressively as $p$ doubles (estimated $\sim 3.85 \times 10^6$ samples at $p=4$ and $\sim 1.07 \times 10^8$ at $p=8$ due to the physical 6-core ceiling).

**Amdahl's Law & Parallel Fraction:** Evaluating Amdahl's experimentally determined serial fraction $f = \frac{1/S - 1/p}{1 - 1/p}$ at $n = 10^8$ yields remarkably consistent values of $f \approx 0.099$ ($p=2$), $0.102$ ($p=4$), and $0.102$ ($p=8$). This indicates that roughly $90\%$ of the observed runtime scales in parallel ($1 - f \approx 0.90$), while an effective $\sim 10\%$ combined serial/contention bottleneck limits asymptotic speedup to $S_{\max} = 1 / f \approx 9.8\times$ regardless of additional processes.
