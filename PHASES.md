# Question 3: Parallel Performance Analyzer — 6-Phase Implementation Plan

**Repository:** `https://github.com/Haseebashfaq488/F230761-PDC-Assigment_5`  
**Chosen Workload:** Option 3 — Monte-Carlo Estimation of $\pi$ with $n$ samples ($n \in \{10^6, 10^7, 10^8\}$, $p \in \{1, 2, 4, 8\}$)  
**Target Schedule:** 6 phases executed **at least 2 hours apart** (~10+ hours total span), with **2 meaningful commits per phase (12 commits total)** so commit history clearly satisfies the rubric requirement ($\ge 10$ meaningful commits across multiple sessions, not within 1 hour).

---

## Phase Overview

| Phase | Target Offset | Focus | Planned Commits | Status |
|---|---|---|---|---|
| **Phase 1** | Session 1 (T + 0h) | Repo setup, structure, 6-phase plan, & fast serial baseline | 2 commits | **Completed** |
| **Phase 2** | Session 2 (T + 2h) | Multiprocessing parallel implementation & raw timing harness (`results/raw_timings.csv`) | 2 commits | Pending |
| **Phase 3** | Session 3 (T + 4h) | Metrics engine (`src/metrics.py`), `results/metrics.csv`, formatted table, & Bonus $E \ge 0.6$ estimator | 2 commits | Pending |
| **Phase 4** | Session 4 (T + 6h) | Automated visualization (`src/plot.py`) — 4 individual plots + 2x2 dashboard in `figures/` | 2 commits | Pending |
| **Phase 5** | Session 5 (T + 8h) | End-to-end `python src/main.py` integration & verification tests | 2 commits | Pending |
| **Phase 6** | Session 6 (T + 10h) | Full `README.md` (results table, inline figures, $\ge 250$-word PDC analysis) & final archive prep | 2 commits | Pending |

---

## Detailed Phase Breakdown

### Phase 1 — Repository Setup & Serial Baseline (Session 1, T + 0h)
- Initialize repository layout (`src/`, `results/`, `figures/`), `.gitignore`, `requirements.txt`, `PHASES.md`, and initial `README.md`.
- Implement the fastest single-threaded serial Monte-Carlo $\pi$ estimator in `src/main.py` using `numpy.random.Generator(SFC64)` with preallocated cache-sized buffers and in-place vectorized distance evaluation for bounded memory and minimal allocation overhead.
- Verify serial accuracy ($\pi \approx 3.14159$) and baseline timing behavior across $n \in \{10^6, 10^7, 10^8\}$.
- **Commits:**
  1. `Initialize repository structure, dependencies, and 6-phase roadmap`
  2. `Implement single-threaded Monte-Carlo pi serial baseline in src/main.py`

### Phase 2 — Parallel Implementation & Benchmarking Loop (Session 2, T + 2h)
- Implement parallel Monte-Carlo $\pi$ using `multiprocessing.Pool` / `ProcessPoolExecutor` with independent `numpy.random.SeedSequence` streams per worker so RNG streams remain statistically independent and reproducible.
- Implement full timing harness across $p \in \{1, 2, 4, 8\}$ and $n \in \{10^6, 10^7, 10^8\}$ with 5 repetitions per configuration (recording median + all raw runs).
- Save all measurements to `results/raw_timings.csv` with columns `workload,n,p,run,time_sec`.
- **Commits:**
  1. `Implement multiprocessing Monte-Carlo pi worker pool with SeedSequence`
  2. `Add full (n, p) benchmark harness and export results/raw_timings.csv`

### Phase 3 — Metrics Engine & Isoefficiency Bonus (Session 3, T + 4h)
- Implement `src/metrics.py` reading `results/raw_timings.csv` and computing median $T_S$, $T_P$, Speedup ($S$), Efficiency ($E$), Cost ($C$), Total Overhead ($T_o$), and Amdahl's Serial Fraction ($f$).
- Export computed metrics to `results/metrics.csv` and print a cleanly formatted table to the terminal.
- Implement the Bonus estimator: estimate minimum problem size $n$ required to maintain efficiency $E \ge 0.6$ as $p$ doubles.
- **Commits:**
  1. `Implement parallel performance metrics engine in src/metrics.py`
  2. `Add formatted metrics table, CSV export, and E>=0.6 scaling estimator`

### Phase 4 — Automated Visualization (Session 4, T + 6h)
- Implement `src/plot.py` reading `results/metrics.csv` and generating:
  - `figures/execution_time_vs_p.png` (Execution time vs. $p$, one line per $n$)
  - `figures/speedup_vs_p.png` (Speedup vs. $p$ with ideal linear speedup dashed line)
  - `figures/efficiency_vs_p.png` (Efficiency vs. $p$, one line per $n$)
  - `figures/overhead_vs_p.png` (Total overhead $T_o$ vs. $p$, one line per $n$)
  - `figures/dashboard.png` (Single 2x2 dashboard containing all 4 subplots)
- **Commits:**
  1. `Implement individual performance plots in src/plot.py`
  2. `Add 2x2 performance dashboard figure and generate plots`

### Phase 5 — End-to-End Integration & Tests (Session 5, T + 8h)
- Wire `python src/main.py` so one command runs benchmarks, computes metrics, prints the terminal table + bonus estimate, and regenerates all figures.
- Add automated verification tests checking CSV schemas, metric edge cases ($p=1$ serial fraction handling), Monte-Carlo accuracy, and figure creation.
- **Commits:**
  1. `Integrate end-to-end pipeline in src/main.py`
  2. `Add automated tests for workload, metrics engine, and plot outputs`

### Phase 6 — Documentation, Analysis, & Final Verification (Session 6, T + 10h)
- Complete `README.md` with hardware/OS specs, one-command usage, copied terminal metrics table, inline figures, and a $\ge 250$-word PDC performance analysis covering overhead sources, efficiency trends, scalability limits, and Amdahl's serial fraction.
- Perform full clean run (`python src/main.py`), verify all outputs, and finalize repository for submission (`PDCA5-F230761.zip` including `.git`).
- **Commits:**
  1. `Update README with full benchmark results, inline figures, and PDC analysis`
  2. `Finalize end-to-end verification and submission readiness`
