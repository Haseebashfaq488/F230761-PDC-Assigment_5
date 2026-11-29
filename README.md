# Parallel Performance Analyzer — Monte-Carlo Estimation of π

**Course:** Parallel & Distributed Computing (PDC) — Assignment 5 / Question 3  
**Roll No:** F230761  
**Chosen Workload:** Option 3 — Monte-Carlo estimation of $\pi$ with $n$ samples ($n \in \{10^6, 10^7, 10^8\}$)

> **Status:** Phase 1 complete (repository structure, 6-phase plan, and single-threaded serial baseline). Parallel benchmarking, metrics engine, automated plots, and full analysis will be added incrementally across 6 sessions (see [PHASES.md](PHASES.md)).

## Machine Specifications

- **CPU:** AMD Ryzen 5 3600 6-Core Processor (6 physical cores / 12 logical threads)
- **RAM:** 24 GB (23.89 GB usable)
- **OS:** Microsoft Windows 10 Pro
- **Python:** Python 3.13.0

## Repository Structure

```text
F230761-PDC-Assigment_5/
├── src/
│   ├── main.py        # End-to-end runner (currently Phase 1 serial baseline)
│   ├── metrics.py     # Planned in Phase 3
│   └── plot.py        # Planned in Phase 4
├── results/           # Raw timings & computed metrics CSVs (Phases 2–3)
├── figures/           # Automated matplotlib figures (Phase 4)
├── PHASES.md          # 6-phase incremental development plan
├── README.md
├── requirements.txt
└── .gitignore
```

## Setup & Usage (Phase 1)

```bash
pip install -r requirements.txt
python src/main.py --serial-check
```
