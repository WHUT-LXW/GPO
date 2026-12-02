# GPO

## Overview
This repository provides an optimized implementation of pgvector with page-placement enhancements for high-performance disk-based HNSW vector search.
The optimizations focus on improving buffer hit rates and preserving page-level locality, through Separation of Element and Neighbor (SEN) and Affinity-aware Tuple Layout (ATL), combined into GPO.

## Branches
This repository consists of seven branches:

- **main**: README, benchmark scripts (`scripts/`), the Deep100K dataset (`data/`), and the one-click runner (`run_all.sh`).
- **pg_orig**: Vanilla (original) PostgreSQL + pgvector.
- **Turbocharging**: Greedy graph partitioning + node colocation (prior work).
- **SEN**: Element–neighbor separation into type-homogeneous page chains.
- **ATL**: Co-access affinity from sampled queries + affinity-aware write ordering.
- **GPO**: SEN + ATL (type-homogeneous chains with affinity-aware write order).
- **motivation**: pgvector instrumented with page-write statistics, per-layer read statistics and tuple-access tracing.

Branch topology mirrors the method structure (`git log --graph` on this repository):

```
* GPO         = merge(SEN, ATL)
|\
| *   SEN      (on pg_orig)
* |   ATL      (on pg_orig)
|/
| *   Turbocharging (on pg_orig)
|/
| *   motivation instrumentation (on pg_orig)
|/
*   pg_orig   vanilla PostgreSQL 17devel + pgvector v0.8.0
*   main     README + benchmark scripts + Deep100K dataset  (root)
```

Every branch carries `scripts/` and `data/`, so scripts and dataset stay
available on any checkout; code branches differ only in `postgres/` and
`pgvector/`.

| Paper method | Section | Branch |
|---|---|---|
| Baseline (pgvector 0.8.0) | §2 | `pg_orig` |
| Motivation instrumentation | §2 | `motivation` |
| TurboCharging (prior work) | §6 | `Turbocharging` |
| SEN | §3 | `SEN` |
| ATL | §4 | `ATL` |
| GPO (SEN + ATL) | §5 | `GPO` |

The benchmark driver resolves each branch name to its commit at runtime, so no
hashes are pinned anywhere in the scripts.

Both ATL and GPO apply the affinity-aware layout as a post-build re-layout, switched on by `hnsw.atl_repack` (`hnsw.atl_window`, `hnsw.atl_sample_queries`): ATL rewrites the single chain of the vanilla index (`pgvector/src/hnswatl.c`, `atlpack.c`), GPO the two SEN chains (`pgvector/src/hnswrepack.c`, `hnswatl.c`).

## Prerequisites
To install the required dependencies, run:
```sh
apt install build-essential pkg-config flex bison libreadline-dev zlib1g-dev perl gdb rsync
```
Benchmarks additionally require Python 3.9+ with:
```sh
pip install -r requirements.txt
```

## Datasets
The **Deep100K** dataset ships with the repository under `data/`
(100,000 base vectors, 96-d, L2, plus 1,000 held-out queries with exact top-10
ground truth), originally from [Skoltech Deep1B](http://sites.skoltech.ru/compvision/noimi/).
Other evaluation datasets (SIFT / GloVe / NYTimes) can be staged in the same
layout — see `scripts/README.md`.

## Repository Layout
```
GPO/
├── run_all.sh              # One-click: worktree -> postgres -> cluster -> main experiment -> figures
├── scripts/
│   ├── experiment.py            # main experiment: index build + cold-cache queries (baseline and GPO by default, 5 methods)
│   └── plot.py                  # main-result figure (2x2: QPS, buffer hit rate, mean latency, build time)
├── data/
│   ├── Deep100K/           # 100K base vectors (Parquet)
│   └── queries/Deep100K/   # query-1000.parquet + ground-truth-k10.csv
├── results/                # output directory created by run_all.sh (empty in the repo)
└── postgres/, pgvector/    # only present on the six code branches
```

## How to Benchmark
To reproduce the main experiment (QPS, latency, buffer hit rate, build time
and index size; baseline and GPO by default, Deep100K, 8KB pages):

```sh
./run_all.sh                 # full pipeline: worktree -> postgres -> experiment -> figures
./run_all.sh --stage main    # a single stage: env | worktree | postgres | cluster | main | figures | clean
./run_all.sh --dry-run       # print the planned commands without executing
./run_all.sh -- --variants baseline TurboCharging SEN ATL GPO    # all five methods; arguments after "--" go to the driver
```

`run_all.sh` uses `git worktree` to check out and build the selected methods in
`build/src`, so the working tree is never switched while scripts run. Outputs
land in `results/`: figures (PNG) in `results/figures/` and their
source-data CSVs next to them. Intermediate experiment outputs (`results/main/`)
are removed automatically once the figures have been rendered. The exact
protocol (cold-cache procedure, buffer = 50% of the baseline index size, HNSW
parameters) is documented in `scripts/README.md`. Ctrl-C stops the run at
once, also in the middle of an index build, and restores the worktree and the
cluster before it exits.

Troubleshooting: the benchmark cluster listens on port 5432 — stop any other
PostgreSQL instance holding that port before running.

## Acknowledgments
This repository builds upon [PostgreSQL](https://github.com/postgres/postgres)
(17devel) and [pgvector](https://github.com/pgvector/pgvector) (v0.8.0), and
compares against the layout reorganization of TurboCharging.
