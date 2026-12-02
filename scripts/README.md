# Scripts

Two scripts drive the main experiment and render its figures; each docstring
documents its arguments and checks.

## One-click

```sh
./run_all.sh                                                   # worktree -> postgres(8KB) -> cluster -> main experiment (baseline, GPO) -> figures
./run_all.sh -- --variants baseline TurboCharging SEN ATL GPO   # all five methods (baseline is always included: buffers are relative to it)
```

## Scripts

| Script | Role |
|---|---|
| `experiment.py` | The main experiment. Resolves the five methods from the branch names (`pg_orig` / `Turbocharging` / `SEN` / `ATL` / `GPO`) and runs baseline and GPO by default (`--variants` selects the others; baseline is always required). Each method is checked out in the detached worktree `build/src`, pgvector is built and installed, the dataset is imported and `CREATE INDEX` is run (build time, memory of the build backend, index size), then the cold-cache query benchmark: `shared_buffers` = 50% of the baseline index size, restart + drop cache + `debug_io_direct=data`, 1,000 queries under `EXPLAIN (ANALYZE, BUFFERS)`, no warmup. Restores the worktree and the cluster configuration afterwards. `--resume` skips methods whose results passed the integrity checks. While it runs, one progress line names the step (`[3/6] baseline / Deep100K: queries`), its bar, the elapsed time and the time left; a terminal redraws it in place, anything else gets one line every 30 seconds. During a build the line follows the heap PostgreSQL has scanned, and names the two slow phases when they start: the graph no longer fitting in memory, and the re-layout of ATL and GPO. Verbose tool output stays in the logs: each build command (`make`) prints one summary line, and the server's INFO timings of a build are only counted. Ctrl-C stops the run at once (it cancels a running `CREATE INDEX` at the server) after the same restore as at the end. |
| `plot.py` | The figures of the main experiment as PNG, each panel with a `<name>_source_data.csv` of the plotted values: `main-results.png` (2×2: top left QPS relative to Baseline, top right buffer hit rate, bottom left mean latency relative to Baseline, bottom right build time relative to Baseline) ; `--figures latency` and `--figures indexsize` render those two on their own. Bars are 6.371 pt wide as in the paper figure, whatever the figure width (`--page-size` changes only the distance between the groups; `--bar-width` sets the bar width). Options: `--metric` (QPS panel), `--latency` (latency statistic). |

The five methods are built as follows (`m = 24`, `ef_construction = 200`):

| Method | Branch | Build-session switches |
|---|---|---|
| baseline | `pg_orig` | none |
| TurboCharging | `Turbocharging` | none |
| SEN | `SEN` | none |
| ATL | `ATL` | `atl_repack = on`, `atl_max_memory = 4096`, `atl_window = 32`, `atl_sample_queries = 400` |
| GPO | `GPO` | `atl_repack = on`, `atl_max_memory = 4096`, `atl_window = 32`, `atl_sample_queries = 400` |

`plot.py` takes `--result-dir` (default `results/main/pagesize_8KB`) and
`--output-dir`. The result directory of a method is discovered at runtime
(`<method>/<commit4>_<dataset>`), so the figures work for whatever commits the
branch names resolve to.

```sh
./run_all.sh --stage figures                                 # the main figure into results/figures
python3 scripts/plot.py --figures latency --latency p95       # latency on its own, another statistic
python3 scripts/plot.py --figures indexsize                   # index size on its own
python3 scripts/plot.py --metric latency_p95_ms               # another metric in the QPS panel
```

## Protocol

- **Build memory.** `maintenance_work_mem` = 95% of the memory of a full in-memory
  graph (the "95/5" protocol: 95% in-memory build, the last 5% through the insert
  path): Deep100K 123MB / SIFT100K 135MB / Glove100K 161MB / NYTimes100K 181MB,
  for all five methods.
- **Build-time `shared_buffers`** = 20% of the dataset's raw vector bytes
  (Deep100K 7MB / SIFT100K 10MB / Glove100K 15MB / NYTimes100K 20MB).
- Serial build (`max_parallel_maintenance_workers = 0`), 8KB pages, Direct I/O
  (`debug_io_direct = data`), which is verified before every build.
- **Query buffer** = 50% of the baseline index size, the same absolute MB for all
  five methods of a dataset (Deep100K 39MB / SIFT100K 45MB / Glove100K 65MB /
  NYTimes100K 73MB).
- **Queries**: `ef_search = 200`, `k = 10`, 1,000 queries, each run exactly once
  under `EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON)`; restart plus
  `posix_fadvise(DONTNEED)` on the relation files before each run; no warmup.
  Recall is not measured.
- **Metrics**: execution/wall QPS, P50/P95/P99 latency, average shared hit/read
  blocks, buffer hit rate; build time, peak/average PSS and index size per build.
- A build of ATL or GPO that does not report its completion message
  (`ATL repack complete`) stops the run: a re-layout that was skipped or
  failed is only a WARNING, and the index would be in the default layout.
  `--settle-seconds N` inserts a quiet period of N seconds between the builds
  of a method and its first query benchmark.

Per method, the indexes are built first (serially), then the datasets are queried
(serially, one benchmark at a time); builds and queries never overlap. Every
method is built and measured once, without repeats.

## Result layout

```
results/main/pagesize_8KB/
    index_sizes/<method>_index_sizes.csv               # merged build table of a method
    index_sizes/<method>_<dataset>_index.csv           # build table of one index
    <method>/<commit4>_<dataset>/read_bench_BufferSize<N>MB.csv
    read_bench_main_summary.csv                        # one row per (method, dataset)
    logs/                                              # build and benchmark logs, server logs
```

`<commit4>` is the first four characters of the commit the branch name resolved to.

## Datasets

`data/Deep100K/` holds the base vectors (four Parquet shards, 100,000 rows in
total, column `embedding`) and `data/queries/Deep100K/` the 1,000 held-out
queries (`query-1000.parquet`) with their exact top-10 ground truth
(`ground-truth-k10.csv`). The driver runs Deep100K by default.

To evaluate another dataset (SIFT100K / Glove100K / NYTimes100K), stage the same
layout and pass `--datasets <name>`; staged datasets are ignored by git:

```
data/<Name100K>/build-0000{0,1,2}-of-00003.parquet   # base vectors (float32; Glove100K uses the column "openai")
data/<Name100K>/insert-00000-of-00001.parquet
data/queries/<Name100K>/query-1000.parquet           # 1,000 queries (column "embedding")
```

Every panel shows all datasets and all methods found in the results; the four
panels of the main figure also show their average (`Avg`) when there are
several datasets (the figures on their own do not).

## Label equivalences

Historical internal names that may appear in code map to the paper as:
`baseline` → Baseline, `TurboCharging` → TurboCharging, `SEN` → SEN,
`APL` → ATL, `Separation+APL`/`GPO` → GPO.
