#!/usr/bin/env python3
"""
Main experiment: 5 methods (baseline and GPO by default), 8KB pages, cold-cache single-pass
queries (Deep100K by default;
SIFT100K / Glove100K / NYTimes100K once staged under data/, see scripts/README.md)

Protocol (the main experiment as run on 2026-11-29/30):
  1. Methods, each built with m=24, ef_construction=200:
       baseline        pg_orig        vanilla pgvector
       TurboCharging   Turbocharging  prior work
       SEN             SEN            no re-layout
       ATL             ATL            post-build re-layout of the single chain
       GPO             GPO            post-build re-layout of the two SEN chains
     ATL and GPO switch the re-layout on with atl_repack=on and use
     atl_max_memory=4096, atl_window=32 and atl_sample_queries=400.
  2. Build memory: 95% in-memory build + 5% insert path, i.e.
     maintenance_work_mem = 95% x the memory of a full in-memory graph, for
     all five methods (Deep100K 123MB / SIFT100K 135MB / Glove100K 161MB /
     NYTimes100K 181MB).
  3. Build-time shared_buffers = 20% of the dataset's raw vector bytes
     (Deep100K 7MB / SIFT100K 10MB / Glove100K 15MB / NYTimes100K 20MB).
  4. Serial build (max_parallel_maintenance_workers=0), 8KB pages, Direct I/O.
  5. Query buffer = 50% of the baseline index size, the same absolute MB for
     all five methods of a dataset (Deep100K 39MB / SIFT100K 45MB /
     Glove100K 65MB / NYTimes100K 73MB).
  6. Queries: ef_search=200, k=10, 1000 queries, one EXPLAIN (ANALYZE, BUFFERS)
     per query, no warmup, restart + posix_fadvise(DONTNEED) before the run;
     recall is not measured.
  7. A build of ATL or GPO that does not end with its completion message
     ("ATL repack complete") stops the run: the index would not be in the
     method's layout.

Per method, the indexes are built first (serially), then the datasets are
queried (serially, one benchmark at a time); every method is built and
measured once, without repeats.

Usage:
    python3 scripts/experiment.py --result-dir results/main --resume

The five methods are resolved from the branch names of this repository at
runtime, so no hashes are pinned; baseline and GPO run by default, the other
methods with --variants. Each method is checked out (detached) and
built in the build worktree build/src (created by ./run_all.sh --stage
worktree), so the main working tree is never switched.

Arguments:
  Experiment matrix:
    --variants       methods to run                        [default: baseline GPO]
    --datasets       datasets to run                       [default: Deep100K]
    --resume         skip methods whose results passed the integrity checks  [default: False]
    --settle-seconds quiet period between the last build and the first query benchmark
                     of a method; the 95/5 builds leave a long random-write tail that
                     raises read latency on the device side                [default: 0]

  Paths:
    --result-dir     experiment result directory          [required]
    --repo-dir       build worktree (build/src)           [default: <repo>/build/src]
    --keep-source    do not restore the pre-experiment checkout at the end (for debugging)
                     [default: False]

Result layout:
    <result-dir>/pagesize_8KB/
        index_sizes/<method>_index_sizes.csv          (merged) and <method>_<dataset>_index.csv
        <method>/<commit4>_<dataset>/read_bench_BufferSize<N>MB.csv
        read_bench_main_summary.csv
        logs/

At the end the worktree is restored, pgvector is reinstalled and the cluster
configuration is reset (debug_io_direct off, shared_buffers 128MB).

Progress: one line per step on the console -- install, index build, queries,
restore -- with a bar of the step's fraction, the elapsed time and, once the
fraction moves, the time left. The fraction of a build is the heap PostgreSQL
has scanned for CREATE INDEX (pg_stat_progress_create_index), i.e. the tuples
inserted into the graph so far. In a terminal the line is redrawn in place;
without one it is written every 30 seconds. None of it goes to the step logs.

The console stays readable: the output of the build commands (make) is kept
to their logs and summed up in one line each, the server's INFO messages of a
build (the re-layout timings) are in the step log and only counted on the
console, and the query benchmark prints its progress every 250 queries.

Ctrl-C stops the run right away, also in the middle of a CREATE INDEX (the
statement is cancelled at the server), after the same restore as at the end.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import csv
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np
import psycopg2
import pyarrow.parquet as pq
from psycopg2.extras import execute_values

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
BUILD_SRC = PROJECT_DIR / "build" / "src"

# HNSW parameters and query set of the protocol
M = 24
EF_CONSTRUCTION = 200
EF_SEARCH = 200
K = 10
NQUERIES = 1000
BASE_ROWS = 100_000

DBNAME = "iotest"
PAGE_SIZE = 8192
PAGE_DIR = "pagesize_8KB"
SUMMARY_NAME = "read_bench_main_summary.csv"

IMPORT_BATCH_ROWS = 2_000
MEMORY_SAMPLE_MS = 50
BUFFER_PERCENTAGES = (10, 20, 30, 40, 50)

# GUCs of the post-build re-layout on top of its switch hnsw.atl_repack: the
# sampled query trace the layout is derived from, and a memory budget (MB).
ATL_MAX_MEMORY = "4096"
ATL_TRACE_GUCS = (("hnsw.atl_window", "32"), ("hnsw.atl_sample_queries", "400"))


@dataclass(frozen=True)
class Dataset:
    name: str
    dimension: int
    column: str                 # Parquet column of the base vectors
    metric: str                 # "l2" or "cosine"
    build_mwm: int              # maintenance_work_mem of the 95/5 build (MB)
    build_shared_buffers: int   # shared_buffers during the build (MB)

    @property
    def table(self) -> str:
        return f"bench_{self.name.lower()}"

    @property
    def operator(self) -> str:
        return "<->" if self.metric == "l2" else "<=>"

    @property
    def operator_class(self) -> str:
        return "vector_l2_ops" if self.metric == "l2" else "vector_cosine_ops"

    @property
    def base_dir(self) -> Path:
        return DATA_DIR / self.name

    @property
    def query_file(self) -> Path:
        return DATA_DIR / "queries" / self.name / "query-1000.parquet"


# maintenance_work_mem = 95% x the full-graph footprint (130/142/170/191 MiB),
# calibrated from the flush points of the 64MB tier: Deep 49,268 / SIFT 45,025 /
# Glove 37,735 / NYTimes 33,508 tuples.  build_shared_buffers is 20% of the raw
# vector bytes.
DATASETS: dict[str, Dataset] = {
    "Deep100K": Dataset("Deep100K", 96, "embedding", "l2", 123, 7),
    "SIFT100K": Dataset("SIFT100K", 128, "embedding", "l2", 135, 10),
    "Glove100K": Dataset("Glove100K", 200, "openai", "cosine", 161, 15),
    "NYTimes100K": Dataset("NYTimes100K", 256, "embedding", "cosine", 181, 20),
}
DEFAULT_DATASETS = ["Deep100K"]  # the only dataset that ships with the repository


@dataclass(frozen=True)
class Version:
    label: str
    branch: str
    done_marker: str  # message a successful post-build re-layout ends with; '' for none
    commit: str = ""  # resolved from the branch name at runtime

    @property
    def switches(self) -> tuple[tuple[str, str], ...]:
        """GUCs of the CREATE INDEX session that select the method's layout."""
        if not self.done_marker:
            return ()
        return (("hnsw.atl_repack", "on"),
                ("hnsw.atl_max_memory", ATL_MAX_MEMORY), *ATL_TRACE_GUCS)


# (label, branch, completion message of the re-layout); commits are resolved
# from the branch names at runtime so the driver never hardcodes hashes.
VERSION_SPECS = (
    Version("baseline", "pg_orig", ""),
    Version("TurboCharging", "Turbocharging", ""),
    Version("SEN", "SEN", ""),
    Version("ATL", "ATL", "ATL repack complete"),
    Version("GPO", "GPO", "ATL repack complete (stages 1-4)"),
)


def resolve_commit(branch: str) -> str:
    """Resolve a branch name of this repository to its full commit hash."""
    result = subprocess.run(
        ["git", "rev-parse", "--verify", f"refs/heads/{branch}"],
        cwd=PROJECT_DIR, capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"cannot resolve branch '{branch}' in {PROJECT_DIR}: "
            f"{result.stderr.strip()}")
    return result.stdout.strip()


def resolve_versions() -> list[Version]:
    return [Version(v.label, v.branch, v.done_marker, resolve_commit(v.branch))
            for v in VERSION_SPECS]


# --------------------------------- cluster ---------------------------------

@dataclass(frozen=True)
class Cluster:
    pg_install: Path
    pgdata: Path
    port: int


def cluster_for(repo_dir: Path) -> Cluster:
    return Cluster(repo_dir / "pg_install", repo_dir / "pgdata", 5432)


def command_environment(cluster: Cluster) -> dict[str, str]:
    environment = os.environ.copy()
    environment["PATH"] = (
        str(cluster.pg_install / "bin") + os.pathsep + environment.get("PATH", "")
    )
    return environment


def connect(cluster: Cluster):
    return psycopg2.connect(dbname=DBNAME, host="localhost", port=cluster.port)


def run_cancellable(cur, statement: str) -> None:
    """Run a server statement that can take long, and stop it on Ctrl-C.

    psycopg2's execute() returns only when the server does, so an interrupt
    would not be seen before the statement ends. The statement runs in a
    helper thread instead: the wait of the main thread can be interrupted,
    and Ctrl-C first cancels the statement before the interrupt is raised.
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(cur.execute, statement)
        try:
            running.result()
        except KeyboardInterrupt:
            with contextlib.suppress(psycopg2.Error):
                cur.connection.cancel()
            with contextlib.suppress(psycopg2.Error):
                running.result()      # waits until the server has stopped
            raise


def run_quiet(command: list[str], *, cwd: Path) -> None:
    # capture_output: a child writing to the terminal would land on the
    # progress line, which only the driver's own output makes room for
    subprocess.run(command, cwd=cwd, check=True, capture_output=True)


FAILURE_TAIL_LINES = 30          # what a failed command prints of its output
COMPILER_COMMANDS = ("gcc ", "cc ", "g++ ", "c++ ", "clang ")   # lines that are no diagnostics


def run_summarized(command: list[str], log_path: Path, *, cwd: Path,
                   environment: dict[str, str]) -> None:
    """Run one build command with its output kept to log_path.

    The console gets one line instead: how long the command took and how many
    warnings and errors it printed. A failed command also prints the last
    diagnostic lines of its output, without the compiler invocations, which
    is where the compiler says what went wrong. Warnings and errors are
    counted in English and in a translated (e.g. Chinese) compiler output.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tail: deque[str] = deque(maxlen=FAILURE_TAIL_LINES)
    warnings = 0
    errors = 0
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, cwd=cwd, env=environment,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            if not line.startswith(COMPILER_COMMANDS):
                tail.append(line)
            lowered = line.lower()
            if "warning:" in lowered or "警告" in line:
                warnings += 1
            elif re.search(r"\berror\b", lowered) or "错误" in line:
                errors += 1
        status = process.wait()
    seconds = time.perf_counter() - started
    name = " ".join(command)
    if status != 0:
        print(f"  {name}: FAILED (exit {status}) after {seconds:.1f} s, "
              f"{errors} errors; last lines of {log_path}:", flush=True)
        for line in tail:
            print(f"    {line.rstrip()}", flush=True)
        raise subprocess.CalledProcessError(status, command)
    print(f"  {name}: {seconds:.1f} s, {warnings} warnings, {errors} errors", flush=True)


class _Tee:
    """stdout that writes everything to the console and to a log file."""

    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


_step_logs: list[TextIO] = []   # the logs of the logged() steps that are open


@contextlib.contextmanager
def logged(log_path: Path):
    """Run one step of the experiment with its output copied to a log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        tee = _Tee(sys.stdout, log)
        _step_logs.append(log)
        with contextlib.redirect_stdout(tee):
            try:
                yield
            except Exception as error:
                print(f"FAILED: {type(error).__name__}: {error}", flush=True)
                raise
            finally:
                tee.flush()
                _step_logs.pop()


def log_line(text: str) -> None:
    """A line for the log of the current step only, not for the console."""
    if _step_logs:
        _step_logs[-1].write(text + "\n")


# ------------------------------ progress line -------------------------------

PROGRESS_INTERVAL_S = 0.5   # a terminal redraws the progress line this often
PROGRESS_LOG_S = 30.0       # without a terminal: one plain progress line this often


def format_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


class Console:
    """The real stdout: ordinary lines, with the progress line in between.

    print() goes through write(). A complete line first clears the progress
    line, is written, and the progress line is shown again below it; a text
    without a newline waits until its line is complete. Nothing is ever
    redrawn when the stream is not a terminal.
    """

    def __init__(self, stream) -> None:
        self.stream = stream
        self.lock = threading.Lock()
        self.pending = ""         # text of a line that is not complete yet
        self.holding = False      # a line is being written: keep the progress line off
        self.wanted = ""          # what the progress line should show ("" = nothing)
        self.shown = ""           # what the progress line shows now
        self.isatty = bool(getattr(stream, "isatty") and stream.isatty())
        self.encoding = getattr(stream, "encoding", None) or "utf-8"

    def write(self, text: str) -> int:
        with self.lock:
            self.pending += text
            if "\n" in self.pending:
                complete, _, self.pending = self.pending.rpartition("\n")
                self.holding = False
                self._write(complete + "\n")
            return len(text)

    def flush(self) -> None:
        with self.lock:
            if self.pending:
                text, self.pending = self.pending, ""
                self.holding = True
                self._write(text)
            self.stream.flush()

    def _write(self, text: str) -> None:
        """Ordinary output (lock held): the progress line makes room for it
        and comes back below a complete line."""
        self._clear()
        self.stream.write(text)
        self.stream.flush()
        self._show()

    def _clear(self) -> None:
        if self.shown:
            self.stream.write("\r\x1b[K")
            self.shown = ""

    def _show(self) -> None:
        if self.wanted and self.isatty and not self.holding:
            self.stream.write("\r" + self.wanted)
            self.shown = self.wanted

    def set_progress(self, text: str) -> None:
        """What the progress line shows from now on; "" hides it."""
        with self.lock:
            self.wanted = text
            self._clear()
            self._show()
            self.stream.flush()


class Progress:
    """One line on the console for the step of the experiment that runs.

    A step is "[3/6] baseline / Deep100K: queries": its bar is the fraction of
    the step that is done, followed by the elapsed time and -- once the
    fraction moves -- the time left. A step without a measurable fraction
    shows the elapsed time only. In a terminal the line is redrawn in place
    every PROGRESS_INTERVAL_S seconds; without one it is written as a plain
    line every PROGRESS_LOG_S seconds.
    """

    def __init__(self, console: Console) -> None:
        self.console = console
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.total = 0
        self.step = 0
        self.label = ""
        self.phase = ""           # what the step is doing right now
        self.fraction: float | None = None
        self.detail = ""
        self.sampler = None        # () -> (fraction, detail), polled while a step runs
        self.started = time.perf_counter()
        self.history: deque[tuple[float, float]] = deque()   # (time, fraction) of the last minute
        self.last_line = 0.0       # time of the last plain line
        self.full, self.empty = ("█", "░") if "utf" in console.encoding.lower() else ("#", "-")

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, name="progress", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        self.console.set_progress("")

    # -- the main thread --
    def set_total(self, total: int) -> None:
        with self.lock:
            self.total = total

    def begin(self, label: str, note: str = "") -> None:
        with self.lock:
            self.step += 1
            self.label, self.phase = label, note
            self.fraction, self.detail, self.sampler = None, "", None
            self.started = time.perf_counter()
            self.history.clear()
        self.refresh(force=True)

    def note(self, text: str) -> None:
        """Name what the step is doing right now."""
        with self.lock:
            self._set_phase(text)
        self.refresh()

    def set_phase(self, text: str) -> None:
        """note() for a sampler: it runs inside refresh(), the lock is held."""
        self._set_phase(text)

    def _set_phase(self, text: str) -> None:
        """A new phase starts a new fraction (the import, then the build), so
        the rate it is estimated from starts over with it (lock held)."""
        if text != self.phase:
            self.phase = text
            self.history.clear()

    def update(self, done: float, total: float, detail: str = "") -> None:
        with self.lock:
            self._set_fraction(done / total if total else None, detail)
        self.refresh()

    def watch(self, sampler) -> None:
        """Take the fraction from sampler() -- (fraction, detail) -- until the
        step ends or watch(None) is called."""
        with self.lock:
            self.sampler = sampler

    def end(self, outcome: str = "done") -> None:
        with self.lock:
            line = f"[{self.step}/{self.total}] {self.label}: {outcome}"
            if outcome == "done":
                line += f" in {format_duration(time.perf_counter() - self.started)}"
        self.console.set_progress("")
        self.console.write(line + "\n")

    # -- the line --
    def _set_fraction(self, fraction: float | None, detail: str) -> None:
        """Record where the step is (lock held)."""
        self.fraction = None if fraction is None else min(1.0, max(0.0, fraction))
        if detail:
            self.detail = detail
        if self.fraction is not None:
            now = time.perf_counter()
            self.history.append((now, self.fraction))
            while len(self.history) > 2 and now - self.history[0][0] > 60.0:
                self.history.popleft()

    def refresh(self, force: bool = False) -> None:
        with self.lock:
            if self.sampler is not None:
                try:
                    fraction, detail = self.sampler()
                except Exception:  # noqa: BLE001 -- progress must never stop the experiment
                    fraction, detail = None, ""
                self._set_fraction(fraction, detail)
            text = self.render()
            plain = not self.console.isatty
            if plain and not force and time.perf_counter() - self.last_line < PROGRESS_LOG_S:
                return
            self.last_line = time.perf_counter()
        if plain:
            self.console.write(text + "\n")
        else:
            self.console.set_progress(text)

    def render(self) -> str:
        """The text of the progress line (lock held)."""
        head = f"[{self.step}/{self.total}] {self.label}" if self.total else self.label
        if self.phase and not self.label.endswith(": " + self.phase):
            head += f" ({self.phase})"
        elapsed = time.perf_counter() - self.started
        if self.fraction is None:
            return f"{head}  {format_duration(elapsed)}"
        tail = f"{format_duration(elapsed)} elapsed"
        left = self._time_left()
        if left is not None:
            tail += f", ~{format_duration(left)} left"
        columns = shutil.get_terminal_size((120, 24)).columns if self.console.isatty else 120
        if self.detail and columns >= 110:      # a narrow terminal: the bar matters more
            tail = f"{self.detail}  {tail}"
        width = min(30, max(8, columns - len(head) - len(tail) - 10))
        filled = round(width * self.fraction)
        bar = self.full * filled + self.empty * (width - filled)
        return f"{head}  {bar} {100 * self.fraction:5.1f}%  {tail}"

    def _time_left(self) -> float | None:
        """From the rate of the last minute, once there are 10 s of it."""
        if len(self.history) < 2:
            return None
        first_time, first = self.history[0]
        last_time, last = self.history[-1]
        if last_time - first_time < 10.0 or last <= first:
            return None
        seconds = (1.0 - last) * (last_time - first_time) / (last - first)
        return seconds if seconds >= 1.0 else None

    def _run(self) -> None:
        while not self.stop_event.wait(PROGRESS_INTERVAL_S):
            self.refresh()


STALL_SECONDS = 15.0        # a scan that moves less than this far in that time has stalled
STALL_FRACTION = 0.003


class BuildProgress:
    """How far a CREATE INDEX is, as PostgreSQL reports it: the heap blocks
    scanned so far, i.e. the tuples inserted into the graph. Read from a
    second connection; when the view cannot be read the fraction is unknown.

    sample() also names the phases the build passes into. pgvector keeps the
    graph in maintenance_work_mem while it fits; once it does not, the
    remaining tuples go through the insert path, about a hundred times
    slower. Nothing reports that moment (the index is invisible to other
    sessions until CREATE INDEX commits), so it is recognised by the scan
    stalling: less than STALL_FRACTION in STALL_SECONDS. Once the heap is
    scanned, a method with a post-build re-layout is in it.
    """

    def __init__(self, cluster: Cluster, table: str, relayout: bool) -> None:
        self.table = table
        self.relayout = relayout
        self.phase = ""        # what the build is doing beyond the plain scan
        self.samples: deque[tuple[float, float]] = deque()   # (time, fraction)
        self.conn = None
        try:
            self.conn = connect(cluster)
            self.conn.autocommit = True
        except psycopg2.Error:
            self.conn = None

    def sample(self) -> tuple[float | None, str, str]:
        """(fraction, detail, phase); the fraction is None before the command
        shows up in pg_stat_progress_create_index and after it is gone."""
        if self.conn is None:
            return None, "", ""
        try:
            cur = self.conn.cursor()
            cur.execute(
                "SELECT blocks_done, blocks_total FROM pg_stat_progress_create_index "
                "WHERE relid = %s::regclass", (self.table,))
            row = cur.fetchone()
            cur.close()
        except psycopg2.Error:
            return None, "", ""
        if row is None or not row[1]:
            return None, "", ""
        done, total = int(row[0]), int(row[1])
        fraction = done / total
        now = time.perf_counter()
        self.samples.append((now, fraction))
        while len(self.samples) > 2 and now - self.samples[0][0] > 60.0:
            self.samples.popleft()
        if not self.phase and done < total and self._stalled(now):
            self.phase = "graph spilled to disk"
        elif done == total and self.relayout:
            self.phase = "re-layout"
        return fraction, f"{done:,}/{total:,} heap blocks", self.phase

    def _stalled(self, now: float) -> bool:
        """Less progress over the last STALL_SECONDS than STALL_FRACTION."""
        since = [sample for sample in self.samples if sample[0] <= now - STALL_SECONDS]
        if not since:
            return False
        return self.samples[-1][1] - since[-1][1] < STALL_FRACTION

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()


def git_status_lines(repo_dir: Path) -> list[str]:
    output = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=repo_dir, capture_output=True, text=True, check=True,
    ).stdout
    return [line.strip() for line in output.splitlines() if line.strip()]


def git_head_ref(repo_dir: Path) -> str:
    """The ref to restore: the branch name, or the commit hash when detached."""
    branch = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_dir,
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if branch != "HEAD":
        return branch
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir,
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def pg_ctl(cluster: Cluster) -> Path:
    return cluster.pg_install / "bin" / "pg_ctl"


def pg_is_running(cluster: Cluster) -> bool:
    return subprocess.run(
        [str(pg_ctl(cluster)), "status", "-D", str(cluster.pgdata)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ).returncode == 0


def pgctl_log(log_file: Path) -> Path:
    """Where pg_ctl's own messages go: they would garble the progress line."""
    return log_file.with_name(log_file.name + ".pgctl.log")


def start_server(cluster: Cluster, log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with pgctl_log(log_file).open("a", encoding="utf-8") as out:
        subprocess.run(
            [str(pg_ctl(cluster)), "start", "-D", str(cluster.pgdata),
             "-l", str(log_file), "-w", "-t", "120"],
            check=True, stdout=out, stderr=subprocess.STDOUT,
        )


def stop_server(cluster: Cluster) -> None:
    result = subprocess.run(
        [str(pg_ctl(cluster)), "stop", "-D", str(cluster.pgdata),
         "-m", "fast", "-w", "-t", "120"],
        capture_output=True, text=True,
    )
    if result.returncode != 0 and pg_is_running(cluster):
        raise RuntimeError(f"pg_ctl stop failed: {result.stderr.strip()}")


def restart_server(cluster: Cluster, log_file: Path, timeout: int = 120) -> None:
    """Restart the cluster; the server logs to log_file from now on."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with pgctl_log(log_file).open("a", encoding="utf-8") as out:
        subprocess.run(
            [str(pg_ctl(cluster)), "restart", "-D", str(cluster.pgdata),
             "-l", str(log_file), "-w", "-t", str(timeout)],
            check=True, stdout=out, stderr=subprocess.STDOUT,
        )


def psql_statement(cluster: Cluster, statement: str) -> None:
    psql = cluster.pg_install / "bin" / "psql"
    result = subprocess.run(
        [str(psql), "-h", "localhost", "-p", str(cluster.port),
         "-d", "postgres", "-v", "ON_ERROR_STOP=1", "-c", statement],
        cwd=cluster.pgdata, capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"psql failed: {statement}\n{result.stderr.strip()}")


def settle_before_bench(cluster: Cluster, label: str, seconds: int) -> None:
    """Fixed quiet period after the builds, so that every method is measured
    in the same device state."""
    if seconds <= 0:
        return
    psql_statement(cluster, "CHECKPOINT")
    print(f"--- settle {label}: {seconds}s (waiting for the write tail to decay) ---",
          flush=True)
    time.sleep(seconds)


def build_install(cluster: Cluster, log_dir: Path, label: str,
                  environment: dict[str, str], repo_dir: Path) -> None:
    # clean, build and install are separate targets: run in parallel they
    # delete each other's object files
    for step in ("clean", f"-j{os.cpu_count() or 1}", "install"):
        run_summarized(
            ["make", step],
            log_dir / f"{label}_make_{step.replace('/', '_')}.log",
            cwd=repo_dir / "pgvector", environment=environment,
        )


def install_version(repo_dir: Path, cluster: Cluster, log_dir: Path,
                    label: str, commit: str,
                    environment: dict[str, str]) -> None:
    dirty = git_status_lines(repo_dir)
    if dirty:
        raise RuntimeError("repository work tree is not clean, refusing to "
                           f"continue:\n{dirty}")
    run_quiet(["git", "reset", "--hard", "HEAD"], cwd=repo_dir)
    run_quiet(["git", "checkout", "--detach", commit], cwd=repo_dir)
    build_install(cluster, log_dir, label, environment, repo_dir)


def restore_repo(repo_dir: Path, cluster: Cluster, log_dir: Path, ref: str,
                 environment: dict[str, str]) -> None:
    print(f"=== restoring {ref} and reinstalling pgvector ===", flush=True)
    if pg_is_running(cluster):
        stop_server(cluster)
    run_quiet(["git", "reset", "--hard", "HEAD"], cwd=repo_dir)
    run_quiet(["git", "checkout", ref], cwd=repo_dir)
    build_install(cluster, log_dir, "restore", environment, repo_dir)


# ------------------------------- index build -------------------------------

def read_proc_memory(pid: int) -> tuple[int | None, int | None]:
    """Return Linux RSS and PSS bytes for one process."""
    rss_bytes = None
    pss_bytes = None

    try:
        with Path(f"/proc/{pid}/status").open() as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    rss_bytes = int(line.split()[1]) * 1024
                    break
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return None, None

    try:
        with Path(f"/proc/{pid}/smaps_rollup").open() as handle:
            for line in handle:
                if line.startswith("Pss:"):
                    pss_bytes = int(line.split()[1]) * 1024
                    break
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        pass

    return rss_bytes, pss_bytes


class BuildMemoryMonitor:
    """Sample memory for a CREATE INDEX leader and its parallel workers."""

    def __init__(self, cluster: Cluster, leader_pid: int) -> None:
        self.cluster = cluster
        self.leader_pid = leader_pid
        self.sample_interval_seconds = MEMORY_SAMPLE_MS / 1000.0
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.samples = 0
        self.peak_processes = 0
        self.worker_discovery_available = True
        self.error: str | None = None
        # Running sums for the time average; the full series is kept for the CSV
        self.sum_rss_bytes = 0
        self.sum_pss_bytes = 0
        self.series: list[tuple[int, int, int]] = []

        baseline_rss, baseline_pss = read_proc_memory(leader_pid)
        self.baseline_rss_bytes = baseline_rss
        self.baseline_pss_bytes = baseline_pss
        self.peak_rss_bytes = baseline_rss
        self.peak_pss_bytes = baseline_pss

    def start(self) -> None:
        self.thread = threading.Thread(
            target=self._run,
            name=f"build-memory-monitor-{self.leader_pid}",
            daemon=True,
        )
        self.thread.start()

    def stop(self) -> dict[str, int | str]:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()

        if self.error:
            print(f"  memory monitor warning: {self.error}", flush=True)

        # Time-average over the sampled window (0 when monitor never ran)
        avg_rss = self.sum_rss_bytes // self.samples if self.samples else None
        avg_pss = self.sum_pss_bytes // self.samples if self.samples else None

        return {
            "build_backend_pid": self.leader_pid,
            "build_memory_samples": self.samples,
            "build_peak_processes": self.peak_processes,
            "build_rss_before_bytes": self._value(self.baseline_rss_bytes),
            "build_peak_rss_bytes": self._value(self.peak_rss_bytes),
            "build_peak_rss_delta_bytes": self._delta(
                self.peak_rss_bytes, self.baseline_rss_bytes
            ),
            "build_avg_rss_mib": self._mib(avg_rss),
            "build_avg_rss_delta_mib": self._mib_delta(
                avg_rss, self.baseline_rss_bytes
            ),
            "build_pss_before_bytes": self._value(self.baseline_pss_bytes),
            "build_peak_pss_bytes": self._value(self.peak_pss_bytes),
            "build_peak_pss_delta_bytes": self._delta(
                self.peak_pss_bytes, self.baseline_pss_bytes
            ),
            "build_peak_pss_mib": self._mib(self.peak_pss_bytes),
            "build_peak_pss_delta_mib": self._mib_delta(
                self.peak_pss_bytes, self.baseline_pss_bytes
            ),
            "build_avg_pss_mib": self._mib(avg_pss),
            "build_avg_pss_delta_mib": self._mib_delta(
                avg_pss, self.baseline_pss_bytes
            ),
        }

    @staticmethod
    def _value(value: int | None) -> int | str:
        return "" if value is None else value

    @staticmethod
    def _delta(peak: int | None, baseline: int | None) -> int | str:
        if peak is None or baseline is None:
            return ""
        return max(0, peak - baseline)

    @staticmethod
    def _mib(value: int | None) -> str:
        return "" if value is None else f"{value / 1024 / 1024:.6f}"

    @staticmethod
    def _mib_delta(peak: int | None, baseline: int | None) -> str:
        if peak is None or baseline is None:
            return ""
        return f"{max(0, peak - baseline) / 1024 / 1024:.6f}"

    def write_series(self, path) -> None:
        """Dump the full sample series (index, rss, pss) to a CSV."""
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("sample,rss_bytes,pss_bytes\n")
            for idx, rss, pss in self.series:
                handle.write(f"{idx},{rss},{pss}\n")

    def _backend_pids(self, conn) -> list[int]:
        if not self.worker_discovery_available:
            return [self.leader_pid]

        try:
            cur = conn.cursor()
            cur.execute(
                "SELECT pid FROM pg_stat_activity "
                "WHERE pid = %s OR leader_pid = %s",
                (self.leader_pid, self.leader_pid),
            )
            pids = [int(row[0]) for row in cur.fetchall()]
            cur.close()
            return pids or [self.leader_pid]
        except psycopg2.Error:
            conn.rollback()
            self.worker_discovery_available = False
            return [self.leader_pid]

    def _sample(self, conn) -> None:
        pids = self._backend_pids(conn)
        rss_values: list[int] = []
        pss_values: list[int] = []

        for pid in pids:
            rss_bytes, pss_bytes = read_proc_memory(pid)
            if rss_bytes is not None:
                rss_values.append(rss_bytes)
            if pss_bytes is not None:
                pss_values.append(pss_bytes)

        total_rss = sum(rss_values) if rss_values else 0
        if rss_values and (self.peak_rss_bytes is None
                           or total_rss > self.peak_rss_bytes):
            self.peak_rss_bytes = total_rss

        # Only aggregate PSS when every discovered process was readable.
        total_pss = 0
        if pss_values and len(pss_values) == len(pids):
            total_pss = sum(pss_values)
            if self.peak_pss_bytes is None or total_pss > self.peak_pss_bytes:
                self.peak_pss_bytes = total_pss

        self.sum_rss_bytes += total_rss
        self.sum_pss_bytes += total_pss
        self.series.append((self.samples, total_rss, total_pss))

        self.peak_processes = max(self.peak_processes, len(rss_values))
        self.samples += 1

    def _run(self) -> None:
        conn = None
        try:
            conn = connect(self.cluster)
            conn.autocommit = True
            while not self.stop_event.is_set():
                self._sample(conn)
                self.stop_event.wait(self.sample_interval_seconds)
            self._sample(conn)
        except Exception as exc:  # Monitoring must not abort a successful build.
            self.error = str(exc)
        finally:
            if conn is not None:
                conn.close()


def parquet_row_count(directory: Path) -> int:
    return sum(pq.ParquetFile(shard).metadata.num_rows
               for shard in sorted(directory.glob("*.parquet")))


def read_parquet(path: Path, column: str, dimension: int) -> np.ndarray:
    """The vectors of one Parquet file, as a (rows, dimension) float32 matrix."""
    table = pq.read_table(path, columns=[column])
    flat = table.column(column).combine_chunks().flatten().to_numpy(zero_copy_only=False)
    array = np.asarray(flat, dtype=np.float32).reshape(-1, dimension)
    if array.shape[1] != dimension:
        raise ValueError(f"{path}: expected (*, {dimension}), got {array.shape}")
    return array


def vector_literal(vector: np.ndarray) -> str:
    return "[" + ",".join(str(float(value)) for value in vector) + "]"


def import_vectors(conn, table: str, vectors: np.ndarray) -> None:
    cur = conn.cursor()
    inserted = 0
    started = time.perf_counter()
    for start in range(0, len(vectors), IMPORT_BATCH_ROWS):
        batch = vectors[start : start + IMPORT_BATCH_ROWS]
        execute_values(
            cur,
            f"INSERT INTO {table} (embedding) VALUES %s",
            [(vector_literal(vector),) for vector in batch],
            template="(%s::vector)",
            page_size=IMPORT_BATCH_ROWS,
        )
        conn.commit()
        inserted += len(batch)
        if inserted % 20_000 == 0 or inserted == len(vectors):
            print(
                f"  import: {inserted}/{len(vectors)} "
                f"({time.perf_counter() - started:.1f}s)",
                flush=True,
            )
    cur.close()


def verify_server_settings(conn, shared_buffers_mb: int) -> dict[str, str]:
    cur = conn.cursor()
    cur.execute("SHOW shared_buffers")
    shared_buffers = cur.fetchone()[0]
    cur.execute("SHOW debug_io_direct")
    debug_io_direct = cur.fetchone()[0]
    cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    row = cur.fetchone()
    vector_version = row[0] if row else "not-installed"

    cur.execute(
        "SELECT pg_size_bytes(current_setting('shared_buffers')), pg_size_bytes(%s)",
        (f"{shared_buffers_mb}MB",),
    )
    actual_bytes, expected_bytes = cur.fetchone()
    if actual_bytes != expected_bytes:
        raise RuntimeError(
            f"shared_buffers is {shared_buffers}, expected {shared_buffers_mb}MB")
    if "data" not in {value.strip() for value in debug_io_direct.split(",")}:
        raise RuntimeError(
            f"debug_io_direct is {debug_io_direct!r}; data Direct I/O is required")
    cur.close()
    return {
        "shared_buffers": shared_buffers,
        "debug_io_direct": debug_io_direct,
        "vector_version": vector_version,
    }


def build_index(cluster: Cluster, dataset: Dataset, version: Version,
                mwm_mb: int, output: Path, progress: Progress) -> list[str]:
    """Import the base vectors of a dataset, build its HNSW index with the
    switches of the method, and write the build table (one CSV row).
    Returns the server messages of the CREATE INDEX."""
    print(
        f"[{dataset.name}] full base / {dataset.metric} / "
        f"m={M} / ef_construction={EF_CONSTRUCTION}",
        flush=True,
    )
    base_rows = parquet_row_count(dataset.base_dir)
    if base_rows != BASE_ROWS:
        raise RuntimeError(
            f"{dataset.name}: {base_rows} base rows on disk, expected {BASE_ROWS}")
    index_name = f"{dataset.table}_hnsw_idx"

    conn = connect(cluster)
    try:
        cur = conn.cursor()
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.commit()
        cur.close()
        settings = verify_server_settings(conn, dataset.build_shared_buffers)
        print(f"server settings: {settings}", flush=True)

        cur = conn.cursor()
        cur.execute(f"DROP TABLE IF EXISTS {dataset.table} CASCADE")
        cur.execute(
            f"CREATE TABLE {dataset.table} "
            f"(id serial PRIMARY KEY, embedding vector({dataset.dimension}))"
        )
        conn.commit()
        cur.close()

        zero_vectors = 0
        imported = 0
        import_started = time.perf_counter()
        progress.note("import vectors")
        for shard in sorted(dataset.base_dir.glob("*.parquet")):
            vectors = read_parquet(shard, dataset.column, dataset.dimension)
            if dataset.metric == "cosine":
                zero_vectors += int(
                    np.count_nonzero(np.linalg.norm(vectors, axis=1) == 0)
                )
            import_vectors(conn, dataset.table, vectors)
            imported += len(vectors)
            progress.update(imported, base_rows, f"{imported:,}/{base_rows:,} rows")
            print(
                f"  imported shard {shard.name}: {imported}/{base_rows} rows "
                f"({time.perf_counter() - import_started:.1f}s)",
                flush=True,
            )
            del vectors
        if imported != base_rows:
            raise RuntimeError(f"imported {imported} rows, expected {base_rows}")

        # Session GUCs of the build.  The re-layout phase timings are INFO messages.
        conn.notices.clear()
        cur = conn.cursor()
        switches = version.switches
        if switches:
            cur.execute("SET client_min_messages = info")
            for name, value in switches:
                cur.execute(f"SET {name} = %s", (value,))
            cur.execute(f"SHOW {switches[0][0]}")
            if cur.fetchone()[0] != switches[0][1]:
                raise RuntimeError(f"could not enable {switches[0][0]}")
        cur.execute("SET maintenance_work_mem = %s", (f"{mwm_mb}MB",))
        cur.execute("SET max_parallel_maintenance_workers = 0")

        cur.execute("SELECT pg_backend_pid()")
        monitor = BuildMemoryMonitor(cluster, int(cur.fetchone()[0]))
        build_progress = BuildProgress(cluster, dataset.table,
                                       relayout=bool(version.done_marker))

        def sample() -> tuple[float | None, str]:
            fraction, detail, phase = build_progress.sample()
            if phase:
                progress.set_phase(phase)
            return fraction, detail

        # keep only the messages raised during CREATE INDEX
        conn.notices.clear()
        progress.note("build index")
        progress.watch(sample)
        monitor.start()
        started = time.perf_counter()
        try:
            run_cancellable(
                cur,
                f"CREATE INDEX {index_name} ON {dataset.table} "
                f"USING hnsw (embedding {dataset.operator_class}) "
                f"WITH (m = {M}, ef_construction = {EF_CONSTRUCTION})")
            conn.commit()
        finally:
            build_seconds = time.perf_counter() - started
            progress.watch(None)
            build_progress.close()
            memory = monitor.stop()
            # psycopg2 queues the server's NOTICE/INFO/WARNING messages here:
            # the re-layout phase timings of ATL and GPO (they need
            # client_min_messages=info, set above). They arrive with the end
            # of the statement, not while it runs. Everything the server says
            # goes to the step log; the INFO timings are only counted on the
            # console, the NOTICEs and WARNINGs are shown.
            notices = [notice.rstrip() for notice in conn.notices]
            conn.notices.clear()
            info_count = 0
            for notice in notices:
                if notice.startswith("INFO:"):
                    info_count += 1
                    log_line(f"PGNOTICE: {notice}")
                else:
                    print(f"PGNOTICE: {notice}", flush=True)
            if info_count:
                print(f"PGNOTICE: {info_count} INFO messages (re-layout timings) "
                      "are in the step log", flush=True)
        cur = conn.cursor()
        cur.execute("SELECT pg_relation_size(%s::regclass)", (index_name,))
        index_bytes = int(cur.fetchone()[0])
        cur.execute("SELECT pg_size_pretty(%s::bigint)", (index_bytes,))
        index_pretty = cur.fetchone()[0]
        cur.execute(f"SELECT count(*) FROM {dataset.table}")
        table_rows = int(cur.fetchone()[0])
        cur.close()
    finally:
        conn.close()
    if table_rows != base_rows:
        raise RuntimeError(
            f"{dataset.table}: table has {table_rows} rows, expected {base_rows}")

    index_mib = index_bytes / 1024 / 1024
    buffers = {
        percentage: max(1, int(index_mib * percentage / 100 + 0.5))
        for percentage in BUFFER_PERCENTAGES
    }
    print(
        f"  HNSW index: {index_pretty} ({index_bytes} bytes), "
        f"build={build_seconds:.3f}s, zero_vectors={zero_vectors}",
        flush=True,
    )
    print(
        "  build memory: "
        f"peak PSS={memory['build_peak_pss_mib']} MiB, "
        f"delta={memory['build_peak_pss_delta_mib']} MiB, "
        f"peak processes={memory['build_peak_processes']}, "
        f"samples={memory['build_memory_samples']}",
        flush=True,
    )
    print(
        "  buffers: "
        + ", ".join(f"{percentage}%={value}MB" for percentage, value in buffers.items()),
        flush=True,
    )
    if monitor.samples > 0:
        monitor.write_series(f"{output}.memseries.csv")

    row = {
        "dataset": dataset.name,
        "metric": dataset.metric,
        "dimension": dataset.dimension,
        "table_name": dataset.table,
        "base_rows": base_rows,
        "indexable_rows": base_rows - zero_vectors if dataset.metric == "cosine"
        else base_rows,
        "zero_vectors": zero_vectors,
        "m": M,
        "ef_construction": EF_CONSTRUCTION,
        "maintenance_work_mem": f"{mwm_mb}MB",
        "max_parallel_maintenance_workers": 0,
        "index_bytes": index_bytes,
        "index_mib": f"{index_mib:.6f}",
        "build_seconds": f"{build_seconds:.6f}",
        **memory,
        "reused_existing": False,
        **{f"buffer_{percentage}pct_mb": buffers[percentage]
           for percentage in BUFFER_PERCENTAGES},
        "variant": version.label,
        "commit": version.commit,
        **settings,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(f"Saved: {output}", flush=True)
    return notices


# ----------------------------- query benchmark -----------------------------

def drop_os_page_cache(conn) -> int:
    import ctypes

    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    dontneed = 4
    cur = conn.cursor()
    cur.execute("SHOW data_directory")
    data_dir = cur.fetchone()[0]
    cur.close()

    count = 0
    for root, _, files in os.walk(data_dir):
        for filename in files:
            if not filename or not filename[0].isdigit():
                continue
            path = os.path.join(root, filename)
            try:
                fd = os.open(path, os.O_RDONLY)
                libc.posix_fadvise(fd, 0, 0, dontneed)
                os.close(fd)
                count += 1
            except OSError:
                pass
    return count


def has_index_scan(node: dict) -> bool:
    if "Index Scan" in node.get("Node Type", ""):
        return True
    return any(has_index_scan(child) for child in node.get("Plans", []))


def percentile(values: list[float], percentile_value: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile_value))


def verify_runtime(conn, dataset: Dataset, buffer_mb: int) -> tuple[int, str, str]:
    """The table has its full base, an HNSW index with the dataset's opclass,
    and the cluster runs with Direct I/O and the expected shared_buffers."""
    cur = conn.cursor()
    cur.execute(f"SELECT count(*) FROM {dataset.table}")
    nindex = int(cur.fetchone()[0])
    if nindex != BASE_ROWS:
        raise RuntimeError(
            f"{dataset.table} has {nindex} rows, expected {BASE_ROWS}")

    cur.execute(
        "SELECT indexdef FROM pg_indexes "
        "WHERE schemaname = current_schema() AND tablename = %s "
        "AND indexdef LIKE '%%USING hnsw%%'",
        (dataset.table,),
    )
    definitions = [row[0] for row in cur.fetchall()]
    if not any(dataset.operator_class in definition for definition in definitions):
        raise RuntimeError(
            f"{dataset.table} has no HNSW index using {dataset.operator_class}: "
            f"{definitions}")

    cur.execute("SHOW debug_io_direct")
    debug_io_direct = cur.fetchone()[0]
    if "data" not in {value.strip() for value in debug_io_direct.split(",")}:
        raise RuntimeError(
            f"debug_io_direct is {debug_io_direct!r}; expected data Direct I/O")

    cur.execute("SHOW shared_buffers")
    shared_buffers = cur.fetchone()[0]
    cur.execute(
        "SELECT pg_size_bytes(current_setting('shared_buffers')), pg_size_bytes(%s)",
        (f"{buffer_mb}MB",),
    )
    actual_bytes, expected_bytes = cur.fetchone()
    if actual_bytes != expected_bytes:
        raise RuntimeError(
            f"shared_buffers is {shared_buffers}, expected {buffer_mb}MB")
    cur.close()
    return nindex, debug_io_direct, shared_buffers


def read_bench(cluster: Cluster, dataset: Dataset, version: Version,
               buffer_mb: int, output: Path, pgctl_log_dir: Path,
               progress: Progress) -> None:
    """Cold-cache single-pass benchmark of the index built by build_index()."""
    # the query files hold 1,000 vectors in the column "embedding"
    queries = read_parquet(dataset.query_file, "embedding", dataset.dimension)
    if len(queries) < NQUERIES:
        raise RuntimeError(
            f"{dataset.query_file} has {len(queries)} queries, expected {NQUERIES}")
    vectors = queries[:NQUERIES]

    # A fresh server, so that every buffer of the index starts out cold.
    restart_server(
        cluster, pgctl_log_dir / f"{dataset.name}_ef{EF_SEARCH}_postgres.log", timeout=60)

    conn = connect(cluster)
    try:
        nindex, debug_io_direct, shared_buffers = verify_runtime(
            conn, dataset, buffer_mb)
        print(f"Starting cold single-pass: {dataset.name}, ef={EF_SEARCH}", flush=True)
        cur = conn.cursor()
        cur.execute("SET enable_seqscan = off")
        cur.execute("SET track_io_timing = on")
        cur.execute("SET hnsw.ef_search = %s", (EF_SEARCH,))
        cur.close()

        dropped = drop_os_page_cache(conn)
        progress.note("queries")
        latencies: list[float] = []
        shared_hits = 0
        shared_reads = 0
        wall_start = time.perf_counter()

        for index, vector in enumerate(vectors):
            cur = conn.cursor()
            cur.execute(
                f"""
                EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON)
                SELECT id FROM {dataset.table}
                ORDER BY embedding {dataset.operator} %s::vector
                LIMIT %s
                """,
                (vector_literal(vector), K),
            )
            document = cur.fetchone()[0][0]
            cur.close()

            plan = document["Plan"]
            if not has_index_scan(plan):
                raise RuntimeError(f"Query {index} did not use an index scan")
            shared_hits += int(plan.get("Shared Hit Blocks", 0))
            shared_reads += int(plan.get("Shared Read Blocks", 0))
            latencies.append(float(document["Execution Time"]))
            progress.update(index + 1, len(vectors), f"{index + 1:,}/{len(vectors):,} queries")

            if (index + 1) % 250 == 0 or index + 1 == len(vectors):
                print(
                    f"  performance ef={EF_SEARCH}: {index + 1}/{len(vectors)}",
                    flush=True,
                )
        wall_seconds = time.perf_counter() - wall_start
    finally:
        conn.close()

    total_blocks = shared_hits + shared_reads
    row = {
        "dataset": dataset.name,
        "variant": version.label,
        "commit": version.commit,
        "metric": dataset.metric,
        "nindex": nindex,
        "nqueries": len(vectors),
        "m": M,
        "ef_construction": EF_CONSTRUCTION,
        "ef_search": EF_SEARCH,
        "k": K,
        "buffersize": f"{buffer_mb}MB",
        "shared_buffers_actual": shared_buffers,
        "direct_io": "on",
        "debug_io_direct_actual": debug_io_direct,
        "recall_at_k": "",
        "execution_qps": 1000.0 * len(latencies) / sum(latencies),
        "wall_qps": len(latencies) / wall_seconds,
        "wall_seconds": wall_seconds,
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "latency_p99_ms": percentile(latencies, 99),
        "avg_buffers_hit": shared_hits / len(latencies),
        "avg_buffers_read": shared_reads / len(latencies),
        "buffer_hit_rate": shared_hits / total_blocks if total_blocks else 1.0,
        "cache_files_advised": dropped,
    }
    formatted = {
        key: (f"{value:.6f}" if isinstance(value, float) else value)
        for key, value in row.items()
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(formatted)
    print(f"Saved: {output}", flush=True)


# ---------------------------------- driver ---------------------------------

def index_csv_path(work_dir: Path, label: str) -> Path:
    return work_dir / "index_sizes" / f"{label}_index_sizes.csv"


def per_dataset_index_csv(work_dir: Path, label: str, dataset: str) -> Path:
    return work_dir / "index_sizes" / f"{label}_{dataset}_index.csv"


def bench_csv_path(work_dir: Path, label: str, commit: str,
                   dataset: str, buffer_mb: int) -> Path:
    return (work_dir / label / f"{commit[:4]}_{dataset}"
            / f"read_bench_BufferSize{buffer_mb}MB.csv")


def index_csv_complete(path: Path, datasets: list[str]) -> bool:
    if not path.exists():
        return False
    try:
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, csv.Error):
        return False
    return sorted(row["dataset"] for row in rows) == sorted(datasets)


def valid_bench_csv(path: Path, dataset: str, label: str, commit: str,
                    buffer_mb: int) -> bool:
    if not path.exists():
        return False
    try:
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        return (
            len(rows) == 1
            and rows[0]["dataset"] == dataset
            and rows[0]["variant"] == label
            and rows[0]["commit"] == commit
            and int(rows[0]["ef_search"]) == EF_SEARCH
            and int(rows[0]["nqueries"]) == NQUERIES
            and rows[0]["buffersize"] == f"{buffer_mb}MB"
            and rows[0]["direct_io"] == "on"
            and rows[0]["debug_io_direct_actual"] == "data"
            and rows[0]["recall_at_k"] == ""
            and float(rows[0]["execution_qps"]) > 0.0
        )
    except (KeyError, ValueError, csv.Error, OSError):
        return False


def read_buffer_map(path: Path, datasets: list[str]) -> dict[str, int]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    mapping = {row["dataset"]: int(row["buffer_50pct_mb"]) for row in rows}
    missing = [name for name in datasets if name not in mapping]
    if missing:
        raise ValueError(f"{path} has no rows for: {missing}")
    return mapping


def merge_index_csv(work_dir: Path, label: str, datasets: list[str]) -> Path:
    output = index_csv_path(work_dir, label)
    rows: list[dict] = []
    fieldnames: list[str] | None = None
    for dataset in datasets:
        path = per_dataset_index_csv(work_dir, label, dataset)
        if not path.exists():
            raise RuntimeError(f"missing index CSV: {path}")
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if fieldnames is None:
                fieldnames = reader.fieldnames
            for row in reader:
                rows.append(row)
    if not rows or fieldnames is None:
        raise RuntimeError(f"index CSV is empty: {output}")
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output


def configure_base(cluster: Cluster, work_dir: Path) -> None:
    """Base configuration: one build worker and Direct I/O. shared_buffers and
    maintenance_work_mem are set per dataset right before its build."""
    temp_log = work_dir / "logs" / "config_server.log"
    was_running = pg_is_running(cluster)
    if not was_running:
        start_server(cluster, temp_log)
    try:
        psql = cluster.pg_install / "bin" / "psql"
        probe = subprocess.run(
            [str(psql), "-h", "localhost", "-p", str(cluster.port),
             "-d", "postgres", "-A", "-t", "-c",
             "SELECT current_setting('block_size')"],
            capture_output=True, text=True, check=True,
        )
        actual = int(probe.stdout.strip())
        if actual != PAGE_SIZE:
            raise RuntimeError(
                f"cluster block_size={actual} does not match page_size={PAGE_SIZE}")
        for statement in (
            "ALTER SYSTEM SET max_parallel_maintenance_workers = '0'",
            "ALTER SYSTEM SET debug_io_direct = 'data'",
        ):
            psql_statement(cluster, statement)
    finally:
        if not was_running:
            stop_server(cluster)


def build_one_dataset(cluster: Cluster, version: Version, dataset: Dataset,
                      work_dir: Path, log_dir: Path, progress: Progress) -> Path:
    sb = dataset.build_shared_buffers
    mwm = dataset.build_mwm
    psql_statement(cluster, f"ALTER SYSTEM SET shared_buffers = '{sb}MB'")
    psql_statement(cluster, f"ALTER SYSTEM SET maintenance_work_mem = '{mwm}MB'")
    psql_statement(cluster,
                   "ALTER SYSTEM SET max_parallel_maintenance_workers = '0'")
    psql_statement(cluster, "ALTER SYSTEM SET debug_io_direct = 'data'")
    restart_server(cluster, log_dir / f"build_{version.label}_{dataset.name}_restart.log")

    output = per_dataset_index_csv(work_dir, version.label, dataset.name)
    with logged(log_dir / f"{version.label}_{dataset.name}_index_build.log"):
        notices = build_index(cluster, dataset, version, mwm, output, progress)
    if not output.exists():
        raise RuntimeError(f"index CSV was not written: {output}")
    with output.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1 or rows[0]["dataset"] != dataset.name:
        raise RuntimeError(f"unexpected index CSV content: {output}")
    # A layout that was skipped or failed is only reported as a WARNING; the
    # index then has the default layout and its results would not be usable.
    if version.done_marker and not any(
            version.done_marker in notice for notice in notices):
        raise RuntimeError(
            f"{version.label}/{dataset.name}: the build did not report "
            f"'{version.done_marker}', the index is not in the method's "
            "layout; stopping.")
    return output


def set_query_buffer(cluster: Cluster, buffer_mb: int, log_dir: Path) -> None:
    psql_statement(cluster, f"ALTER SYSTEM SET shared_buffers = '{buffer_mb}MB'")
    restart_server(cluster, log_dir / "query_buffersize_restart.log")


def run_bench(cluster: Cluster, version: Version, dataset: Dataset,
              buffer_mb: int, output: Path, log_dir: Path, progress: Progress) -> None:
    with logged(log_dir / f"{version.label}_{dataset.name}_{buffer_mb}MB.log"):
        read_bench(cluster, dataset, version, buffer_mb, output, log_dir / "pgctl",
                   progress)
    if not valid_bench_csv(output, dataset.name, version.label,
                           version.commit, buffer_mb):
        raise RuntimeError(f"result validation failed: {output}")


def rewrite_summary(work_dir: Path, datasets: list[str],
                   versions: list[Version]) -> int:
    rows: dict[tuple[str, str], dict] = {}
    for version in versions:
        combo_dir = work_dir / version.label
        if not combo_dir.exists():
            continue
        for csv_path in sorted(combo_dir.glob(
                f"{version.commit[:4]}_*/read_bench_*.csv")):
            with csv_path.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    rows[(row["variant"], row["dataset"])] = row
    if not rows:
        return 0
    dataset_order = {name: i for i, name in enumerate(datasets)}
    variant_order = {v.label: i for i, v in enumerate(versions)}
    ordered = sorted(
        rows.values(),
        key=lambda row: (variant_order.get(row["variant"], 99),
                         dataset_order.get(row["dataset"], 99)),
    )
    output = work_dir / SUMMARY_NAME
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ordered[0]))
        writer.writeheader()
        writer.writerows(ordered)
    print(f"summary written: {output} ({len(ordered)} rows)", flush=True)
    return len(ordered)


def variant_complete(work_dir: Path, version: Version,
                     buffer_map: dict[str, int] | None,
                     datasets: list[str]) -> bool:
    index_csv = index_csv_path(work_dir, version.label)
    if not index_csv_complete(index_csv, datasets) or buffer_map is None:
        return False
    return all(
        valid_bench_csv(
            bench_csv_path(work_dir, version.label, version.commit,
                           dataset, buffer_map[dataset]),
            dataset, version.label, version.commit, buffer_map[dataset],
        )
        for dataset in datasets
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Main experiment: 5 methods (Deep100K by default, other "
                    "datasets once staged), per-dataset maintenance_work_mem / "
                    "shared_buffers")
    parser.add_argument("--result-dir", required=True, type=Path)
    parser.add_argument("--repo-dir", type=Path, default=BUILD_SRC,
                        help="build worktree holding pg_install/ and pgdata/")
    parser.add_argument("--variants", nargs="+", default=["baseline", "GPO"],
                        choices=[v.label for v in VERSION_SPECS])
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS,
                        choices=list(DATASETS))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--settle-seconds", type=int, default=0,
                        help="quiet seconds between the builds of a method and "
                             "its first query benchmark")
    parser.add_argument("--keep-source", action="store_true")
    args = parser.parse_args()
    args.datasets = list(dict.fromkeys(args.datasets))
    args.result_dir = args.result_dir.resolve()
    args.repo_dir = args.repo_dir.resolve()
    return args


def main() -> int:
    args = parse_args()
    console = Console(sys.stdout)
    sys.stdout = console
    progress = Progress(console)
    progress.start()
    try:
        return run_experiment(args, progress)
    except KeyboardInterrupt:
        # Ctrl-C: run_experiment() has already restored the worktree and the
        # cluster in its finally block
        print("interrupted", flush=True)
        return 130
    finally:
        progress.stop()


def run_experiment(args: argparse.Namespace, progress: Progress) -> int:
    versions = [v for v in resolve_versions() if v.label in args.variants]
    if not any(v.label == "baseline" for v in versions):
        raise SystemExit("--variants must include baseline: the query buffer of a "
                         "dataset is 50% of the baseline index size")
    selected = [DATASETS[name] for name in args.datasets]
    dataset_names = [dataset.name for dataset in selected]
    cluster = cluster_for(args.repo_dir)
    if not cluster.pgdata.exists():
        raise RuntimeError(f"cluster data directory does not exist: {cluster.pgdata}")
    work_dir = args.result_dir / PAGE_DIR
    log_dir = work_dir / "logs"
    (work_dir / "index_sizes").mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    environment = command_environment(cluster)

    if git_status_lines(args.repo_dir):
        raise RuntimeError("repository work tree is not clean; "
                           "commit or clean it before running.")
    restore_ref = git_head_ref(args.repo_dir)
    was_running = pg_is_running(cluster)
    print(f"cluster: pgdata={cluster.pgdata} port={cluster.port} "
          f"page_size={PAGE_SIZE} (running={was_running}), "
          f"restore ref={restore_ref}", flush=True)

    configure_base(cluster, work_dir)
    if pg_is_running(cluster):
        stop_server(cluster)

    buffer_map: dict[str, int] | None = None
    baseline = next(v for v in versions if v.label == "baseline")
    baseline_index = index_csv_path(work_dir, baseline.label)
    if index_csv_complete(baseline_index, dataset_names):
        buffer_map = read_buffer_map(baseline_index, dataset_names)

    # Steps of the progress line: per method its install, per dataset a build
    # and the queries; the restore at the end.
    skipped = [version for version in versions
               if args.resume and variant_complete(work_dir, version,
                                                   buffer_map, dataset_names)]
    to_run = [version for version in versions if version not in skipped]
    progress.set_total(len(to_run) * (1 + 2 * len(selected))
                       + (0 if args.keep_source else 1))
    for version in skipped:
        print(f"SKIP version: {version.label}, index and all results complete.",
              flush=True)

    try:
        for version in to_run:
            if version.label != "baseline" and buffer_map is None:
                raise RuntimeError(
                    f"{version.label} needs the buffer tiers of baseline; "
                    "run baseline first.")

            print(f"=== version {version.label} / {version.commit[:8]} "
                  f"({version.branch}) ===", flush=True)
            progress.begin(f"{version.label}: install", "compiling pgvector")
            install_version(args.repo_dir, cluster, log_dir, version.label,
                            version.commit, environment)
            progress.end()
            server_log = log_dir / f"{version.label}_server.log"
            start_server(cluster, server_log)
            try:
                for dataset in selected:
                    print(f"--- build {version.label} / {dataset.name} "
                          f"(mwm={dataset.build_mwm}MB, "
                          f"sb={dataset.build_shared_buffers}MB) ---", flush=True)
                    progress.begin(f"{version.label} / {dataset.name}: build index",
                                   "server restart")
                    build_one_dataset(cluster, version, dataset, work_dir, log_dir,
                                      progress)
                    progress.end()
                merge_index_csv(work_dir, version.label, dataset_names)

                if version.label == "baseline":
                    buffer_map = read_buffer_map(
                        index_csv_path(work_dir, version.label), dataset_names)

                settle_before_bench(cluster, version.label, args.settle_seconds)

                for dataset in selected:
                    buffer_mb = buffer_map[dataset.name]
                    output = bench_csv_path(work_dir, version.label,
                                            version.commit, dataset.name, buffer_mb)
                    progress.begin(f"{version.label} / {dataset.name}: queries",
                                   "server restart")
                    if args.resume and valid_bench_csv(
                        output, dataset.name, version.label, version.commit,
                        buffer_mb,
                    ):
                        print(f"SKIP complete: {output}", flush=True)
                        progress.end("skipped")
                        continue
                    output.parent.mkdir(parents=True, exist_ok=True)
                    if output.exists():
                        output.unlink()
                    for attempt in (1, 2):
                        try:
                            set_query_buffer(cluster, buffer_mb, log_dir)
                            run_bench(cluster, version, dataset,
                                      buffer_mb, output, log_dir, progress)
                            break
                        except Exception as error:  # noqa: BLE001 -- any failure is retried once
                            if attempt == 2:
                                raise
                            print(f"warning: {version.label}/{dataset.name} query benchmark "
                                  f"failed ({error}); retrying once after a restart",
                                  flush=True)
                            stop_server(cluster)
                            start_server(cluster, server_log)
                            progress.note("server restart")
                    progress.end()
            finally:
                stop_server(cluster)
            rewrite_summary(work_dir, dataset_names, versions)
        rewrite_summary(work_dir, dataset_names, versions)
    finally:
        if not args.keep_source:
            progress.begin("restore build worktree", "compiling pgvector")
            try:
                restore_repo(args.repo_dir, cluster, log_dir, restore_ref,
                             environment)
                start_server(cluster, log_dir / "restore_server.log")
                psql_statement(cluster, "ALTER SYSTEM RESET debug_io_direct")
                psql_statement(cluster,
                               "ALTER SYSTEM SET shared_buffers = '128MB'")
                restart_server(cluster, log_dir / "post_restore_restart.log")
                if not was_running:
                    stop_server(cluster)
                    print("cluster left stopped, as before the experiment.", flush=True)
                else:
                    print("cluster config restored and left running.", flush=True)
                progress.end()
            except Exception as error:  # noqa: BLE001 -- restore failures must be visible
                progress.end("FAILED")
                print(f"warning: failed to restore repository/cluster: {error}",
                      file=sys.stderr, flush=True)

    print("main experiment complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
