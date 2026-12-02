#!/usr/bin/env bash
# GPO one-click benchmark pipeline: main experiment of baseline and GPO by
# default (the other methods with --variants, see scripts/experiment.py).
#
#   ./run_all.sh                 # worktree -> postgres(8KB) -> cluster -> main experiment -> figures
#   ./run_all.sh --stage main    # a single stage: env | worktree | postgres | cluster | main | figures | clean
#   ./run_all.sh --dry-run       # print the planned commands
#   ./run_all.sh -- --variants baseline TurboCharging SEN ATL GPO   # all five methods (everything
#                                                                 # after "--" goes to scripts/experiment.py)
#
# The driver checks out and compiles the selected methods inside the detached
# worktree build/src; the main working tree is never switched. It shows one
# progress line per step (install, index build, queries, restore). Ctrl-C
# stops the run at once, also in the middle of an index build, and restores
# the worktree and the cluster before it exits.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_SRC="$REPO/build/src"
RESULTS="$REPO/results"
WORK="$RESULTS/main/pagesize_8KB"
PY=python3

STAGE=""
DRY_RUN=0
DRIVER_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage) STAGE="${2:-}"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --) shift; DRIVER_ARGS=("$@"); break ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

run() {
    echo "+ $*"
    if [[ $DRY_RUN -eq 0 ]]; then "$@"; fi
}
run_in() {
    local cwd="$1"; shift
    echo "+ (cd $cwd) $*"
    if [[ $DRY_RUN -eq 0 ]]; then (cd "$cwd" && "$@"); fi
}

stage_env() {
    echo "== env: dependency check =="
    run $PY - <<'EOF'
import importlib.util, shutil, sys
missing = [m for m in ("numpy", "pyarrow", "psutil", "psycopg2", "matplotlib", "pandas")
           if importlib.util.find_spec(m) is None]
tools = [t for t in ("make", "gcc", "flex", "bison", "git") if shutil.which(t) is None]
if missing or tools:
    sys.exit(f"missing python modules: {missing}; missing tools: {tools}\n"
             "fix with: pip install -r requirements.txt  and  apt install <tools>")
print("environment OK")
EOF
}

stage_worktree() {
    echo "== worktree: prepare build/src =="
    if [[ -e $BUILD_SRC/.git ]]; then
        echo "build/src already exists, reusing"
    else
        run git -C "$REPO" worktree add --detach "$BUILD_SRC" pg_orig
    fi
}

stage_postgres() {
    stage_worktree
    echo "== postgres: blocksize 8KB -> build/src/pg_install =="
    if [[ -x $BUILD_SRC/pg_install/bin/pg_ctl ]]; then
        echo "pg_install already built, skipping (delete it to force)"
    else
        run_in "$BUILD_SRC/postgres" ./configure --prefix="$BUILD_SRC/pg_install" \
            --with-blocksize=8 --without-icu
        run_in "$BUILD_SRC/postgres" make -j"$(nproc)"
        run_in "$BUILD_SRC/postgres" make install
    fi
    stage_cluster
}

stage_cluster() {
    echo "== cluster: initdb + iotest database =="
    local pgdata="$BUILD_SRC/pgdata" bin="$BUILD_SRC/pg_install/bin" user
    user="$(id -un)"
    if [[ ! -f $pgdata/PG_VERSION ]]; then
        run "$bin/initdb" -D "$pgdata" -U "$user" --encoding=UTF8 --locale=C
    else
        echo "pgdata already initialized, reusing"
    fi
    if ! "$bin/pg_ctl" status -D "$pgdata" >/dev/null 2>&1; then
        run "$bin/pg_ctl" start -D "$pgdata" -l "$pgdata/bootstrap.log" -w -t 60
    fi
    local has_db=0
    if [[ $DRY_RUN -eq 0 ]] && "$bin/psql" -h localhost -p 5432 -U "$user" -d postgres -tAc \
        "SELECT 1 FROM pg_database WHERE datname = 'iotest'" | grep -q 1; then
        has_db=1
    fi
    if [[ $has_db -eq 0 ]]; then
        run "$bin/createdb" -h localhost -p 5432 -U "$user" iotest
    else
        echo "database iotest already exists, reusing"
    fi
}

stage_main() {
    echo "== main experiment: baseline + GPO (default) x Deep100K, 8KB pages =="
    stage_postgres
    run $PY "$REPO/scripts/experiment.py" \
        --result-dir "$RESULTS/main" --resume "${DRIVER_ARGS[@]+"${DRIVER_ARGS[@]}"}"
}

stage_figures() {
    echo "== figures: main-result 2x2 (QPS / buffer hit rate / mean latency / build time) =="
    mkdir -p "$RESULTS/figures"
    run $PY "$REPO/scripts/plot.py" --result-dir "$WORK" --output-dir "$RESULTS/figures"
    echo "figures and source-data CSVs written to $RESULTS/figures"
}

stage_clean() {
    echo "== clean: remove intermediate experiment outputs =="
    run rm -rf "$RESULTS/main"
}

ALL_STAGES=(env worktree postgres main figures clean)
if [[ -z $STAGE ]]; then
    for s in "${ALL_STAGES[@]}"; do "stage_$s"; done
else
    "stage_$STAGE"
fi
