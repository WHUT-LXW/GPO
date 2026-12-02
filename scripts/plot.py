#!/usr/bin/env python3
"""
Figures of the main experiment, rendered as PNG from the as-run CSVs of
results/main/pagesize_8KB (cold-cache single-pass, ef_search=200, buffer
tier = baseline index size x 50%):

    main-results         one bar group per dataset and method, in four panels:
                           top left      QPS, normalized to Baseline = 1
                           top right     buffer hit rate, absolute
                           bottom left   mean latency, normalized to Baseline = 1
                           bottom right  build time, normalized to Baseline = 1
    latency-mean         a latency statistic on its own (datasets only)   --figures latency
    indexsize            index size relative to Baseline on its own       --figures indexsize

All bars share one style -- 6.371 pt wide with the fill patterns of the
paper figure -- and the main figure one legend. Every panel shows
all datasets and all methods found in the results (Baseline is required, the
other methods appear in the order Baseline, TurboCharging, SEN, ATL, GPO);
the four panels of the main figure add their average (Avg), the figures on
their own show the datasets only. Each panel and figure comes with a
<name>_source_data.csv of the plotted values. The result directory of a
method is discovered at runtime (<method>/<commit4>_<dataset>), so the figures
work for whatever commits the branch names resolve to.

Usage:
    python3 scripts/plot.py                   # the main figure into results/figures
    python3 scripts/plot.py --figures latency --latency p95   # one on its own
    python3 scripts/plot.py --figures indexsize
    python3 scripts/plot.py --metric latency_p95_ms   # another metric in the QPS panel

Arguments:
    --result-dir    pagesize_8KB directory of the main experiment
                    [default: results/main/pagesize_8KB]
    --output-dir    figures and source-data CSVs                   [default: results/figures]
    --figures       figures to render: main, latency, indexsize      [default: main]
    --metric        metric of the QPS panel: execution_qps, wall_qps,
                    latency_p50_ms, latency_p95_ms, latency_p99_ms, buffer_hit_rate
                    [default: execution_qps]
    --latency       statistic of the latency panel and figure: mean, p50, p95
                    [default: mean]
    --page-size     size of one panel in inches as WIDTH,HEIGHT     [default: 3.5039,2.7559]
    --bar-width     bar width in points; it does not scale with the figure width
                    [default: 6.371, the paper figure's bar width]
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_DIR / "results" / "main" / "pagesize_8KB"
OUTPUT_DIR = PROJECT_DIR / "results" / "figures"
EF_SEARCH = 200
PNG_DPI = 600

# Bar width in points, measured on the paper figure
# (overleaf-vldb/fig08-result-latency-mean.pdf). It does not scale with the
# figure width: a wider figure only moves the groups further apart.
BAR_WIDTH_PT = 6.371

# The dot pattern of a bar, also measured on the paper figure: a staggered
# lattice centred in the bar, 1.37 pt between neighbouring columns and 3.5 pt
# between rows, its outermost column at least 1 pt from the bar edges.
DOT_STEP_X_PT = 1.37
DOT_STEP_Y_PT = 3.5
DOT_EDGE_PT = 1.0
DOT_SIZE_PT = 0.9

# Plotting order of the datasets; a figure shows those present in the results.
DATASET_ORDER = ("Deep100K", "SIFT100K", "Glove100K", "NYTimes100K")
DATASET_TICKS = {
    "Deep100K": "Deep",
    "SIFT100K": "SIFT",
    "Glove100K": "Glove",
    "NYTimes100K": "NYTimes",
    "Avg": "Avg",
}

# (variant dir, legend label, fill color, bar pattern)
# Legend and bar order, left to right: Baseline, TurboCharging, SEN, ATL, GPO.
# Colors: Baseline light gray / TurboCharging orange / SEN-ATL-GPO a
# light-to-dark blue ramp (SEN lightest, GPO darkest).
SERIES = (
    ("baseline", "Baseline", "#D3D3D3", "forward"),
    ("TurboCharging", "TurboCharging", "#E6A05A", "horizontal"),
    ("SEN", "SEN", "#9DC3E6", "backward"),
    ("ATL", "ATL", "#5B9BD5", "cross"),
    ("GPO", "GPO", "#1F4E79", "dots"),
)

# Geometry of one panel as fractions of its width and height: the left and
# bottom margins hold the tick labels and axis labels, the strip on top the
# legend. The main figure places four panels of this size on one canvas, two
# per row; ROW_GAP leaves room for the tick labels of the upper row.
PANEL_LEFT, PANEL_RIGHT = 0.17, 0.98
PANEL_BOTTOM, LEGEND_STRIP, ROW_GAP = 0.15, 0.12, 0.09
PANEL_WIDTH = PANEL_RIGHT - PANEL_LEFT
PANEL_HEIGHT = 1.0 - LEGEND_STRIP - PANEL_BOTTOM
GRID_HEIGHT = LEGEND_STRIP + 2 * PANEL_HEIGHT + ROW_GAP + PANEL_BOTTOM

# The legend of a panel and of the main figure sits above what it labels.
LEGEND_STYLE = {
    "loc": "lower center",
    "handlelength": 0.8,
    "handletextpad": 0.35,
    "columnspacing": 0.60,
    "borderaxespad": 0.0,
}

# One SERIES entry of each method drawn: (variant dir, legend label, color, pattern)
Series = tuple[tuple[str, str, str, str], ...]

# QPS-panel metric -> (y label, file-name tag)
QPS_METRICS = {
    "execution_qps": ("QPS", "qps"),
    "wall_qps": ("Wall QPS", "wall-qps"),
    "latency_p50_ms": ("Median latency", "latency-p50"),
    "latency_p95_ms": ("P95 latency", "latency-p95"),
    "latency_p99_ms": ("P99 latency", "latency-p99"),
    "buffer_hit_rate": ("Buffer hit rate", "hitrate"),
}
# latency-figure statistic -> (y label, file-name tag, column the value is read from)
LATENCY_STATS = {
    "mean": ("Mean latency", "mean", "execution_qps"),
    "p50": ("P50 latency", "p50", "latency_p50_ms"),
    "p95": ("P95 latency", "p95", "latency_p95_ms"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the figures of the main experiment as PNG.")
    parser.add_argument("--result-dir", type=Path, default=RESULT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--figures", nargs="+", choices=list(FIGURES), default=["main"])
    parser.add_argument("--metric", choices=list(QPS_METRICS), default="execution_qps",
                        help="metric of the upper-left panel of the main figure")
    parser.add_argument("--latency", choices=list(LATENCY_STATS), default="mean",
                        help="statistic of the latency panel and of the latency figure")
    parser.add_argument("--page-size", default="3.5039,2.7559",
                        help="size of one panel in inches as WIDTH,HEIGHT")
    parser.add_argument("--bar-width", type=float, default=BAR_WIDTH_PT,
                        help="bar width in points, independent of the figure width")
    return parser.parse_args()


def apply_style() -> None:
    # Text sizes are 5% larger than the original pass (7.0/7.5/8.0 family),
    # applied uniformly across the main and sensitivity bar figures.
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.35,
            "axes.labelsize": 7.875,
            "axes.spines.right": True,
            "axes.spines.top": True,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 7.35,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "legend.frameon": False,
            "legend.fontsize": 7.875,
        }
    )


# ------------------------------------------------------------------- data ---

def datasets_in_results(result_dir: Path) -> tuple[str, ...]:
    """Datasets with a completed experiment, in plotting order.

    Read from the baseline build table, so the figures show whatever the
    experiment produced: Deep100K alone, or more datasets once staged.
    """
    metadata = pd.read_csv(result_dir / "index_sizes" / "baseline_index_sizes.csv")
    done = set(metadata["dataset"])
    return tuple(d for d in DATASET_ORDER if d in done)


def plot_groups(datasets: tuple[str, ...]) -> tuple[str, ...]:
    """Groups on the x axis: the datasets, plus their average when there are several."""
    return datasets + ("Avg",) if len(datasets) > 1 else datasets


def variants_in_results(result_dir: Path) -> Series:
    """The methods with results, as SERIES entries in plotting order.

    Read from the merged build tables of the methods, so the figures show
    whatever the experiment produced: baseline and GPO alone, or more methods
    when the driver was given --variants. Baseline comes first in SERIES and
    its results are checked by the caller.
    """
    return tuple(
        series for series in SERIES
        if (result_dir / "index_sizes" / f"{series[0]}_index_sizes.csv").is_file()
    )


def baseline_buffer_50pct(result_dir: Path, dataset: str) -> int:
    """Return the experiment's baseline-defined 50% buffer size in MB."""
    metadata_path = result_dir / "index_sizes" / "baseline_index_sizes.csv"
    metadata = pd.read_csv(metadata_path)
    match = metadata.loc[metadata["dataset"] == dataset, "buffer_50pct_mb"]
    if len(match) != 1:
        raise ValueError(
            f"Expected one 50% buffer entry for {dataset}, found {len(match)}"
        )
    return int(match.iloc[0])


def find_commit_short(result_dir: Path, variant: str, dataset: str) -> str:
    """The 4-character commit prefix of the method's result directory
    (<variant>/<commit4>_<dataset>).  The driver names that directory after
    the commit it resolved from the branch name, so no prefix is pinned here.
    """
    combo_dirs = sorted((result_dir / variant).glob(f"*_{dataset}"))
    if len(combo_dirs) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {variant}/*_{dataset} in {result_dir}, "
            f"found {[path.name for path in combo_dirs]}"
        )
    return combo_dirs[0].name.split("_", 1)[0]


def load_plot_data(result_dir: Path, metric: str, datasets: tuple[str, ...],
                   series: Series) -> pd.DataFrame:
    """Load one observation per dataset and variant for the requested metric."""
    records: list[dict[str, object]] = []
    for dataset in datasets:
        buffer_mb = baseline_buffer_50pct(result_dir, dataset)
        for variant, label, _, _ in series:
            commit_short = find_commit_short(result_dir, variant, dataset)
            csv_path = (
                result_dir
                / variant
                / f"{commit_short}_{dataset}"
                / f"read_bench_BufferSize{buffer_mb}MB.csv"
            )
            if not csv_path.is_file():
                raise FileNotFoundError(f"Missing benchmark CSV: {csv_path}")

            frame = pd.read_csv(csv_path)
            if metric not in frame.columns:
                raise ValueError(f"Metric {metric!r} is absent from {csv_path.name}")
            selected = frame.loc[frame["ef_search"] == EF_SEARCH]
            if len(selected) != 1:
                raise ValueError(
                    f"Expected one ef_search={EF_SEARCH} row in {csv_path.name}, "
                    f"found {len(selected)}"
                )
            row = selected.iloc[0]
            if not str(row["commit"]).startswith(commit_short):
                raise ValueError(
                    f"Commit mismatch in {csv_path.name}: "
                    f"{row['commit']} does not start with {commit_short}"
                )
            value = float(row[metric])
            if not np.isfinite(value):
                raise ValueError(f"Non-finite {metric} in {csv_path.name}")
            records.append(
                {
                    "dataset": dataset,
                    "variant": variant,
                    "method": label,
                    "commit_short": commit_short,
                    "commit_full": str(row["commit"]),
                    "buffer_fraction": 0.50,
                    "buffer_mb": buffer_mb,
                    "ef_search": EF_SEARCH,
                    "metric": metric,
                    "value": value,
                }
            )

    data = pd.DataFrame.from_records(records)
    expected = len(datasets) * len(series)
    if len(data) != expected:
        raise AssertionError(
            f"Expected {expected} plotted observations, found {len(data)}"
        )
    return data


def load_latency_data(result_dir: Path, statistic: str, datasets: tuple[str, ...],
                      series: Series) -> pd.DataFrame:
    """One latency statistic per dataset and variant, normalized to Baseline."""
    _, _, source = LATENCY_STATS[statistic]
    data = load_plot_data(result_dir, source, datasets, series)
    if statistic == "mean":
        # execution_qps equals 1000 / mean execution time
        data["value"] = 1000.0 / data["value"]
        data["metric"] = "latency_mean_ms"
    return normalize_to_baseline(data)


def index_row(result_dir: Path, variant: str, dataset: str) -> dict:
    """The row of index_sizes/<variant>_<dataset>_index.csv."""
    path = result_dir / "index_sizes" / f"{variant}_{dataset}_index.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing index CSV: {path}")
    with path.open(newline="") as handle:
        return next(csv.DictReader(handle))


def load_index_sizes(result_dir: Path, datasets: tuple[str, ...],
                    series: Series) -> list[dict]:
    """Index size of each method relative to Baseline (= 1)."""
    records = []
    for variant, _, _, _ in series:
        for dataset in datasets:
            index_mib = float(index_row(result_dir, variant, dataset)["index_bytes"]) / 2**20
            records.append({"variant": variant, "dataset": dataset, "index_mib": index_mib})
    baseline = {r["dataset"]: r["index_mib"] for r in records if r["variant"] == "baseline"}
    for record in records:
        record["index_norm"] = record["index_mib"] / baseline[record["dataset"]]
    return records


def load_build_times(result_dir: Path, datasets: tuple[str, ...],
                    series: Series) -> pd.DataFrame:
    """One build-time observation per dataset and variant."""
    records: list[dict[str, object]] = []
    for variant, label, _, _ in series:
        for dataset in datasets:
            row = index_row(result_dir, variant, dataset)
            if row["reused_existing"] == "True":
                raise ValueError(f"Index for {dataset} was reused, not rebuilt")
            value = float(row["build_seconds"])
            if not value > 0:
                raise ValueError(f"Invalid build_seconds for {dataset}")
            records.append(
                {
                    "dataset": dataset,
                    "variant": variant,
                    "method": label,
                    "commit_short": row["commit"][:4],
                    "commit_full": row["commit"],
                    "metric": "build_seconds",
                    "value": value,
                }
            )
    return pd.DataFrame.from_records(records)


def normalize_to_baseline(data: pd.DataFrame) -> pd.DataFrame:
    """Divide each value by its dataset's Baseline value (Baseline -> 1)."""
    normalized = data.copy()
    baseline = (
        normalized.loc[normalized["variant"] == "baseline"]
        .set_index("dataset")["value"]
        .rename("baseline_value")
    )
    if len(baseline) != data["dataset"].nunique():
        raise ValueError(
            f"Expected one Baseline observation per dataset, found {len(baseline)}"
        )
    normalized = normalized.join(baseline, on="dataset")
    normalized["value_normalized"] = normalized["value"] / normalized["baseline_value"]
    return normalized


def add_average_group(data: pd.DataFrame) -> pd.DataFrame:
    """Append an 'Avg' group: per-method mean over the datasets.

    The plotted height is the mean of the per-dataset normalized values,
    so the Baseline Avg bar stays exactly 1. A single-dataset experiment has
    nothing to average and is returned unchanged.
    """
    if data["dataset"].nunique() == 1:
        return data
    meta_cols = [
        col
        for col in data.columns
        if col not in ("dataset", "variant", "value", "baseline_value", "value_normalized")
    ]
    meta = data.drop_duplicates("variant").set_index("variant")[meta_cols]
    averaged = (
        data.groupby("variant", sort=False)
        .agg(value=("value", "mean"), value_normalized=("value_normalized", "mean"))
        .reset_index()
        .join(meta, on="variant")
    )
    averaged["dataset"] = "Avg"
    averaged["baseline_value"] = float(
        averaged.loc[averaged["variant"] == "baseline", "value"].iloc[0]
    )
    return pd.concat([data, averaged[list(data.columns)]], ignore_index=True)


# ------------------------------------------------------------------ style ---

def diagonal_segments(
    left: float,
    right: float,
    height: float,
    ymax: float,
) -> list[tuple[float, float, float, float]]:
    """Return sparse forward-diagonal segments contained inside a rectangle."""
    rise = ymax * 0.060
    step = ymax * 0.085
    slope = rise / (right - left)
    segments: list[tuple[float, float, float, float]] = []
    intercept = -rise
    while intercept <= height:
        x0, y0 = left, intercept
        x1, y1 = right, intercept + rise
        if y0 < 0:
            x0 = left + (-intercept) / slope
            y0 = 0.0
        if y1 > height:
            x1 = left + (height - intercept) / slope
            y1 = height
        if x0 <= x1 and y1 >= 0:
            segments.append((x0, y0, x1, y1))
        intercept += step
    return segments


def add_pattern(
    ax: plt.Axes,
    bar: mpl.patches.Rectangle,
    pattern: str,
    ymax: float,
) -> None:
    """Draw a local vector pattern without page-wide PDF hatch resources.

    ymax is the scale the pattern density follows: the top of the y axis.
    """
    left = float(bar.get_x())
    right = left + float(bar.get_width())
    height = float(bar.get_height())
    # Dark fills (e.g. the darkest blue) need light strokes to stay readable.
    red, green, blue, _ = mpl.colors.to_rgba(bar.get_facecolor())
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    edge = "#FFFFFF" if luminance < 0.40 else "#3A3A3A"

    if pattern in {"forward", "backward", "cross"}:
        directions = {
            "forward": ("forward",),
            "backward": ("backward",),
            "cross": ("forward", "backward"),
        }[pattern]
        for x0, y0, x1, y1 in diagonal_segments(left, right, height, ymax):
            for direction in directions:
                px0, px1 = x0, x1
                if direction == "backward":
                    px0, px1 = left + right - x0, left + right - x1
                ax.plot(
                    [px0, px1],
                    [y0, y1],
                    color=edge,
                    linewidth=0.38,
                    solid_capstyle="butt",
                    zorder=4,
                )
    elif pattern == "dots":
        # The steps are on the page (points), so the lattice does not depend on
        # the scales of the axes; the limits of both axes must be set by now.
        inverse = ax.transData.inverted()
        pixel = ax.figure.dpi / 72          # display pixels per point

        def per_point(x: float, y: float) -> np.ndarray:
            return (inverse.transform((x * pixel, y * pixel))
                    - inverse.transform((0, 0)))

        step_x = per_point(DOT_STEP_X_PT, 0)[0]
        step_y = per_point(0, DOT_STEP_Y_PT)[1]
        margin = per_point(DOT_EDGE_PT, 0)[0]
        columns = int(((right - left) / 2 - margin) / step_x)
        centre = (left + right) / 2
        ks = np.arange(-columns, columns + 1)
        for row, ypos in enumerate(np.arange(step_y, height, step_y), start=1):
            # neighbouring rows take turns between the odd and the even columns
            xs = centre + ks[np.abs(ks) % 2 == row % 2] * step_x
            ax.plot(xs, np.full_like(xs, ypos), linestyle="none", marker="o",
                    markersize=DOT_SIZE_PT, markeredgewidth=0,
                    markerfacecolor=edge, markeredgecolor=edge, zorder=4)
    elif pattern == "horizontal":
        spacing = ymax * 0.10
        ys = np.arange(spacing * 0.5, height, spacing)
        for ypos in ys:
            ax.plot([left, right], [ypos, ypos], color=edge, linewidth=0.38, zorder=4)


# ---------------------------------------------------------------- panels ---

@dataclass(frozen=True)
class Panel:
    """The content of one bar-chart panel and the tag of its source-data CSV."""

    tag: str
    data: pd.DataFrame
    groups: tuple[str, ...]
    series: Series         # the methods drawn, one bar each per group
    column: str            # the plotted column: normalized or absolute value
    ylabel: str
    ymax: float
    pattern_ymax: float
    yticks: np.ndarray | None = None
    percent: bool = False


def qps_panel(result_dir: Path, datasets: tuple[str, ...], metric: str,
             series: Series) -> Panel:
    """QPS (or another read-benchmark metric) relative to Baseline."""
    ylabel, tag = QPS_METRICS[metric]
    data = add_average_group(
        normalize_to_baseline(load_plot_data(result_dir, metric, datasets, series))
    )
    ymax = float(data["value_normalized"].max())
    return Panel(
        tag, data, plot_groups(datasets), series, "value_normalized", ylabel,
        ymax * 1.14 if ymax > 0 else 1.0, pattern_ymax=ymax,
    )


def hitrate_panel(result_dir: Path, datasets: tuple[str, ...], series: Series) -> Panel:
    """Buffer hit rate, absolute."""
    data = load_plot_data(result_dir, "buffer_hit_rate", datasets, series)
    data["value_normalized"] = data["value"]
    return Panel(
        "hitrate", add_average_group(data), plot_groups(datasets), series, "value",
        "Buffer hit rate", 0.95, pattern_ymax=0.95, percent=True,
    )


def indexsize_panel(result_dir: Path, datasets: tuple[str, ...], series: Series) -> Panel:
    """Index size relative to Baseline (datasets only, no Avg group)."""
    data = pd.DataFrame.from_records(load_index_sizes(result_dir, datasets, series))
    ymax = 1.14 * float(data["index_norm"].max())
    return Panel(
        "indexsize", data, datasets, series, "index_norm", "Index size", ymax,
        pattern_ymax=ymax, yticks=np.arange(0.0, 1.21, 0.2),
    )


def buildtime_panel(result_dir: Path, datasets: tuple[str, ...], series: Series) -> Panel:
    """Build time relative to Baseline."""
    data = add_average_group(
        normalize_to_baseline(load_build_times(result_dir, datasets, series))
    )
    ymax = float(data["value_normalized"].max())
    return Panel(
        "buildtime", data, plot_groups(datasets), series, "value_normalized",
        "Construction time", ymax * 1.14 if ymax > 0 else 1.0,
        pattern_ymax=ymax,
    )


def latency_panel(result_dir: Path, datasets: tuple[str, ...], statistic: str,
                 series: Series, average: bool) -> Panel:
    """One latency statistic relative to Baseline, with the Avg group when asked."""
    ylabel, tag, _ = LATENCY_STATS[statistic]
    data = load_latency_data(result_dir, statistic, datasets, series)
    if average:
        data = add_average_group(data)
    ymax = 1.14 * float(data["value_normalized"].max())
    return Panel(
        f"latency-{tag}", data, plot_groups(datasets) if average else datasets, series,
        "value_normalized", ylabel, ymax, pattern_ymax=ymax,
    )


def draw_panel(ax: plt.Axes, panel: Panel, bar_width_pt: float, *,
               xlabel: bool = True, legend: bool = False) -> None:
    """Grouped bar chart of one panel on ax, one bar per method and group.

    Every group gets one unit of the x axis, so the width of the axes (the
    figure width) only sets the distance between the groups; the bars keep
    bar_width_pt whatever the figure width and the number of methods are.
    panel.ymax is the top of the y axis, panel.pattern_ymax the scale the bar
    patterns are drawn for (the top of the y axis unless the axis has head
    room). panel.yticks fixes the tick positions, otherwise the y axis uses
    the 1/2/5 decimal series.
    """
    x = np.arange(len(panel.groups), dtype=float)
    ax.set_xlim(-0.5, len(panel.groups) - 0.5)
    axes_width_pt = ax.get_position().width * ax.figure.get_figwidth() * 72
    pitch_pt = axes_width_pt / len(panel.groups)
    if len(panel.series) * bar_width_pt > pitch_pt:
        raise ValueError(
            f"{len(panel.series)} bars of {bar_width_pt} pt do not fit in a group "
            f"distance of {pitch_pt:.1f} pt: widen the figure or use --bar-width"
        )
    width = bar_width_pt / pitch_pt
    offsets = (np.arange(len(panel.series)) - (len(panel.series) - 1) / 2) * width

    # before the bars: their patterns read the scale of the axes
    ax.set_ylim(0, panel.ymax)

    for offset, (variant, label, color, pattern) in zip(offsets, panel.series):
        subset = (
            panel.data.loc[panel.data["variant"] == variant]
            .set_index("dataset")
            .loc[list(panel.groups)]
        )
        bars = ax.bar(
            x + offset,
            subset[panel.column].to_numpy(),
            width=width,
            color=color,
            edgecolor="#333333",
            linewidth=0.50,
            label=label,
            zorder=3,
        )
        for bar in bars:
            add_pattern(ax, bar, pattern, panel.pattern_ymax)

    if panel.yticks is not None:
        ax.set_yticks(panel.yticks)
    else:
        # Restrict y ticks to the 1/2/5 decimal series (one-decimal labels):
        # matplotlib's extended steps include 0.25/0.4/0.8, which creep in when
        # a metric's range shrinks and double the tick count with two-decimal
        # labels (e.g. buffer hit rate peaks at 1.58 normalized).
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    if panel.percent:
        ax.yaxis.set_major_formatter(
            mpl.ticker.FuncFormatter(lambda value, _pos: f"{value * 100:.0f}%")
        )
    ax.set_xticks(x, [DATASET_TICKS[dataset] for dataset in panel.groups])
    ax.set_ylabel(panel.ylabel)
    if xlabel:
        ax.set_xlabel("Datasets")
    ax.grid(False)
    ax.tick_params(top=True, right=True, labeltop=False, labelright=False)
    if legend:
        ax.legend(bbox_to_anchor=(0.5, 1.02), ncol=len(panel.series), **LEGEND_STYLE)


def write_source(panel: Panel, path: Path) -> None:
    """CSV of the plotted values next to the figure."""
    panel.data.to_csv(path, index=False)


def save_figure(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(f"{stem}.png", dpi=PNG_DPI, bbox_inches=None)
    plt.close(fig)
    print(f"{stem}.png")


# ---------------------------------------------------------------- figures ---

def figure_main(result_dir: Path, output_dir: Path, datasets: tuple[str, ...],
                series: Series, panel_size: tuple[float, float], bar_width_pt: float,
                metric: str, latency_statistic: str) -> None:
    """The 2 x 2 main-result figure, one shared legend above the upper row."""
    apply_style()
    panels = (
        (qps_panel(result_dir, datasets, metric, series), hitrate_panel(result_dir, datasets, series)),
        (latency_panel(result_dir, datasets, latency_statistic, series, average=True),
         buildtime_panel(result_dir, datasets, series)),
    )
    width, height = panel_size
    fig = plt.figure(figsize=(2 * width, GRID_HEIGHT * height))
    for row in range(2):
        for column in range(2):
            # Axes positions in fractions of the canvas: two panels wide,
            # GRID_HEIGHT panels tall; row 0 is the upper one.
            left = (column + PANEL_LEFT) / 2
            bottom = (PANEL_BOTTOM + (1 - row) * (PANEL_HEIGHT + ROW_GAP)) / GRID_HEIGHT
            ax = fig.add_axes([left, bottom, PANEL_WIDTH / 2, PANEL_HEIGHT / GRID_HEIGHT])
            draw_panel(ax, panels[row][column], bar_width_pt, xlabel=(row == 1))
    handles, labels = fig.axes[0].get_legend_handles_labels()
    legend_bottom = (PANEL_BOTTOM + 2 * PANEL_HEIGHT + ROW_GAP + 0.02 * PANEL_HEIGHT) / GRID_HEIGHT
    fig.legend(handles, labels, bbox_to_anchor=(0.5, legend_bottom), ncol=len(series),
               **LEGEND_STYLE)
    for row in panels:
        for panel in row:
            write_source(panel, output_dir / f"main-results_{panel.tag}_source_data.csv")
    save_figure(fig, output_dir / "main-results")


def single_panel_figure(panel: Panel, stem: str, output_dir: Path,
                        panel_size: tuple[float, float], bar_width_pt: float) -> None:
    """One panel on its own figure, with its own legend."""
    apply_style()
    fig, ax = plt.subplots(figsize=panel_size)
    fig.subplots_adjust(
        left=PANEL_LEFT, right=PANEL_RIGHT, bottom=PANEL_BOTTOM, top=1.0 - LEGEND_STRIP
    )
    draw_panel(ax, panel, bar_width_pt, legend=True)
    write_source(panel, output_dir / f"{stem}_source_data.csv")
    save_figure(fig, output_dir / stem)


def figure_latency(result_dir: Path, output_dir: Path, datasets: tuple[str, ...],
                   series: Series, panel_size: tuple[float, float], bar_width_pt: float,
                   statistic: str) -> None:
    """A latency statistic relative to Baseline, datasets only."""
    panel = latency_panel(result_dir, datasets, statistic, series, average=False)
    single_panel_figure(panel, panel.tag, output_dir, panel_size, bar_width_pt)


def figure_indexsize(result_dir: Path, output_dir: Path, datasets: tuple[str, ...],
                     series: Series, panel_size: tuple[float, float], bar_width_pt: float) -> None:
    """Index size relative to Baseline, datasets only."""
    panel = indexsize_panel(result_dir, datasets, series)
    single_panel_figure(panel, "indexsize", output_dir, panel_size, bar_width_pt)
    for record in panel.data.itertuples():
        if record.variant == "ATL":
            print(f"{record.dataset:12s} {record.index_mib:8.2f} MiB "
                  f"{100 * (record.index_norm - 1):+6.1f}%")


FIGURES = ("main", "latency", "indexsize")


def main() -> None:
    args = parse_args()
    result_dir = args.result_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not (result_dir / "index_sizes" / "baseline_index_sizes.csv").is_file():
        raise SystemExit(f"no baseline results in {result_dir}: run the experiment first")
    datasets = datasets_in_results(result_dir)
    series = variants_in_results(result_dir)
    width, height = (float(part) for part in args.page_size.split(","))
    size = (width, height)
    if "main" in args.figures:
        figure_main(result_dir, output_dir, datasets, series, size, args.bar_width,
                    args.metric, args.latency)
    if "latency" in args.figures:
        figure_latency(result_dir, output_dir, datasets, series, size, args.bar_width,
                       args.latency)
    if "indexsize" in args.figures:
        figure_indexsize(result_dir, output_dir, datasets, series, size, args.bar_width)


if __name__ == "__main__":
    main()
