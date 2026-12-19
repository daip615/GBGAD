"""Plot AUROC boxplots from the RQ2 neighborhood-size experiment."""
from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import re

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "k_sensitivity"

METHOD_ORDER = ("KNN", "LUNAR", "GBGAD")
REFERENCE_K_VALUES = (2, 5, 10, 15, 20, 50)
METHOD_COLORS = {
    "KNN": "#4C72B0",
    "LUNAR": "#DD8452",
    "GBGAD": "#55A868",
}


def load_complete_case_values(
    path: Path,
) -> tuple[dict[tuple[str, str, int], float], list[str], list[str], list[int]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {path}")
    values: dict[tuple[str, str, int], float] = {}
    datasets: list[str] = []
    seen_datasets: set[str] = set()
    methods: set[str] = set()
    k_values: set[int] = set()
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"dataset", "method", "k", "complete_dataset", "roc_auc_mean"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")
        for row in reader:
            if str(row["complete_dataset"]).strip().lower() not in {"1", "true", "yes"}:
                continue
            dataset = str(row["dataset"]).strip()
            method = str(row["method"]).strip()
            k = int(row["k"])
            value = float(row["roc_auc_mean"])
            if not math.isfinite(value):
                raise ValueError(f"Non-finite AUROC for {dataset}, {method} at k={k}.")
            key = (dataset, method, k)
            if key in values:
                raise ValueError(f"Duplicate AUROC row for {dataset}, {method} at k={k}.")
            values[key] = value
            if dataset not in seen_datasets:
                datasets.append(dataset)
                seen_datasets.add(dataset)
            methods.add(method)
            k_values.add(k)
    if not values:
        raise ValueError("No complete-case AUROC values were found in the input CSV.")
    ordered_methods = [method for method in METHOD_ORDER if method in methods]
    ordered_methods.extend(sorted(methods.difference(ordered_methods)))
    return values, datasets, ordered_methods, sorted(k_values)


def load_reference_values(
    directory: Path,
) -> tuple[dict[tuple[str, str, int], float], list[str], list[str], list[int]]:
    """Read the three manuscript AUROC matrices for the neighborhood-size study."""
    values: dict[tuple[str, str, int], float] = {}
    expected_datasets: set[str] = set()
    columns = [f"k={k}" for k in REFERENCE_K_VALUES]

    for method in METHOD_ORDER:
        path = directory / f"{method}_AUROC.csv"
        datasets: set[str] = set()
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != ["dataset", *columns]:
                raise ValueError(f"Unexpected columns in {path}. Expected dataset and {columns}.")
            for row in reader:
                dataset = row["dataset"].strip()
                if dataset.casefold() == "avg":
                    continue
                if not dataset or dataset in datasets:
                    raise ValueError(f"Empty or duplicate dataset in {path}: {dataset!r}.")
                datasets.add(dataset)
                for k, column in zip(REFERENCE_K_VALUES, columns):
                    value = float(row[column])
                    if not 0.0 <= value <= 1.0:
                        raise ValueError(f"Invalid AUROC in {path} for {dataset}, {column}: {value}.")
                    values[(dataset, method, k)] = value
        if not datasets or (expected_datasets and datasets != expected_datasets):
            raise ValueError(f"Dataset identifiers do not match across the AUROC matrices: {path}.")
        expected_datasets = datasets

    # The numbered identifiers encode the panel order used in the manuscript.
    def panel_order(dataset: str) -> tuple[float, str]:
        prefix, separator, _ = dataset.partition("_")
        return (int(prefix) if separator and prefix.isdecimal() else math.inf, dataset.casefold())

    return values, sorted(expected_datasets, key=panel_order), list(METHOD_ORDER), list(REFERENCE_K_VALUES)


def display_dataset_name(dataset: str) -> str:
    stem = Path(dataset).stem
    return re.sub(r"^\d+_", "", stem).replace("_", " ")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Draw publication-style AUROC boxplots for the common neighborhood-size "
            "robustness experiment."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_OUTPUT_DIR
        / "neighborhood_auc_dataset_mean.csv",
        help="CSV from a new run or directory with the manuscript AUROC matrices.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR
        / "neighborhood_auc_boxplot.png",
    )
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument(
        "--expected-datasets",
        type=int,
        default=16,
        help="Require this number of complete datasets; use 0 to disable the check.",
    )
    parser.add_argument("--y-min", type=float, default=0.5)
    parser.add_argument("--musk-y-min", type=float, default=0.0)
    parser.add_argument("--y-max", type=float, default=1.0)
    parser.add_argument(
        "--layout",
        choices=("4x4", "5x3+1"),
        default="4x4",
        help="Subplot arrangement; 5x3+1 places the last panel at bottom center.",
    )
    parser.add_argument("--hide-points", action="store_true", help="Hide individual dataset points.")
    parser.add_argument("--title", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    try:
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError as exc:
        raise ImportError(
            "Matplotlib is required for plotting. "
            "Run python -m pip install -r requirements.txt from the project root."
        ) from exc

    load_values = load_reference_values if args.input.is_dir() else load_complete_case_values
    values, datasets, methods, k_values = load_values(args.input)
    missing_groups = [
        (dataset, method, k)
        for dataset in datasets
        for method in methods
        for k in k_values
        if (dataset, method, k) not in values
    ]
    if missing_groups:
        text = ", ".join(
            f"{dataset}/{method}@k={k}" for dataset, method, k in missing_groups
        )
        raise ValueError(f"The complete-case matrix is incomplete: {text}")
    if args.expected_datasets and len(datasets) != args.expected_datasets:
        raise ValueError(
            f"Expected {args.expected_datasets} complete datasets, found {len(datasets)}: "
            + ", ".join(datasets)
        )

    if not 0.0 <= args.musk_y_min < args.y_min < args.y_max <= 1.0:
        raise ValueError("Require 0 <= --musk-y-min < --y-min < --y-max <= 1.")

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 18,
            "axes.labelsize": 18,
            "axes.titlesize": 18,
            "legend.fontsize": 18,
            "axes.linewidth": 1.1,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 1.0,
            "ytick.major.width": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    if args.layout == "4x4":
        rows, columns = 4, 4
        figure_width = 15.2
        used_indices = list(range(len(datasets)))
    else:
        rows, columns = 6, 3
        figure_width = 11.6
        used_indices = list(range(15)) + [5 * columns + columns // 2]
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(figure_width, 3.25 * rows),
        sharey=False,
    )
    axes_array = np.asarray(axes, dtype=object).reshape(-1)
    used_axes = [axes_array[index] for index in used_indices]
    used_index_set = set(used_indices)
    panel_columns = [index % columns for index in used_indices]
    k_colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.92, len(k_values)))
    point_offsets = np.linspace(-0.18, 0.18, len(k_values))

    for panel_index, (axis, dataset, panel_column) in enumerate(
        zip(used_axes, datasets, panel_columns)
    ):
        dataset_name = display_dataset_name(dataset)
        normalized_dataset_name = dataset_name.casefold()
        is_musk = normalized_dataset_name == "musk"
        is_pageblocks = normalized_dataset_name == "pageblocks"
        panel_y_min = args.musk_y_min if is_musk else args.y_min
        panel_y_max = args.y_max
        positions = np.arange(1, len(methods) + 1, dtype=np.float64)
        distributions = [
            [values[(dataset, method, k)] for k in k_values]
            for method in methods
        ]
        boxplot = axis.boxplot(
            distributions,
            positions=positions,
            widths=0.56,
            patch_artist=True,
            showmeans=False,
            showfliers=False,
            whis=1.5,
            medianprops={"color": "none", "linewidth": 0.0},
            whiskerprops={"color": "#404040", "linewidth": 1.0},
            capprops={"color": "#404040", "linewidth": 1.0},
        )
        for patch, method in zip(boxplot["boxes"], methods):
            color = METHOD_COLORS.get(method, "#8172B2")
            patch.set_facecolor(color)
            patch.set_edgecolor(color)
            patch.set_alpha(0.48)
            patch.set_linewidth(1.15)

        for position, distribution in zip(positions, distributions):
            axis.hlines(
                np.mean(distribution),
                position - 0.28,
                position + 0.28,
                colors="#202020",
                linewidth=1.7,
                zorder=4,
            )

        if not args.hide_points:
            for position, distribution in zip(positions, distributions):
                for offset, value, point_color in zip(
                    point_offsets, distribution, k_colors
                ):
                    below_axis = value < panel_y_min
                    plotted_value = (
                        panel_y_min + 0.012 * (panel_y_max - panel_y_min)
                        if below_axis
                        else value
                    )
                    axis.scatter(
                        position + offset,
                        plotted_value,
                        s=20 if below_axis else 17,
                        marker="v" if below_axis else "o",
                        facecolors=point_color,
                        edgecolors="white",
                        linewidths=0.35,
                        alpha=0.9,
                        zorder=3,
                    )

        axis.set_xticks(positions, methods)
        axis.set_ylim(panel_y_min, panel_y_max)
        if is_musk:
            axis.set_yticks(np.linspace(args.musk_y_min, args.y_max, 6))
        else:
            axis.set_yticks(np.linspace(args.y_min, args.y_max, 6))
        axis.set_title(
            f"({chr(97 + panel_index)}) {dataset_name}",
            fontweight="normal",
        )
        axis.grid(axis="y", color="#B8B8B8", linestyle="--", linewidth=0.65, alpha=0.55)
        axis.set_axisbelow(True)
        if is_musk:
            axis.axhline(0.5, color="#777777", linestyle=":", linewidth=0.9, zorder=0)

        show_y_axis = panel_column == 0 or is_musk or is_pageblocks
        axis.tick_params(axis="y", labelleft=show_y_axis)
        if show_y_axis:
            axis.set_ylabel("AUROC")

    for axis_index, axis in enumerate(axes_array):
        if axis_index not in used_index_set:
            axis.set_visible(False)

    layout_bottom = 0.0
    if not args.hide_points:
        legend_handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=color,
                markeredgecolor="white",
                markersize=8.5,
                label=rf"$k={k}$",
            )
            for k, color in zip(k_values, k_colors)
        ]
        legend_handles.append(
            Line2D([0], [0], color="#202020", linewidth=1.7, label="AVG")
        )
        # Reserve the same physical space below either subplot layout.
        figure_height = figure.get_figheight()
        layout_bottom = 0.8 / figure_height
        figure.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.12 / figure_height),
            ncol=len(legend_handles),
            frameon=False,
            handlelength=1.4,
            handletextpad=0.5,
            columnspacing=1.0,
            borderaxespad=0.0,
        )

    if args.title:
        figure.suptitle(args.title, fontsize=22, fontweight="normal")

    figure.tight_layout(
        rect=(0.0, layout_bottom, 1.0, 0.985 if not args.title else 0.965)
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved {args.output.resolve()}")
    pdf_path = args.output.with_suffix(".pdf")
    try:
        figure.savefig(pdf_path, bbox_inches="tight")
    except PermissionError:
        print(f"Skipped locked PDF output: {pdf_path.resolve()}")
    else:
        print(f"Saved {pdf_path.resolve()}")
    plt.close(figure)
    print(f"Subplots: {len(datasets)} datasets")
    print(f"Observations per method box: {len(k_values)} neighborhood sizes")


if __name__ == "__main__":
    main()
