from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter

import re

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "outputs" / "noise" / "tables"
DEFAULT_OUTPUT = ROOT / "outputs" / "noise" / "fig5.png"

MARKERS = ("o", "s", "^", "v", "D", "P", "X", "<", ">", "h", "p", "8", "d", "*")


DATASET_ALIASES = {
    "annthyroid": "Annthyroid",
    "breastw": "BreastW",
    "campaign": "Campaign",
    "cardio": "Cardio",
    "glass": "Glass",
    "Hepatitis": "Hepatitis",
    "Ionosphere": "Ionosphere",
    "Lymphography": "Lymph",
    "mammography": "Mammography",
    "mnist": "MNIST",
    "musk": "Musk",
    "PageBlocks": "PageBlocks",
    "pendigits": "Pendigits",
    "Pima": "Pima",
    "satellite": "Satellite",
    "satimage-2": "Satimage-2",
    "shuttle": "Shuttle",
    "Stamps": "Stamps",
    "thyroid": "Thyroid",
    "vowels": "Vowels",
    "Waveform": "Waveform",
    "WBC": "WBC",
    "WDBC": "WDBC",
    "wine": "Wine",
    "MVTec-AD_bottle": "Bottle",
    "MVTec-AD_hazelnut": "Hazelnut",
    "MVTec-AD_leather": "Leather",
    "MVTec-AD_tile": "Tile",
}


def display_dataset_name(filename: str) -> str:
    stem = re.sub(r"^\d+_", "", Path(filename).stem)
    return DATASET_ALIASES.get(stem, stem.replace("_", " "))


ORIGINAL_PLOT_BOX_ASPECT = 0.6615177363
ORIGINAL_FIGURE_HEIGHT_OVER_WIDTH = 0.3628011086774378


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot stacked GBGAD/UniCAD noise curves using the original paper's panel proportions."
    )
    parser.add_argument("--gbgad-input", type=Path, default=DEFAULT_DATA / "GBGAD_AUROC.csv")
    parser.add_argument("--unicad-input", type=Path, default=DEFAULT_DATA / "UniCAD_AUROC.csv")
    parser.add_argument("--width", type=float, default=14.4)
    parser.add_argument("--height", type=float)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--y-min", type=float, default=0.0)
    parser.add_argument("--y-max", type=float, default=1.01)
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def load_wide_auc(path: Path) -> tuple[list[str], np.ndarray, dict]:
    raw = path.read_bytes()
    reader = csv.DictReader(raw.decode("utf-8-sig").splitlines())
    levels = [i / 20 for i in range(11)]
    expected = ["dataset", *[f"beta={b:.2f}" for b in levels]]
    if reader.fieldnames != expected:
        raise ValueError(f"Expected dataset and beta=0.00 through beta=0.50 columns: {path}")
    datasets, values, averages = [], [], None
    for row in reader:
        name = row["dataset"].strip()
        if not name:
            raise ValueError(f"Empty dataset name: {path}")
        scores = [float(row[key]) for key in expected[1:]]
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in scores):
            raise ValueError(f"Invalid AUROC values for {name}: {path}")
        if name.upper() == "AVG":
            if averages is not None:
                raise ValueError(f"Repeated AVG row: {path}")
            averages = scores
            continue
        name = Path(name).stem
        if name in datasets:
            raise ValueError(f"Repeated dataset {name}: {path}")
        datasets.append(name)
        values.append(scores)
    if len(datasets) != 28 or averages is None:
        raise ValueError(f"Expected 28 datasets and one AVG row: {path}")
    array = np.asarray(values, dtype=float)
    if any(abs(fmean(array[:, i]) - averages[i]) > 1e-8 for i in range(11)):
        raise ValueError(f"AVG does not match the 28 dataset values: {path}")
    return datasets, array, {
        "path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(),
        "dataset_count": len(datasets), "beta_count": len(levels),
        "unplotted_aggregate_rows": ["AVG"], "reported_mean_auc": averages,
    }


def apply_style(single_column: bool = False) -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 7 if single_column else 11,
        "axes.labelsize": 7 if single_column else 12,
        "axes.titlesize": 8 if single_column else 12,
        "axes.linewidth": 0.7 if single_column else 1.05,
        "xtick.labelsize": 6.3 if single_column else 10,
        "ytick.labelsize": 6.3 if single_column else 10,
        "xtick.direction": "in", "ytick.direction": "in",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def check_panel_alignment(figure: plt.Figure, output: Path) -> dict:
    figure.canvas.draw()
    try:
        from audit_panel_alignment import require_matplotlib_panel_alignment
    except ImportError:
        axes = figure.axes
        rectangles = [axis.get_window_extent().bounds for axis in axes]
        if len(rectangles) != 4:
            raise ValueError("Expected a 2-by-2 grid of comparable plot panels.")
        groups = [(0, 1, (1, 2, 3)), (2, 3, (1, 2, 3)),
                  (0, 2, (0, 2, 3)), (1, 3, (0, 2, 3))]
        for first, second, coordinates in groups:
            for coordinate in coordinates:
                difference_pt = abs(rectangles[first][coordinate] - rectangles[second][coordinate]) * 72 / figure.dpi
                if difference_pt > 1.5:
                    raise ValueError("The final plot rectangles are not aligned.")
        report = {"status": "PASS", "backend": "matplotlib", "plot_rectangles_px": rectangles,
                  "tolerance_pt": 1.5}
        output.with_suffix(".alignment.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    return require_matplotlib_panel_alignment(
        figure, json_out=output.with_suffix(".alignment.json"),
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True,
    )


def grid_outside_legend(axis: plt.Axes, legend) -> None:
    """Retain the original dashed grid without running grid strokes through legend text."""
    bounds = axis.transData.inverted().transform(
        legend.get_window_extent().padded(3 * axis.figure.dpi / 72)
    )
    left, bottom = bounds[0]
    right, top = bounds[1]
    x_min, x_max = axis.get_xlim()
    y_min, y_max = axis.get_ylim()
    style = dict(color="#B5B5B5", linestyle="--", linewidth=0.4, alpha=0.55, zorder=0.5)
    for x in axis.get_xticks():
        if x_min <= x <= x_max:
            if left < x < right:
                if bottom > y_min:
                    axis.vlines(x, y_min, min(bottom, y_max), **style)
                if top < y_max:
                    axis.vlines(x, max(top, y_min), y_max, **style)
            else:
                axis.vlines(x, y_min, y_max, **style)
    for y in axis.get_yticks():
        if y_min <= y <= y_max:
            if bottom < y < top:
                if left > x_min:
                    axis.hlines(y, x_min, min(left, x_max), **style)
                if right < x_max:
                    axis.hlines(y, max(right, x_min), x_max, **style)
            else:
                axis.hlines(y, x_min, x_max, **style)


def plot_comparison(args: argparse.Namespace) -> None:
    if args.height is None:
        args.height = args.width * (2 * ORIGINAL_FIGURE_HEIGHT_OVER_WIDTH + 0.02)
    if args.width <= 0 or args.height <= 0:
        raise ValueError("Figure dimensions must be positive.")
    datasets, gbgad, gbgad_source = load_wide_auc(args.gbgad_input)
    unicad_datasets, unicad, unicad_source = load_wide_auc(args.unicad_input)
    if set(datasets) != set(unicad_datasets):
        raise ValueError("Both methods must contain the same 28 datasets.")
    unicad = unicad[[unicad_datasets.index(name) for name in datasets], :]
    levels = np.asarray([i / 20 for i in range(11)])
    apply_style(single_column=False)
    scale = args.width / 14.4
    figure, axes = plt.subplots(2, 2, figsize=(args.width, args.height), sharey=True)
    figure.subplots_adjust(left=0.055, right=0.99, top=0.94, bottom=0.055,
                           hspace=0.24, wspace=0.10)
    colors = plt.get_cmap("tab20")(np.linspace(0, 1, 14))
    legends = []
    for row, (method, values) in enumerate((("GBGAD", gbgad), ("UniCAD", unicad))):
        for column in range(2):
            axis = axes[row, column]
            first = column * 14
            for local_index, i in enumerate(range(first, first + 14)):
                axis.plot(levels, values[i], color=colors[local_index], marker=MARKERS[local_index],
                          markersize=4.5 * scale, markeredgewidth=0.45 * scale,
                          linewidth=1.35 * scale,
                          label=display_dataset_name(datasets[i]))
            axis.set_box_aspect(ORIGINAL_PLOT_BOX_ASPECT)
            axis.set_title(f"Datasets {first + 1}\N{EN DASH}{first + 14}", fontsize=12 * scale,
                           pad=8 * scale, fontweight="normal")
            axis.set_xlabel(r"Noise level $\beta$", fontsize=12 * scale, labelpad=6 * scale)
            axis.set_ylabel("AUROC", fontsize=12 * scale, labelpad=6 * scale)
            axis.set_xlim(0, 0.5)
            axis.set_xticks(levels)
            axis.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            axis.set_yticks(np.arange(0, 1.01, 0.2))
            axis.set_ylim(args.y_min, args.y_max)
            axis.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
            axis.tick_params(length=4 * scale, width=1.0 * scale, labelsize=10 * scale, pad=4 * scale)
            axis.tick_params(axis="y", pad=12 * scale)
            axis.grid(False)
            axis.set_axisbelow(True)
            legend = axis.legend(loc="lower left", ncol=2, fontsize=10 * scale,
                                 frameon=True, framealpha=0.90, edgecolor="#A8A8A8",
                                 handlelength=1.55, handletextpad=0.45, columnspacing=0.85,
                                 borderpad=0.45, labelspacing=0.36, borderaxespad=0.4)
            legend.get_frame().set_linewidth(0.8 * scale)
            legends.append((axis, legend))
    figure.canvas.draw()
    # Reuse the former header space, keeping every plot's original dimensions.
    shift = 18 * scale / (72 * args.height)
    for axis in axes.flat:
        position = axis.get_position()
        axis.set_position([position.x0, position.y0 + shift, position.width, position.height])
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    caption_positions = []
    for row, method in enumerate(("GBGAD", "UniCAD")):
        label_bottom = min(axis.xaxis.label.get_window_extent(renderer).y0 for axis in axes[row])
        caption_top = (label_bottom - 3 * scale * figure.dpi / 72) / figure.bbox.height
        group_center = (axes[row, 0].get_position().x0 + axes[row, 1].get_position().x1) / 2
        figure.text(group_center, caption_top, f"({chr(97 + row)}) {method}",
                    ha="center", va="top", fontsize=14 * scale)
        caption_positions.append({"method": method, "top_y_fraction": caption_top})
    for axis, legend in legends:
        grid_outside_legend(axis, legend)
    output = args.output.with_suffix(".png")
    output.parent.mkdir(parents=True, exist_ok=True)
    alignment = check_panel_alignment(figure, output)
    for suffix in (".png", ".pdf", ".svg"):
        figure.savefig(output.with_suffix(suffix), dpi=args.dpi)
        print(f"Saved {output.with_suffix(suffix).resolve()}", flush=True)
    metadata = {
        "layout": "two stacked method panels, each retaining the original 14+14 dataset layout",
        "plot_grid": [2, 2], "datasets_per_plot": 14,
        "method_labels": "below each two-plot method group",
        "caption_positions": caption_positions,
        "original_plot_height_over_width": ORIGINAL_PLOT_BOX_ASPECT,
        "measured_plot_aspects": [axis.get_window_extent().height / axis.get_window_extent().width
                                  for axis in axes.flat],
        "width_inches": args.width, "height_inches": args.height,
        "inputs": {"GBGAD": gbgad_source, "UniCAD": unicad_source},
        "datasets": datasets, "beta_values": levels.tolist(), "data_points_plotted": 616,
        "transform": "none; source AUROC values plotted directly",
        "alignment_status": alignment.get("status", alignment.get("verdict", "checked")),
    }
    output.with_suffix(".data.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.y_min >= args.y_max:
        raise ValueError("--y-min must be smaller than --y-max.")
    plot_comparison(args)


if __name__ == "__main__":
    main()
