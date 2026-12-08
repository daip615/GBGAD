"""Generate the 7-by-4 ROC grid for the 28 datasets in manuscript Fig. 2."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import auc, roc_curve

from evaluate_gmean import MethodSpec, find_score_file, load_scores
from experiment_data import load_experiment_dataset, match_dataset_path

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATASET_PANELS = (
    ("glass.npz", "Glass"),
    ("Hepatitis.npz", "Hep"),
    ("Ionosphere.npz", "Ion"),
    ("Lymphography.npz", "Lym"),
    ("mammography.npz", "Mam"),
    ("mnist.npz", "Mnist"),
    ("musk.npz", "Musk"),
    ("PageBlocks.npz", "Pb"),
    ("pendigits.npz", "Pen"),
    ("Pima.npz", "Pima"),
    ("annthyroid.npz", "Ann"),
    ("satellite.npz", "Sat"),
    ("satimage-2.npz", "Sat-2"),
    ("shuttle.npz", "Shuttle"),
    ("Stamps.npz", "Stamps"),
    ("thyroid.npz", "Thy"),
    ("vowels.npz", "Vowels"),
    ("Waveform.npz", "Wave"),
    ("WBC.npz", "Wbc"),
    ("WDBC.npz", "Wdbc"),
    ("wine.npz", "Wine"),
    ("breastw.npz", "Breastw"),
    ("campaign.npz", "Camp"),
    ("cardio.npz", "Cardio"),
    ("MVTec-AD_bottle.npz", "Bottle"),
    ("MVTec-AD_hazelnut.npz", "Hazelnut"),
    ("MVTec-AD_leather.npz", "Leather"),
    ("MVTec-AD_tile.npz", "Tile"),
)

# Retain the historical CBLOF style slot so the paper's curves keep their styles.
STYLE_ORDER = (
    "KNN",
    "LOF",
    "CBLOF",
    "ECOD",
    "ADOD",
    "DAGMM",
    "DDAE",
    "DeepSVDD",
    "DeepIForest",
    "SLAD",
    "LUNAR",
    "MGBOD",
    "UniCAD",
    "GBMOD",
    "GBGAD",
)

BASE_COLORS = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#4e79a7",
    "#59a14f",
    "#f28e2b",
    "#b07aa1",
    "#76b7b2",
)

BASE_MARKERS = (
    "o",
    "s",
    "^",
    "v",
    "D",
    "P",
    "X",
    "<",
    ">",
    "h",
    "p",
    "d",
    "8",
    "+",
)

BASE_LINESTYLES = (
    "-",
    "--",
    "-.",
    ":",
)

@dataclass(frozen=True)
class Curve:
    fpr: np.ndarray
    tpr: np.ndarray
    auc_value: float


def prepare_curves(
    datasets_dir: Path, methods: list[MethodSpec],
) -> dict[str, dict[str, Curve]]:
    curves: dict[str, dict[str, Curve]] = {}
    available = sorted(datasets_dir.glob("*.npz"))
    for filename, abbreviation in DATASET_PANELS:
        dataset_path = match_dataset_path(available, filename)
        if dataset_path is None:
            raise FileNotFoundError(datasets_dir / filename)
        dataset = load_experiment_dataset(dataset_path)
        labels = dataset.labels
        if labels is None or not np.array_equal(np.unique(labels), [0, 1]):
            raise ValueError(f"Expected binary labels (0 = normal, 1 = anomaly) in {dataset_path}.")
        method_curves: dict[str, Curve] = {}
        for method in methods:
            path = find_score_file(dataset_path, method)
            scores = load_scores(path, expected_count=labels.size, expected_labels=labels)
            fpr, tpr, _ = roc_curve(labels, scores)
            method_curves[method.name] = Curve(fpr, tpr, float(auc(fpr, tpr)))
        curves[abbreviation] = method_curves
    return curves


def build_method_styles(methods: list[MethodSpec]) -> dict[str, dict[str, object]]:
    styles: dict[str, dict[str, object]] = {}
    baseline_index = 0
    for method in methods:
        if method.name.upper() == "GBGAD":
            styles[method.name] = {
                "color": "#d62728",
                "marker": "*",
                "linestyle": "-",
                "linewidth": 1.55,
                "markersize": 4.2,
                "zorder": 5,
            }
            continue
        styles[method.name] = {
            "color": BASE_COLORS[baseline_index % len(BASE_COLORS)],
            "marker": BASE_MARKERS[baseline_index % len(BASE_MARKERS)],
            "linestyle": BASE_LINESTYLES[(baseline_index // len(BASE_COLORS)) % len(BASE_LINESTYLES)],
            "linewidth": 0.9,
            "markersize": 2.2,
            "zorder": 3,
        }
        baseline_index += 1
    return styles


def apply_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.65,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "savefig.facecolor": "white",
        }
    )


def plot_roc_grid(
    curves: dict[str, dict[str, Curve]],
    methods: list[MethodSpec],
    output_dir: Path,
    dpi: int,
    save_pdf: bool,
    method_styles: dict[str, dict[str, object]] | None = None,
) -> None:
    if len(curves) != 28:
        raise ValueError(f"Expected 28 datasets for a 7x4 grid, received {len(curves)}.")

    apply_publication_style()
    styles = method_styles if method_styles is not None else build_method_styles(methods)
    figure, axes = plt.subplots(7, 4, figsize=(15.8, 22.2), squeeze=False)

    for axis, (abbreviation, method_curves) in zip(axes.flat, curves.items(), strict=True):
        for method in methods:
            curve = method_curves[method.name]
            style = styles[method.name]
            point_count = len(curve.fpr)
            mark_every = max(1, point_count // 9)
            axis.plot(
                curve.fpr * 100.0,
                curve.tpr * 100.0,
                label=method.name,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=style["linewidth"],
                marker=style["marker"],
                markersize=style["markersize"],
                markevery=mark_every,
                markerfacecolor=style["color"],
                markeredgecolor=style["color"],
                drawstyle="steps-post",
                alpha=0.95,
                zorder=style["zorder"],
            )

        axis.plot(
            [0.0, 100.0],
            [0.0, 100.0],
            color="#b7b7b7",
            linestyle="--",
            linewidth=0.55,
            zorder=1,
        )
        axis.set_xlim(0.0, 100.0)
        axis.set_ylim(0.0, 100.0)
        axis.set_xticks(np.arange(0.0, 101.0, 20.0))
        axis.set_yticks(np.arange(0.0, 101.0, 20.0))
        axis.tick_params(axis="both", labelsize=7.1, length=2.5, width=0.55, pad=1.5)
        axis.set_xlabel("FPR (%)", fontsize=7.8, labelpad=1.5)
        axis.set_ylabel("TPR (%)", fontsize=7.8, labelpad=1.5)
        axis.set_title(f"Dataset: {abbreviation}", fontsize=9.3, pad=4.0)
        axis.grid(True, color="#e8e8e8", linewidth=0.4, linestyle="-", alpha=0.75)
        axis.set_axisbelow(True)
        axis.legend(
            loc="lower right",
            ncol=3,
            fontsize=6.2,
            frameon=True,
            fancybox=False,
            edgecolor="#777777",
            framealpha=0.88,
            borderpad=0.25,
            labelspacing=0.20,
            columnspacing=0.52,
            handlelength=1.45,
            handletextpad=0.28,
            markerscale=0.90,
        )
    figure.subplots_adjust(
        left=0.055,
        right=0.992,
        top=0.992,
        bottom=0.025,
        wspace=0.25,
        hspace=0.38,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "roc_comparison_7x4.png"
    figure.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.04)
    print(f"Saved {png_path}")
    if save_pdf:
        pdf_path = output_dir / "roc_comparison_7x4.pdf"
        figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
        print(f"Saved {pdf_path}")
    plt.close(figure)


def save_auc_summary(
    curves: dict[str, dict[str, Curve]],
    methods: list[MethodSpec],
    output_path: Path,
) -> None:
    fieldnames = ["dataset_abbr"] + [method.name for method in methods]
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for abbreviation, method_curves in curves.items():
            row: dict[str, str] = {"dataset_abbr": abbreviation}
            for method in methods:
                row[method.name] = f"{method_curves[method.name].auc_value:.8f}"
            writer.writerow(row)
    print(f"Saved {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-dir", type=Path, default=ROOT / "datasets" / "Classical")
    parser.add_argument("--gbgad-scores-dir", type=Path, default=ROOT / "outputs" / "GBGAD",
                        help="Directory containing the CSVs saved by export_gbgad_scores.py.")
    parser.add_argument("--baseline-scores-dir", type=Path,
                        help="Directory containing one subdirectory per baseline. "
                             "Omit to plot GBGAD alone.")
    parser.add_argument("--lunar-scores-dir", type=Path,
                        help="Override the LUNAR subdirectory for the full comparison.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "roc")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()
    if args.dpi < 100:
        parser.error("--dpi must be at least 100.")
    if args.lunar_scores_dir is not None and args.baseline_scores_dir is None:
        parser.error("--lunar-scores-dir requires --baseline-scores-dir.")

    gbgad = MethodSpec("GBGAD", args.gbgad_scores_dir)
    methods = [gbgad]
    if args.baseline_scores_dir is not None:
        methods = [
            MethodSpec(name, args.baseline_scores_dir / name)
            for name in STYLE_ORDER if name not in {"CBLOF", "GBGAD"}
        ]
        if args.lunar_scores_dir is not None:
            methods = [
                MethodSpec("LUNAR", args.lunar_scores_dir) if method.name == "LUNAR" else method
                for method in methods
            ]
        methods.append(gbgad)
    method_styles = build_method_styles([MethodSpec(name, ROOT) for name in STYLE_ORDER])
    curves = prepare_curves(args.datasets_dir, methods)
    plot_roc_grid(curves, methods, args.output_dir, args.dpi, not args.no_pdf, method_styles)
    save_auc_summary(curves, methods, args.output_dir / "roc_auc_summary_7x4.csv")


if __name__ == "__main__":
    main()
