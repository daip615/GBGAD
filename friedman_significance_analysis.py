"""Reproduce the Friedman, Iman–Davenport, and Nemenyi analysis in Fig. 3."""
from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import f, friedmanchisquare, rankdata, studentized_range


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "reference_results" / "RQ1"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "statistical_tests"
DEFAULT_HIGHLIGHT_METHOD = "GBGAD"
METRIC_FILENAMES = {
    "AUROC": ("RQ1-AUROC.csv", "roc_auc_summary.csv"),
    "AP": ("RQ1-AP.csv", "average_precision_summary.csv"),
    "G-mean": ("RQ1-G_mean.csv", "gmean_matrix.csv"),
}


@dataclass
class FriedmanResult:
    methods: list[str]
    datasets: list[str]
    score_matrix: np.ndarray
    rank_matrix: np.ndarray
    average_scores: np.ndarray
    average_ranks: np.ndarray
    chi_square: float
    p_value: float
    iman_davenport: float
    iman_p_value: float
    critical_difference: float
    alpha: float


def read_wide_metric_csv(path: Path, dataset_column: str = "dataset") -> tuple[list[str], list[str], np.ndarray]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"No header found in {path}.")
        if dataset_column not in reader.fieldnames:
            raise ValueError(
                f"Dataset column '{dataset_column}' was not found in {path}. "
                f"Available columns: {reader.fieldnames}"
            )

        methods = [column for column in reader.fieldnames if column != dataset_column]
        datasets: list[str] = []
        rows: list[list[float]] = []

        for row in reader:
            dataset_name = (row.get(dataset_column) or "").strip()
            if dataset_name.casefold() in {"", "avg"}:
                continue
            values: list[float] = []
            valid = True
            for method in methods:
                raw = (row.get(method) or "").strip()
                if not raw:
                    valid = False
                    break
                try:
                    values.append(float(raw))
                except ValueError:
                    valid = False
                    break
            if valid:
                datasets.append(dataset_name)
                rows.append(values)

    if not rows:
        raise ValueError(f"No complete rows found in {path}.")
    return datasets, methods, np.asarray(rows, dtype=np.float64)


def normalize_dataset_name(name: str) -> str:
    """Normalize dataset identifiers so files with/without .npz can be aligned."""
    return Path(name.strip()).stem.lower()


def align_metric_tables(
    tables: dict[str, tuple[list[str], list[str], np.ndarray]],
) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
    """Align all metric tables to the AUROC dataset and method order."""
    reference_metric = "AUROC"
    reference_datasets, reference_methods, _ = tables[reference_metric]
    reference_dataset_keys = [normalize_dataset_name(name) for name in reference_datasets]

    if len(reference_dataset_keys) != len(set(reference_dataset_keys)):
        raise ValueError("Duplicate normalized dataset names were found in the AUROC table.")
    if len({name.lower() for name in reference_methods}) != len(reference_methods):
        raise ValueError("Duplicate method names were found in the AUROC table.")

    aligned: dict[str, tuple[list[str], list[str], np.ndarray]] = {}
    for metric, (datasets, methods, scores) in tables.items():
        method_index = {name.lower(): idx for idx, name in enumerate(methods)}
        reference_method_keys = [name.lower() for name in reference_methods]
        if set(method_index) != set(reference_method_keys):
            missing = sorted(set(reference_method_keys) - set(method_index))
            extra = sorted(set(method_index) - set(reference_method_keys))
            raise ValueError(
                f"Method columns in {metric} do not match AUROC. Missing={missing}, extra={extra}"
            )

        dataset_index: dict[str, int] = {}
        for idx, name in enumerate(datasets):
            key = normalize_dataset_name(name)
            if key in dataset_index:
                raise ValueError(f"Duplicate normalized dataset name '{key}' in {metric}.")
            dataset_index[key] = idx
        missing = sorted(set(reference_dataset_keys) - set(dataset_index))
        if missing:
            raise ValueError(
                f"Datasets in {metric} do not cover the AUROC datasets. Missing={missing}"
            )

        row_order = [dataset_index[key] for key in reference_dataset_keys]
        column_order = [method_index[key] for key in reference_method_keys]
        aligned_scores = scores[np.ix_(row_order, column_order)]
        aligned[metric] = (reference_datasets.copy(), reference_methods.copy(), aligned_scores)

    return aligned


def filter_methods(
    datasets: list[str],
    methods: list[str],
    scores: np.ndarray,
    selected_methods: list[str] | None,
) -> tuple[list[str], np.ndarray]:
    if not selected_methods:
        return methods, scores

    selected_lookup = {item.strip().lower(): item.strip() for item in selected_methods if item.strip()}
    indices: list[int] = []
    resolved_names: list[str] = []
    for idx, method in enumerate(methods):
        if method.lower() in selected_lookup:
            indices.append(idx)
            resolved_names.append(method)

    missing = sorted(set(selected_lookup) - {name.lower() for name in resolved_names})
    if missing:
        raise ValueError(f"Selected methods not found in input: {missing}")
    if len(indices) < 3:
        raise ValueError("Friedman test requires at least 3 methods.")

    filtered_scores = scores[:, indices]
    return resolved_names, filtered_scores


def compute_friedman_result(
    datasets: list[str],
    methods: list[str],
    scores: np.ndarray,
    alpha: float,
    higher_is_better: bool = True,
) -> FriedmanResult:
    if scores.ndim != 2:
        raise ValueError("Scores must be a 2D matrix shaped as [datasets, methods].")

    n_datasets, n_methods = scores.shape
    if n_datasets < 2:
        raise ValueError("Friedman test requires at least 2 datasets.")
    if n_methods < 3:
        raise ValueError("Friedman test requires at least 3 methods.")

    rank_matrix = np.zeros_like(scores, dtype=np.float64)
    for idx, row in enumerate(scores):
        rank_input = -row if higher_is_better else row
        rank_matrix[idx] = rankdata(rank_input, method="average")

    average_scores = scores.mean(axis=0)
    average_ranks = rank_matrix.mean(axis=0)

    statistic, p_value = friedmanchisquare(*(scores[:, col] for col in range(n_methods)))

    denominator = n_datasets * (n_methods - 1) - statistic
    if denominator <= 0:
        iman_davenport = math.inf
        iman_p_value = 0.0
    else:
        iman_davenport = ((n_datasets - 1) * statistic) / denominator
        iman_p_value = float(f.sf(iman_davenport, n_methods - 1, (n_methods - 1) * (n_datasets - 1)))

    q_alpha = float(studentized_range.ppf(1.0 - alpha, n_methods, np.inf) / math.sqrt(2.0))
    critical_difference = q_alpha * math.sqrt(n_methods * (n_methods + 1) / (6.0 * n_datasets))

    return FriedmanResult(
        methods=methods,
        datasets=datasets,
        score_matrix=scores,
        rank_matrix=rank_matrix,
        average_scores=average_scores,
        average_ranks=average_ranks,
        chi_square=float(statistic),
        p_value=float(p_value),
        iman_davenport=float(iman_davenport),
        iman_p_value=float(iman_p_value),
        critical_difference=float(critical_difference),
        alpha=float(alpha),
    )


def find_nonsignificant_groups(sorted_ranks: np.ndarray, cd: float) -> list[tuple[int, int]]:
    groups: list[tuple[int, int]] = []
    total = len(sorted_ranks)
    for start in range(total - 1):
        end = start + 1
        while end < total and sorted_ranks[end] - sorted_ranks[start] <= cd + 1e-12:
            end += 1
        if end - start >= 2:
            groups.append((start, end - 1))

    pruned: list[tuple[int, int]] = []
    for group in groups:
        if any(
            other != group
            and other[0] <= group[0]
            and other[1] >= group[1]
            for other in groups
        ):
            continue
        if group not in pruned:
            pruned.append(group)
    return pruned


def apply_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": ["Times New Roman", "DejaVu Sans", "sans-serif"],
            "font.size": 16,
            "font.weight": "bold",
            "axes.titlesize": 21,
            "axes.titleweight": "bold",
            "axes.labelsize": 16,
            "axes.labelweight": "bold",
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "axes.linewidth": 2.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def draw_cd_diagram(
    ax: plt.Axes,
    result: FriedmanResult,
    highlight_method: str,
    metric_label: str,
    panel_label: str | None = None,
) -> None:
    """Draw one Friedman/Nemenyi critical-difference panel on an existing axis."""
    order = np.argsort(result.average_ranks)
    methods = [result.methods[idx] for idx in order]
    average_ranks = result.average_ranks[order]
    groups = find_nonsignificant_groups(average_ranks, result.critical_difference)

    method_count = len(methods)
    left_count = math.ceil(method_count / 2)
    left_items = list(zip(methods[:left_count], average_ranks[:left_count]))
    right_items = list(zip(methods[left_count:], average_ranks[left_count:]))[::-1]

    baseline_y = 0.80
    # Keep nonsignificance bars above both rank numbers and direction labels.
    group_y = 1.00
    group_step = 0.030
    # Place the CD marker just above the actual groups, without empty rows.
    last_group_y = group_y + group_step * max(0, len(groups) - 1)
    cd_y = last_group_y + 0.060
    left_x = 0.55
    right_x = method_count + 0.45
    ax.set_xlim(0.05, method_count + 0.95)
    ax.set_ylim(0.00, cd_y + 0.15)
    ax.axis("off")

    axis_color = "#202020"
    method_color = "#333333"
    highlight_color = "#2456C4"
    group_color = "#D62728"

    ax.hlines(baseline_y, 1.0, float(method_count), color=axis_color, linewidth=3.2)
    for rank in range(1, method_count + 1):
        ax.vlines(
            rank,
            baseline_y - 0.028,
            baseline_y + 0.028,
            color=axis_color,
            linewidth=2.8,
        )
        ax.text(
            rank,
            baseline_y + 0.052,
            str(rank),
            ha="center",
            va="bottom",
            color=axis_color,
            fontsize=16.5,
            fontweight="bold",
        )
    ax.text(
        1.0,
        baseline_y + 0.115,
        "Better",
        ha="left",
        va="bottom",
        color=axis_color,
        fontsize=15.0,
        fontweight="bold",
    )
    ax.text(
        float(method_count),
        baseline_y + 0.115,
        "Worse",
        ha="right",
        va="bottom",
        color=axis_color,
        fontsize=15.0,
        fontweight="bold",
    )

    def draw_method_block(items: list[tuple[str, float]], side: str) -> None:
        if not items:
            return
        y_positions = np.linspace(0.15, 0.68, num=len(items))
        for y_pos, (method, rank_value) in zip(y_positions, items):
            is_highlight = method.lower() == highlight_method.lower()
            color = highlight_color if is_highlight else method_color
            line_width = 3.4 if is_highlight else 2.5
            marker_size = 54 if is_highlight else 42

            ax.vlines(rank_value, y_pos, baseline_y, color=color, linewidth=line_width)
            if side == "left":
                ax.hlines(y_pos, left_x, rank_value, color=color, linewidth=line_width)
                text_x = left_x - 0.04
                horizontal_alignment = "right"
            else:
                ax.hlines(y_pos, rank_value, right_x, color=color, linewidth=line_width)
                text_x = right_x + 0.04
                horizontal_alignment = "left"

            ax.scatter(
                rank_value,
                baseline_y,
                s=marker_size,
                color=color,
                edgecolor="white",
                linewidth=1.1,
                zorder=4,
            )
            ax.text(
                text_x,
                y_pos,
                f"{method}  ({rank_value:.2f})",
                ha=horizontal_alignment,
                va="center",
                color=color,
                fontsize=27.0 if is_highlight else 26.0,
                fontweight="bold",
            )

    draw_method_block(left_items, side="left")
    draw_method_block(right_items, side="right")

    for idx, (start, end) in enumerate(groups):
        y_pos = group_y + idx * group_step
        ax.hlines(
            y_pos,
            average_ranks[start],
            average_ranks[end],
            color=group_color,
            linewidth=3.4,
        )

    cd_start = max(1.0, float(method_count) - result.critical_difference)
    cd_end = float(method_count)
    ax.hlines(cd_y, cd_start, cd_end, color=group_color, linewidth=3.6)
    ax.vlines(
        [cd_start, cd_end],
        cd_y - 0.023,
        cd_y + 0.023,
        color=group_color,
        linewidth=3.2,
    )
    ax.text(
        (cd_start + cd_end) / 2.0,
        cd_y + 0.040,
        f"CD={result.critical_difference:.3f}  (α={result.alpha:.2f})",
        ha="center",
        va="bottom",
        color=group_color,
        fontsize=16.5,
        fontweight="bold",
    )

    title_prefix = f"({panel_label}) " if panel_label else ""
    ax.text(
        0.5,
        -0.025,
        f"{title_prefix}CD diagram of {metric_label}",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        color=axis_color,
        fontsize=30.0,
        fontweight="normal",
    )


def save_figure_formats(fig: plt.Figure, output_path: Path, dpi: int = 500) -> list[Path]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    base_path = output_path.with_suffix("")
    saved_paths: list[Path] = []
    for suffix in (".png", ".pdf", ".svg"):
        path = base_path.with_suffix(suffix)
        save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.06}
        if suffix == ".png":
            save_kwargs["dpi"] = dpi
        fig.savefig(path, **save_kwargs)
        saved_paths.append(path)
    return saved_paths


def plot_cd_diagram(
    result: FriedmanResult,
    output_path: Path,
    highlight_method: str = DEFAULT_HIGHLIGHT_METHOD,
    metric_label: str = "AUROC",
) -> list[Path]:
    apply_plot_style()
    fig_height = max(6.8, 5.4 + 0.20 * len(result.methods))
    fig, ax = plt.subplots(figsize=(14.0, fig_height))
    draw_cd_diagram(ax, result, highlight_method, metric_label)
    saved_paths = save_figure_formats(fig, output_path)
    plt.close(fig)
    return saved_paths


def plot_three_metric_diagram(
    results: dict[str, FriedmanResult],
    output_path: Path,
    highlight_method: str = DEFAULT_HIGHLIGHT_METHOD,
) -> list[Path]:
    """Save one figure with AUROC/AP on top and G-mean centered below."""
    apply_plot_style()
    fig = plt.figure(figsize=(25.0, 14.5))
    axes = {
        # Allow room on both sides of each rank axis for the larger method labels.
        "AUROC": fig.add_axes([0.130, 0.525, 0.240, 0.445]),
        "AP": fig.add_axes([0.630, 0.525, 0.240, 0.445]),
        "G-mean": fig.add_axes([0.380, 0.035, 0.240, 0.445]),
    }
    panel_labels = {"AUROC": "a", "AP": "b", "G-mean": "c"}
    for metric in ("AUROC", "AP", "G-mean"):
        draw_cd_diagram(
            axes[metric],
            results[metric],
            highlight_method=highlight_method,
            metric_label=metric,
            panel_label=panel_labels[metric],
        )
    # Keep the rank axes aligned when metrics have different group counts.
    shared_y_max = max(ax.get_ylim()[1] for ax in axes.values())
    for ax in axes.values():
        ax.set_ylim(0.00, shared_y_max)
    saved_paths = save_figure_formats(fig, output_path, dpi=500)
    plt.close(fig)
    return saved_paths


def save_rank_summary(result: FriedmanResult, output_path: Path) -> None:
    order = np.argsort(result.average_ranks)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "average_rank", "average_score"])
        for idx in order:
            writer.writerow(
                [
                    result.methods[idx],
                    f"{result.average_ranks[idx]:.6f}",
                    f"{result.average_scores[idx]:.6f}",
                ]
            )


def save_dataset_rank_matrix(result: FriedmanResult, output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", *result.methods])
        for dataset_name, row in zip(result.datasets, result.rank_matrix):
            writer.writerow([dataset_name, *[f"{value:.6f}" for value in row]])


def save_text_report(result: FriedmanResult, output_path: Path, metric_label: str) -> None:
    best_idx = int(np.argmin(result.average_ranks))
    lines = [
        f"Metric: {metric_label}",
        f"Datasets: {len(result.datasets)}",
        f"Methods: {len(result.methods)}",
        f"Friedman chi-square: {result.chi_square:.6f}",
        f"Friedman p-value: {result.p_value:.6e}",
        f"Iman-Davenport F: {result.iman_davenport:.6f}",
        f"Iman-Davenport p-value: {result.iman_p_value:.6e}",
        f"Nemenyi critical difference (alpha={result.alpha:.2f}): {result.critical_difference:.6f}",
        f"Best average rank: {result.methods[best_idx]} ({result.average_ranks[best_idx]:.6f})",
        "",
        "Average ranks:",
    ]
    order = np.argsort(result.average_ranks)
    for idx in order:
        lines.append(
            f"  {result.methods[idx]}: rank={result.average_ranks[idx]:.6f}, score={result.average_scores[idx]:.6f}"
        )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def save_overall_summary(results: dict[str, FriedmanResult], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "metric",
                "datasets",
                "methods",
                "friedman_chi_square",
                "friedman_p_value",
                "iman_davenport_f",
                "iman_davenport_p_value",
                "alpha",
                "nemenyi_critical_difference",
                "best_method",
                "best_average_rank",
            ]
        )
        for metric in ("AUROC", "AP", "G-mean"):
            result = results[metric]
            best_idx = int(np.argmin(result.average_ranks))
            writer.writerow(
                [
                    metric,
                    len(result.datasets),
                    len(result.methods),
                    f"{result.chi_square:.10f}",
                    f"{result.p_value:.10e}",
                    f"{result.iman_davenport:.10f}",
                    f"{result.iman_p_value:.10e}",
                    f"{result.alpha:.4f}",
                    f"{result.critical_difference:.10f}",
                    result.methods[best_idx],
                    f"{result.average_ranks[best_idx]:.10f}",
                ]
            )


def parse_methods(raw: str | None) -> list[str] | None:
    if raw is None or not raw.strip():
        return None
    return [item.strip() for item in raw.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run Friedman/Iman-Davenport/Nemenyi analyses for AUROC, AP, and G-mean "
            "and draw paper-style critical-difference diagrams."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing the metric CSVs (default: reference_results/RQ1).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Backward-compatible alias for --auc-input.",
    )
    parser.add_argument("--auc-input", type=Path, default=None)
    parser.add_argument("--ap-input", type=Path, default=None)
    parser.add_argument("--gmean-input", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dataset-column", type=str, default="dataset")
    parser.add_argument("--methods", type=str, default=None, help="Comma-separated subset of methods to include.")
    parser.add_argument("--highlight-method", type=str, default=DEFAULT_HIGHLIGHT_METHOD)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument(
        "--lower-is-better",
        action="store_true",
        help="Use ascending rank for all three metrics (normally not used here).",
    )
    args = parser.parse_args()

    if not 0.0 < args.alpha < 1.0:
        raise ValueError("--alpha must be between 0 and 1.")

    metric_overrides = {
        "AUROC": args.auc_input or args.input,
        "AP": args.ap_input,
        "G-mean": args.gmean_input,
    }
    metric_paths: dict[str, Path] = {}
    for metric, override in metric_overrides.items():
        if override is not None:
            metric_paths[metric] = override
            continue
        candidates = [args.input_dir / name for name in METRIC_FILENAMES[metric]]
        metric_paths[metric] = next((path for path in candidates if path.is_file()), candidates[0])
    missing_paths = [str(path) for path in metric_paths.values() if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(f"Metric input files not found: {missing_paths}")

    raw_tables = {
        metric: read_wide_metric_csv(path, dataset_column=args.dataset_column)
        for metric, path in metric_paths.items()
    }
    aligned_tables = align_metric_tables(raw_tables)
    selected_methods = parse_methods(args.methods)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, FriedmanResult] = {}
    for metric in ("AUROC", "AP", "G-mean"):
        datasets, methods, score_matrix = aligned_tables[metric]
        methods, score_matrix = filter_methods(
            datasets,
            methods,
            score_matrix,
            selected_methods,
        )
        result = compute_friedman_result(
            datasets=datasets,
            methods=methods,
            scores=score_matrix,
            alpha=args.alpha,
            higher_is_better=not args.lower_is_better,
        )
        results[metric] = result

        metric_stem = metric.lower().replace("-", "_")
        plot_paths = plot_cd_diagram(
            result,
            output_path=args.output_dir / f"friedman_nemenyi_{metric_stem}.png",
            highlight_method=args.highlight_method,
            metric_label=metric,
        )
        rank_path = args.output_dir / f"{metric_stem}_average_ranks.csv"
        dataset_rank_path = args.output_dir / f"{metric_stem}_dataset_ranks.csv"
        report_path = args.output_dir / f"{metric_stem}_friedman_report.txt"
        save_rank_summary(result, rank_path)
        save_dataset_rank_matrix(result, dataset_rank_path)
        save_text_report(result, report_path, metric)

        for path in plot_paths:
            print(f"Saved {path}")
        print(f"Saved {rank_path}")
        print(f"Saved {dataset_rank_path}")
        print(f"Saved {report_path}")
        print(
            f"{metric}: Friedman chi-square={result.chi_square:.6f}, "
            f"p={result.p_value:.6e}, CD={result.critical_difference:.6f}"
        )

    combined_paths = plot_three_metric_diagram(
        results,
        output_path=args.output_dir / "friedman_nemenyi_three_metrics.png",
        highlight_method=args.highlight_method,
    )
    summary_path = args.output_dir / "friedman_three_metrics_summary.csv"
    save_overall_summary(results, summary_path)
    for path in combined_paths:
        print(f"Saved {path}")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
