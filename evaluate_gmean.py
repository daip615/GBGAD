from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiment_data import load_experiment_dataset


PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_DATASETS_DIR = PROJECT_ROOT / "datasets" / "Classical"
DEFAULT_SCORES_ROOT = PROJECT_ROOT / "Classical_roc_scores"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "gmean"


DEFAULT_METHODS = (
    "GBGAD",
    "ADOD",
    "CBLOF",
    "DAGMM",
    "DDAE",
    "DeepIForest",
    "DeepSVDD",
    "GBDO",
    "GBMOD",
    "GBRAD",
    "IForest",
    "KNN",
    "LOF",
    "LUNAR",
    "MGBOD",
    "SLAD",
)


SUPPORTED_DATASET_SUFFIXES = {".csv", ".mat", ".npz"}


SCORE_COLUMN_CANDIDATES = (
    "score",
    "scores",
    "anomaly_score",
    "anomaly_scores",
    "decision_score",
    "decision_scores",
    "pred_score",
    "pred_scores",
    "y_score",
)


@dataclass(frozen=True)
class MethodSpec:
    name: str
    scores_dir: Path


def natural_key(value: str) -> list[int | str]:
    return [
        int(token) if token.isdigit() else token.lower()
        for token in re.split(r"(\d+)", value)
    ]


def canonical_name(value: str) -> str:
    text = re.sub(r"^\d+_", "", Path(value).stem.lower())
    text = re.sub(
        r"(_scores?|_results?|_pred(iction)?s?|_output)$",
        "",
        text,
    )
    return re.sub(r"[^a-z0-9]+", "", text)


def discover_datasets(data_path: Path) -> list[Path]:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {data_path}")
    if data_path.is_file():
        if data_path.suffix.lower() not in SUPPORTED_DATASET_SUFFIXES:
            raise ValueError(f"Unsupported dataset format: {data_path.suffix}")
        return [data_path]
    return sorted(
        (
            path
            for path in data_path.iterdir()
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_DATASET_SUFFIXES
        ),
        key=lambda path: natural_key(path.stem),
    )


def parse_method(raw: str) -> MethodSpec:
    if "=" not in raw:
        raise ValueError(
            f"Invalid --method value '{raw}'. Expected NAME=SCORES_DIR."
        )
    name, directory = raw.split("=", 1)
    name = name.strip()
    directory = directory.strip()
    if not name or not directory:
        raise ValueError(
            f"Invalid --method value '{raw}'. Expected NAME=SCORES_DIR."
        )
    return MethodSpec(name=name, scores_dir=Path(directory))


def resolve_methods(
    raw_methods: list[str],
    scores_root: Path,
) -> list[MethodSpec]:
    methods = (
        [parse_method(raw) for raw in raw_methods]
        if raw_methods
        else [
            MethodSpec(name=name, scores_dir=scores_root / name)
            for name in DEFAULT_METHODS
        ]
    )
    names = [method.name for method in methods]
    if len(set(names)) != len(names):
        raise ValueError("Method names must be unique.")
    return methods


def find_score_file(dataset_path: Path, method: MethodSpec) -> Path:
    if not method.scores_dir.is_dir():
        raise FileNotFoundError(
            f"Score directory does not exist: {method.scores_dir}"
        )

    exact_path = method.scores_dir / f"{dataset_path.stem}.csv"
    if exact_path.is_file():
        return exact_path

    dataset_token = canonical_name(dataset_path.stem)
    candidates = sorted(
        path
        for path in method.scores_dir.rglob("*.csv")
        if "summary" not in path.stem.lower()
        and canonical_name(path.stem) == dataset_token
    )
    if not candidates:
        raise FileNotFoundError(
            f"No score file for {dataset_path.name} under "
            f"{method.scores_dir}."
        )
    if len(candidates) > 1:
        raise ValueError(
            f"Multiple score files match {dataset_path.name} for "
            f"{method.name}: {candidates}"
        )
    return candidates[0]


def _find_column(
    names: tuple[str, ...],
    candidates: tuple[str, ...],
) -> str | None:
    lower_map = {name.lower(): name for name in names}
    for candidate in candidates:
        matched = lower_map.get(candidate.lower())
        if matched is not None:
            return matched
    return None


def load_scores(
    score_path: Path,
    expected_count: int,
    expected_labels: np.ndarray,
) -> np.ndarray:
    payload = np.genfromtxt(
        score_path,
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8-sig",
    )
    if payload.dtype.names is None:
        raise ValueError(f"{score_path} does not contain a CSV header.")
    payload = np.atleast_1d(payload)
    names = payload.dtype.names

    score_key = _find_column(names, SCORE_COLUMN_CANDIDATES)
    if score_key is None:
        raise ValueError(
            f"No recognized anomaly-score column in {score_path}; "
            f"columns={names}."
        )
    scores = np.asarray(payload[score_key], dtype=np.float64).reshape(-1)
    if scores.size != expected_count:
        raise ValueError(
            f"{score_path} contains {scores.size} scores, expected "
            f"{expected_count}."
        )

    index_key = _find_column(names, ("index", "idx", "sample_index"))
    order = np.arange(expected_count, dtype=np.int64)
    if index_key is not None:
        raw_indices = np.asarray(payload[index_key], dtype=np.float64).reshape(-1)
        indices = raw_indices.astype(np.int64)
        if not np.array_equal(raw_indices, indices):
            raise ValueError(f"{score_path} contains non-integer sample indices.")
        if not np.array_equal(np.sort(indices), order):
            raise ValueError(
                f"{score_path} indices are not a permutation of "
                f"0..{expected_count - 1}."
            )
        order = np.argsort(indices, kind="stable")
        scores = scores[order]

    if not np.isfinite(scores).all():
        raise ValueError(f"{score_path} contains NaN or infinite scores.")

    label_key = _find_column(names, ("label", "labels", "y", "gnd"))
    if label_key is not None:
        score_labels = np.asarray(
            payload[label_key],
            dtype=np.int64,
        ).reshape(-1)[order]
        if not np.array_equal(score_labels, expected_labels):
            raise ValueError(
                f"Labels stored in {score_path} do not match dataset labels."
            )
    return scores


def atomic_write_csv(
    output_path: Path,
    header: list[str],
    rows: list[list[object]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    temporary_path.replace(output_path)


@dataclass(frozen=True)
class GMeanRecord:
    dataset: str
    method: str
    sample_count: int
    anomaly_count: int
    normal_count: int
    threshold: float | None
    true_abnormal_rate: float | None
    true_normal_rate: float | None
    true_positive: int | None
    true_negative: int | None
    false_positive: int | None
    false_negative: int | None
    g_mean: float | None
    status: str
    score_file: str
    error: str


def maximum_g_mean(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, float, float, float, int, int, int, int]:
    """Compute the maximum G-mean over all distinct score thresholds.

    A sample is predicted anomalous when its score is greater than or
    equal to the returned threshold. Equal scores are evaluated as one
    threshold group so that tied samples are never split arbitrarily.
    """
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if labels.size != scores.size:
        raise ValueError("Label and score counts do not match.")
    if not np.all(np.isin(np.unique(labels), (0, 1))):
        raise ValueError("G-mean requires binary labels encoded as 0 and 1.")
    if not np.isfinite(scores).all():
        raise ValueError("Scores contain NaN or infinite values.")

    anomaly_count = int(labels.sum())
    normal_count = int(labels.size - anomaly_count)
    if anomaly_count <= 0 or normal_count <= 0:
        raise ValueError(
            "G-mean requires both normal and anomalous samples."
        )

    sample_indices = np.arange(scores.size, dtype=np.int64)
    ranking = np.lexsort((sample_indices, -scores))
    sorted_scores = scores[ranking]
    sorted_labels = labels[ranking]

    group_ends = np.flatnonzero(
        np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    )
    cumulative_tp = np.cumsum(sorted_labels, dtype=np.int64)[group_ends]
    predicted_positive = group_ends + 1
    false_positive = predicted_positive - cumulative_tp
    false_negative = anomaly_count - cumulative_tp
    true_negative = normal_count - false_positive

    true_abnormal_rate = cumulative_tp / anomaly_count
    true_normal_rate = true_negative / normal_count
    g_means = np.sqrt(true_abnormal_rate * true_normal_rate)

    # When several thresholds have the same G-mean, retain the highest
    # threshold (the first group) for deterministic, conservative output.
    best_index = int(np.flatnonzero(g_means == g_means.max())[0])
    return (
        float(g_means[best_index]),
        float(sorted_scores[group_ends[best_index]]),
        float(true_abnormal_rate[best_index]),
        float(true_normal_rate[best_index]),
        int(cumulative_tp[best_index]),
        int(true_negative[best_index]),
        int(false_positive[best_index]),
        int(false_negative[best_index]),
    )


def collect_metrics(
    dataset_paths: list[Path],
    methods: list[MethodSpec],
) -> list[GMeanRecord]:
    records: list[GMeanRecord] = []
    for dataset_path in dataset_paths:
        dataset = load_experiment_dataset(dataset_path)
        if dataset.labels is None:
            raise ValueError(
                f"Dataset {dataset_path.name} does not contain labels."
            )
        labels = np.asarray(dataset.labels, dtype=np.int64).reshape(-1)
        sample_count = int(labels.size)
        anomaly_count = int(labels.sum())
        normal_count = sample_count - anomaly_count

        for method in methods:
            score_path: Path | None = None
            try:
                score_path = find_score_file(dataset_path, method)
                scores = load_scores(
                    score_path,
                    expected_count=sample_count,
                    expected_labels=labels,
                )
                (
                    g_mean,
                    threshold,
                    true_abnormal_rate,
                    true_normal_rate,
                    true_positive,
                    true_negative,
                    false_positive,
                    false_negative,
                ) = maximum_g_mean(labels, scores)
                records.append(
                    GMeanRecord(
                        dataset=dataset_path.stem,
                        method=method.name,
                        sample_count=sample_count,
                        anomaly_count=anomaly_count,
                        normal_count=normal_count,
                        threshold=threshold,
                        true_abnormal_rate=true_abnormal_rate,
                        true_normal_rate=true_normal_rate,
                        true_positive=true_positive,
                        true_negative=true_negative,
                        false_positive=false_positive,
                        false_negative=false_negative,
                        g_mean=g_mean,
                        status="ok",
                        score_file=str(score_path),
                        error="",
                    )
                )
            except Exception as error:
                records.append(
                    GMeanRecord(
                        dataset=dataset_path.stem,
                        method=method.name,
                        sample_count=sample_count,
                        anomaly_count=anomaly_count,
                        normal_count=normal_count,
                        threshold=None,
                        true_abnormal_rate=None,
                        true_normal_rate=None,
                        true_positive=None,
                        true_negative=None,
                        false_positive=None,
                        false_negative=None,
                        g_mean=None,
                        status="missing_or_invalid",
                        score_file=str(score_path) if score_path else "",
                        error=str(error),
                    )
                )
    return records


def save_detailed_results(
    output_dir: Path,
    records: list[GMeanRecord],
) -> Path:
    output_path = output_dir / "gmean_detailed.csv"
    rows = [
        [
            record.dataset,
            record.method,
            record.sample_count,
            record.anomaly_count,
            record.normal_count,
            (
                ""
                if record.threshold is None
                else f"{record.threshold:.17g}"
            ),
            (
                ""
                if record.true_abnormal_rate is None
                else f"{record.true_abnormal_rate:.10f}"
            ),
            (
                ""
                if record.true_normal_rate is None
                else f"{record.true_normal_rate:.10f}"
            ),
            "" if record.true_positive is None else record.true_positive,
            "" if record.true_negative is None else record.true_negative,
            "" if record.false_positive is None else record.false_positive,
            "" if record.false_negative is None else record.false_negative,
            "" if record.g_mean is None else f"{record.g_mean:.10f}",
            record.status,
            record.score_file,
            record.error,
        ]
        for record in records
    ]
    atomic_write_csv(
        output_path,
        [
            "dataset",
            "method",
            "sample_count",
            "anomaly_count",
            "normal_count",
            "optimal_threshold",
            "TAR",
            "TNR",
            "TP",
            "TN",
            "FP",
            "FN",
            "G_mean",
            "status",
            "score_file",
            "error",
        ],
        rows,
    )
    return output_path


def select_datasets(
    dataset_paths: list[Path],
    records: list[GMeanRecord],
    missing_policy: str,
) -> tuple[list[str], list[str]]:
    all_dataset_names = [path.stem for path in dataset_paths]
    incomplete = sorted(
        {
            record.dataset
            for record in records
            if record.status != "ok"
        },
        key=natural_key,
    )
    if missing_policy == "error" and incomplete:
        return [], incomplete
    if missing_policy == "drop-dataset":
        return [
            name for name in all_dataset_names if name not in incomplete
        ], incomplete
    return all_dataset_names, incomplete


def save_matrix(
    output_dir: Path,
    selected_datasets: list[str],
    methods: list[MethodSpec],
    records: list[GMeanRecord],
) -> Path:
    output_path = output_dir / "gmean_matrix.csv"
    record_map = {
        (record.dataset, record.method): record
        for record in records
    }
    rows: list[list[object]] = []
    for dataset_name in selected_datasets:
        row: list[object] = [dataset_name]
        for method in methods:
            value = record_map[(dataset_name, method.name)].g_mean
            row.append("" if value is None else f"{value:.10f}")
        rows.append(row)

    average_row: list[object] = ["AVG"]
    for method in methods:
        values = [
            record_map[(dataset_name, method.name)].g_mean
            for dataset_name in selected_datasets
        ]
        valid_values = [float(value) for value in values if value is not None]
        average_row.append(
            ""
            if not valid_values
            else f"{float(np.mean(valid_values)):.10f}"
        )
    rows.append(average_row)

    atomic_write_csv(
        output_path,
        ["dataset"] + [method.name for method in methods],
        rows,
    )
    return output_path


def save_method_summary(
    output_dir: Path,
    selected_datasets: list[str],
    methods: list[MethodSpec],
    records: list[GMeanRecord],
) -> Path:
    output_path = output_dir / "gmean_method_summary.csv"
    record_map = {
        (record.dataset, record.method): record
        for record in records
    }
    rows: list[list[object]] = []
    for method in methods:
        values = [
            record_map[(dataset_name, method.name)].g_mean
            for dataset_name in selected_datasets
        ]
        valid_values = np.asarray(
            [float(value) for value in values if value is not None],
            dtype=np.float64,
        )
        rows.append(
            [
                method.name,
                (
                    ""
                    if valid_values.size == 0
                    else f"{float(valid_values.mean()):.10f}"
                ),
                (
                    ""
                    if valid_values.size == 0
                    else f"{float(valid_values.std(ddof=0)):.10f}"
                ),
                int(valid_values.size),
                len(selected_datasets),
                "yes" if valid_values.size == len(selected_datasets) else "no",
            ]
        )
    atomic_write_csv(
        output_path,
        [
            "method",
            "mean_G_mean",
            "std_G_mean",
            "valid_datasets",
            "selected_datasets",
            "complete",
        ],
        rows,
    )
    return output_path


def save_completeness_report(
    output_dir: Path,
    records: list[GMeanRecord],
) -> Path:
    output_path = output_dir / "gmean_completeness.csv"
    rows = [
        [
            record.dataset,
            record.method,
            record.status,
            record.error,
        ]
        for record in records
        if record.status != "ok"
    ]
    atomic_write_csv(
        output_path,
        ["dataset", "method", "status", "error"],
        rows,
    )
    return output_path


def build_parser(*, method_help="If omitted, the 16 Classical methods are used.") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute the maximum G-mean over all distinct anomaly-score "
            "thresholds, following the evaluation protocol reproduced "
            "from the GBNOD paper."
        )
    )
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=DEFAULT_DATASETS_DIR,
        help=f"Dataset file or directory (default: {DEFAULT_DATASETS_DIR}).",
    )
    parser.add_argument(
        "--scores-root",
        type=Path,
        default=DEFAULT_SCORES_ROOT,
        help=(
            "Root containing one score directory per default method "
            f"(default: {DEFAULT_SCORES_ROOT})."
        ),
    )
    parser.add_argument(
        "--method",
        action="append",
        default=[],
        help=(
            "Method specification NAME=SCORES_DIR. Repeat for multiple "
            f"methods. {method_help}"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--missing-policy",
        choices=("error", "blank", "drop-dataset"),
        default="error",
        help=(
            "'error' refuses an incomplete comparison; 'blank' retains "
            "missing cells; 'drop-dataset' removes incomplete datasets from "
            "the comparison matrix. Default: error."
        ),
    )
    return parser


def run_evaluation(args: argparse.Namespace) -> None:
    dataset_paths = discover_datasets(args.datasets_dir)
    if not dataset_paths:
        raise ValueError(f"No supported datasets found in {args.datasets_dir}.")
    methods = resolve_methods(args.method, args.scores_root)

    records = collect_metrics(dataset_paths, methods)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detailed_path = save_detailed_results(args.output_dir, records)
    completeness_path = save_completeness_report(args.output_dir, records)
    selected_datasets, incomplete_datasets = select_datasets(
        dataset_paths,
        records,
        args.missing_policy,
    )

    if args.missing_policy == "error" and incomplete_datasets:
        print(f"Saved diagnostic details: {detailed_path}")
        print(f"Saved completeness report: {completeness_path}")
        raise RuntimeError(
            "Incomplete G-mean comparison. Missing or invalid scores affect: "
            + ", ".join(incomplete_datasets)
            + ". Use --missing-policy blank or --missing-policy drop-dataset "
            "only after choosing and documenting that comparison policy."
        )

    matrix_path = save_matrix(
        args.output_dir,
        selected_datasets,
        methods,
        records,
    )
    summary_path = save_method_summary(
        args.output_dir,
        selected_datasets,
        methods,
        records,
    )

    print(
        f"G-mean completed | datasets={len(selected_datasets)} | "
        f"methods={len(methods)} | threshold=max-over-distinct-scores | "
        f"policy={args.missing_policy}"
    )
    if incomplete_datasets:
        print(
            "Incomplete datasets handled by the selected policy: "
            + ", ".join(incomplete_datasets)
        )
    print(f"Detailed results: {detailed_path}")
    print(f"G-mean matrix: {matrix_path}")
    print(f"Method summary: {summary_path}")
    print(f"Completeness report: {completeness_path}")


if __name__ == "__main__":
    run_evaluation(build_parser().parse_args())