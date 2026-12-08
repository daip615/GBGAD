"""Run the RQ2 neighborhood-size sensitivity experiment."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import inspect
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from experiment_data import load_experiment_dataset, match_dataset_path
from export_gbgad_scores import (
    build_config as build_gbgad_config,
    discover_datasets,
    normalize_binary_labels,
)
from gbgad import GBGADTrainer


METHODS = ("KNN", "LUNAR", "GBGAD")
DEFAULT_K_VALUES = (2, 5, 10, 15, 20, 50)
DEFAULT_DATASETS = (
    "annthyroid",
    "breastw",
    "campaign",
    "cardio",
    "mammography",
    "mnist",
    "musk",
    "PageBlocks",
    "pendigits",
    "Pima",
    "satellite",
    "satimage-2",
    "shuttle",
    "thyroid",
    "vowels",
    "Waveform",
)

RUN_FIELDS = (
    "signature",
    "method",
    "dataset",
    "k",
    "repeat",
    "seed",
    "status",
    "roc_auc",
    "samples",
    "features",
    "requested_k",
    "effective_k",
    "final_ball_count",
    "minimum_ball_count",
    "structure_refresh_count",
    "clipped_structure_count",
    "fit_seconds",
    "pyod_version",
    "feature_key",
    "label_key",
    "error",
)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sanitize_features(features: np.ndarray) -> np.ndarray:
    clean = np.asarray(features, dtype=np.float64).copy()
    if clean.ndim != 2:
        raise ValueError(f"Expected a two-dimensional feature matrix, got {clean.shape}.")
    clean[~np.isfinite(clean)] = np.nan
    if np.isnan(clean).any():
        medians = np.nanmedian(clean, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        rows, columns = np.where(np.isnan(clean))
        clean[rows, columns] = medians[columns]
    return np.ascontiguousarray(clean, dtype=np.float32)


def pyod_version() -> str:
    try:
        return importlib.metadata.version("pyod")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ImportError(
            "PyOD is required for the KNN and LUNAR baselines. "
            "Install it in the active environment with: python -m pip install pyod"
        ) from exc


def supported_kwargs(factory: Callable[..., Any], candidates: dict[str, Any]) -> dict[str, Any]:
    parameters = inspect.signature(factory).parameters
    return {name: value for name, value in candidates.items() if name in parameters}


def fit_pyod_knn(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    k: int,
    standardize: bool,
    n_jobs: int,
) -> tuple[float, dict[str, object]]:
    from pyod.models.knn import KNN

    if features.shape[0] <= k:
        raise ValueError(f"KNN requires N > k, but N={features.shape[0]} and k={k}.")
    x = sanitize_features(features).astype(np.float64, copy=False)
    if standardize:
        x = StandardScaler().fit_transform(x)
    kwargs = {
        "n_neighbors": k,
        "method": "largest",
        "metric": "euclidean",
        "contamination": 0.1,
        "n_jobs": n_jobs,
    }
    detector = KNN(**supported_kwargs(KNN, kwargs))
    detector.fit(x)
    scores = np.asarray(detector.decision_scores_, dtype=np.float64).reshape(-1)
    return float(roc_auc_score(labels, scores)), {"effective_k": k}


def fit_pyod_lunar(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    k: int,
    seed: int,
    model_type: str,
    epochs: int,
    n_jobs: int,
) -> tuple[float, dict[str, object]]:
    from pyod.models.lunar import LUNAR

    if features.shape[0] <= k + 1:
        raise ValueError(f"LUNAR requires N > k+1, but N={features.shape[0]} and k={k}.")
    set_global_seed(seed)
    x = sanitize_features(features)
    kwargs = {
        "model_type": model_type,
        "n_neighbours": k,
        "negative_sampling": "MIXED",
        "val_size": 0.1,
        "epsilon": 0.1,
        "proportion": 1.0,
        "n_epochs": epochs,
        "lr": 1e-3,
        "wd": 0.1,
        "verbose": 0,
        "contamination": 0.1,
        "n_jobs": n_jobs,
        "random_state": seed,
    }
    detector = LUNAR(**supported_kwargs(LUNAR, kwargs))
    detector.fit(x)
    scores = np.asarray(detector.decision_scores_, dtype=np.float64).reshape(-1)
    return float(roc_auc_score(labels, scores)), {"effective_k": k}


def fit_gbgad(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    k: int,
    seed: int,
    args: argparse.Namespace,
) -> tuple[float, dict[str, object]]:
    # Build the configuration through the final score-export script so that
    # this experiment differs from export_gbgad_scores.py only in graph_k.
    config_args = argparse.Namespace(
        latent_dim=args.latent_dim,
        ae_hidden_dims=tuple(args.ae_hidden_dims),
        gnn_hidden_dim=args.gnn_hidden_dim,
        gnn_layers=args.gnn_layers,
        scorer_hidden_dims=tuple(args.scorer_hidden_dims),
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        epochs=args.gbgad_epochs,
        pretrain_epochs=args.gbgad_pretrain_epochs,
        ball_update_interval=args.ball_update_interval,
        graph_k=k,
        min_ball_size=args.min_ball_size,
        recon_weight=args.recon_weight,
        compact_weight=args.compact_weight,
        pseudo_weight=args.pseudo_weight,
        pseudo_ratio=args.pseudo_ratio,
        teacher_rec_weight=args.teacher_rec_weight,
        offset_epsilon=args.offset_epsilon,
        device=args.device,
        seed=seed,
    )
    config = build_gbgad_config(config_args)
    trainer = GBGADTrainer(config)
    result = trainer.fit(features)

    scores = np.asarray(result.scores, dtype=np.float64).reshape(-1)
    assignments = np.asarray(result.ball_assignments, dtype=np.int64).reshape(-1)
    sample_count = int(features.shape[0])
    final_ball_count = int(len(result.balls))

    # Apply the same integrity checks used by export_gbgad_scores.py.
    if scores.shape[0] != sample_count:
        raise ValueError(f"GBGAD returned {scores.shape[0]} scores for {sample_count} samples.")
    if not np.all(np.isfinite(scores)):
        raise ValueError("GBGAD produced non-finite anomaly scores.")
    if np.any(scores < 0.0) or np.any(scores > 1.0):
        raise ValueError("GBGAD anomaly scores must lie in [0, 1].")
    if final_ball_count < 1:
        raise ValueError("GBGAD did not produce any granular balls.")
    if assignments.shape[0] != sample_count:
        raise ValueError("The number of ball assignments does not match the sample count.")
    if assignments.min() < 0 or assignments.max() >= final_ball_count:
        raise ValueError("A ball assignment lies outside [0, M-1].")

    history_counts = [int(round(row["balls"])) for row in result.history if "balls" in row]
    refresh_counts = history_counts[:: config.ball_update_interval]
    structure_counts = refresh_counts + [final_ball_count]
    minimum_ball_count = min(structure_counts)
    metadata: dict[str, object] = {
        "final_ball_count": final_ball_count,
        "minimum_ball_count": minimum_ball_count,
        "effective_k": min(k, max(0, final_ball_count - 1)),
        "structure_refresh_count": len(structure_counts),
        "clipped_structure_count": sum(ball_count <= k for ball_count in structure_counts),
    }
    return float(roc_auc_score(labels, scores)), metadata


def resolve_dataset_paths(data_path: Path, selected: list[str]) -> list[Path]:
    available = discover_datasets(data_path)
    resolved: list[Path] = []
    missing: list[str] = []
    for name in selected:
        path = match_dataset_path(available, name)
        if path is None:
            missing.append(name)
        else:
            resolved.append(path)
    if missing:
        raise FileNotFoundError(
            "Selected datasets were not found under "
            f"{data_path}: {', '.join(missing)}"
        )
    return resolved


def make_signature(args: argparse.Namespace, datasets: list[Path], version: str) -> str:
    root = PROJECT_ROOT
    sources = [Path(__file__).resolve(), root / "experiment_data.py",
               root / "export_gbgad_scores.py", *sorted((root / "gbgad").glob("*.py"))]
    payload = {
        "sources": {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sources},
        "device": args.device,
        "methods": args.methods,
        "datasets": [path.name for path in datasets],
        "k_values": args.k_values,
        "repeats": args.repeats,
        "seed": args.seed,
        "pyod_version": version,
        "knn_standardize": not args.knn_no_standardize,
        "lunar_model_type": args.lunar_model_type,
        "lunar_epochs": args.lunar_epochs,
        "latent_dim": args.latent_dim,
        "min_ball_size": args.min_ball_size,
        "gbgad_epochs": args.gbgad_epochs,
        "gbgad_pretrain_epochs": args.gbgad_pretrain_epochs,
        "ball_update_interval": args.ball_update_interval,
        "gnn_hidden_dim": args.gnn_hidden_dim,
        "gnn_layers": args.gnn_layers,
        "ae_hidden_dims": args.ae_hidden_dims,
        "scorer_hidden_dims": args.scorer_hidden_dims,
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "recon_weight": args.recon_weight,
        "compact_weight": args.compact_weight,
        "pseudo_weight": args.pseudo_weight,
        "pseudo_ratio": args.pseudo_ratio,
        "teacher_rec_weight": args.teacher_rec_weight,
        "offset_epsilon": args.offset_epsilon,
        "gbgad_flow": "export_gbgad_scores.py",
        "adaptive_graph_k": True,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, fieldnames: tuple[str, ...] | list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})
    os.replace(temporary, path)


def run_key(row: dict[str, object]) -> tuple[str, str, str, int, int, int]:
    return (
        str(row.get("signature", "")),
        str(row.get("method", "")),
        str(row.get("dataset", "")),
        int(row.get("k", 0)),
        int(row.get("repeat", 0)),
        int(row.get("seed", -1)),
    )


def completed_keys(rows: list[dict[str, str]]) -> set[tuple[str, str, str, int, int, int]]:
    return {
        run_key(row)
        for row in rows
        if row.get("status") == "ok"
    }


def expected_repeats(method: str, repeats: int) -> int:
    return 1 if method == "KNN" else repeats


def build_outputs(
    output_dir: Path,
    all_rows: list[dict[str, str]],
    *,
    signature: str,
    methods: list[str],
    datasets: list[Path],
    k_values: list[int],
    repeats: int,
) -> tuple[int, int]:
    active = [row for row in all_rows if row.get("signature") == signature]
    dataset_status_rows: list[dict[str, object]] = []
    complete_datasets: set[str] = set()

    for dataset_path in datasets:
        reasons: list[str] = []
        for method in methods:
            required = expected_repeats(method, repeats)
            for k in k_values:
                group = [
                    row
                    for row in active
                    if row.get("dataset") == dataset_path.name
                    and row.get("method") == method
                    and int(row.get("k", 0)) == k
                ]
                ok_count = sum(row.get("status") == "ok" for row in group)
                if ok_count != required:
                    statuses = sorted({row.get("status", "missing") for row in group})
                    reasons.append(
                        f"{method}@k={k}: {ok_count}/{required} valid "
                        f"({','.join(statuses) if statuses else 'missing'})"
                    )
        complete = not reasons
        if complete:
            complete_datasets.add(dataset_path.name)
        dataset_status_rows.append(
            {
                "signature": signature,
                "dataset": dataset_path.name,
                "complete": int(complete),
                "reason": " | ".join(reasons),
            }
        )

    aggregate_fields = [
        "signature",
        "method",
        "dataset",
        "k",
        "complete_dataset",
        "run_count",
        "roc_auc_mean",
        "roc_auc_std",
        "roc_auc_min",
        "roc_auc_max",
    ]
    aggregate_rows: list[dict[str, object]] = []
    for method in methods:
        for dataset_path in datasets:
            for k in k_values:
                group = [
                    row
                    for row in active
                    if row.get("status") == "ok"
                    and row.get("method") == method
                    and row.get("dataset") == dataset_path.name
                    and int(row.get("k", 0)) == k
                ]
                values = np.asarray([float(row["roc_auc"]) for row in group], dtype=np.float64)
                if values.size:
                    aggregate_rows.append(
                        {
                            "signature": signature,
                            "method": method,
                            "dataset": dataset_path.name,
                            "k": k,
                            "complete_dataset": int(dataset_path.name in complete_datasets),
                            "run_count": int(values.size),
                            "roc_auc_mean": f"{values.mean():.10f}",
                            "roc_auc_std": f"{values.std(ddof=1) if values.size > 1 else 0.0:.10f}",
                            "roc_auc_min": f"{values.min():.10f}",
                            "roc_auc_max": f"{values.max():.10f}",
                        }
                    )

    summary_fields = [
        "signature",
        "method",
        "k",
        "dataset_count",
        "roc_auc_mean",
        "roc_auc_std",
        "roc_auc_median",
        "roc_auc_q1",
        "roc_auc_q3",
        "roc_auc_min",
        "roc_auc_max",
    ]
    summary_rows: list[dict[str, object]] = []
    for method in methods:
        for k in k_values:
            values = np.asarray(
                [
                    float(row["roc_auc_mean"])
                    for row in aggregate_rows
                    if row["method"] == method
                    and int(row["k"]) == k
                    and int(row["complete_dataset"]) == 1
                ],
                dtype=np.float64,
            )
            if not values.size:
                continue
            summary_rows.append(
                {
                    "signature": signature,
                    "method": method,
                    "k": k,
                    "dataset_count": int(values.size),
                    "roc_auc_mean": f"{values.mean():.10f}",
                    "roc_auc_std": f"{values.std(ddof=1) if values.size > 1 else 0.0:.10f}",
                    "roc_auc_median": f"{np.median(values):.10f}",
                    "roc_auc_q1": f"{np.quantile(values, 0.25):.10f}",
                    "roc_auc_q3": f"{np.quantile(values, 0.75):.10f}",
                    "roc_auc_min": f"{values.min():.10f}",
                    "roc_auc_max": f"{values.max():.10f}",
                }
            )

    write_rows(
        output_dir / "neighborhood_dataset_status.csv",
        ["signature", "dataset", "complete", "reason"],
        dataset_status_rows,
    )
    write_rows(
        output_dir / "neighborhood_auc_dataset_mean.csv",
        aggregate_fields,
        aggregate_rows,
    )
    write_rows(
        output_dir / "neighborhood_auc_summary.csv",
        summary_fields,
        summary_rows,
    )
    return len(complete_datasets), len(datasets)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare the AUROC robustness of PyOD KNN, PyOD LUNAR, and GBGAD "
            "under a common neighborhood-size grid."
        )
    )
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "datasets" / "Classical")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "k_sensitivity",
    )
    parser.add_argument("--k-values", nargs="+", type=int, default=list(DEFAULT_K_VALUES))
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        default=list(METHODS),
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--knn-no-standardize", action="store_true")
    parser.add_argument("--lunar-model-type", choices=("WEIGHT", "SCORE"), default="WEIGHT")
    parser.add_argument("--lunar-epochs", type=int, default=200)

    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument("--ae-hidden-dims", nargs="+", type=int, default=[128, 64])
    parser.add_argument("--gnn-hidden-dim", type=int, default=32)
    parser.add_argument("--gnn-layers", type=int, default=2)
    parser.add_argument("--scorer-hidden-dims", nargs="+", type=int, default=[64, 32])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--gbgad-epochs", type=int, default=100)
    parser.add_argument("--gbgad-pretrain-epochs", type=int, default=20)
    parser.add_argument("--ball-update-interval", type=int, default=5)
    parser.add_argument("--min-ball-size", type=int, default=5)
    parser.add_argument("--recon-weight", type=float, default=1.0)
    parser.add_argument("--compact-weight", type=float, default=0.2)
    parser.add_argument("--pseudo-weight", type=float, default=0.5)
    parser.add_argument("--pseudo-ratio", type=float, default=0.15)
    parser.add_argument("--teacher-rec-weight", type=float, default=0.33)
    parser.add_argument("--offset-epsilon", type=float, default=1e-6)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    args.methods = list(dict.fromkeys(args.methods))
    args.k_values = sorted(set(args.k_values))
    if not args.k_values or min(args.k_values) < 1:
        raise ValueError("--k-values must contain positive integers.")
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1.")
    if args.min_ball_size < 2:
        raise ValueError("--min-ball-size must be at least 2.")
    if args.lunar_epochs < 1 or args.gbgad_epochs < 1:
        raise ValueError("Training epochs must be positive.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for GBGAD but is not available.")


def main() -> None:
    args = parse_args()
    validate_args(args)
    version = pyod_version() if any(method in {"KNN", "LUNAR"} for method in args.methods) else ""
    dataset_paths = resolve_dataset_paths(args.data, args.datasets)
    signature = make_signature(args, dataset_paths, version)
    print(
        f"Experiment signature={signature} | datasets={len(dataset_paths)} "
        f"| k={args.k_values} | methods={args.methods} | repeats={args.repeats}"
    )
    for path in dataset_paths:
        print(f"  {path.name}")
    if args.dry_run:
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "signature": signature,
        "data": str(args.data.resolve()),
        "datasets": [path.name for path in dataset_paths],
        "methods": args.methods,
        "k_values": args.k_values,
        "repeats": args.repeats,
        "seeds": [args.seed + index for index in range(args.repeats)],
        "pyod_version": version,
        "gbgad": {
            "implementation": "export_gbgad_scores.py",
            "latent_dim": args.latent_dim,
            "ae_hidden_dims": args.ae_hidden_dims,
            "gnn_hidden_dim": args.gnn_hidden_dim,
            "gnn_layers": args.gnn_layers,
            "scorer_hidden_dims": args.scorer_hidden_dims,
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "min_ball_size": args.min_ball_size,
            "epochs": args.gbgad_epochs,
            "pretrain_epochs": args.gbgad_pretrain_epochs,
            "ball_update_interval": args.ball_update_interval,
            "recon_weight": args.recon_weight,
            "compact_weight": args.compact_weight,
            "pseudo_weight": args.pseudo_weight,
            "pseudo_ratio": args.pseudo_ratio,
            "teacher_rec_weight": args.teacher_rec_weight,
            "offset_epsilon": args.offset_epsilon,
            "graph_k_policy": "min(requested_k, M-1) at each structure refresh",
            "device": args.device,
        },
        "knn": {"method": "largest", "standardize": not args.knn_no_standardize},
        "lunar": {"model_type": args.lunar_model_type, "epochs": args.lunar_epochs},
    }
    (args.output_dir / "neighborhood_experiment_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    runs_path = args.output_dir / "neighborhood_auc_runs.csv"
    all_rows = read_rows(runs_path)
    done = completed_keys(all_rows)

    for dataset_path in dataset_paths:
        dataset = load_experiment_dataset(dataset_path)
        if dataset.labels is None:
            raise ValueError(f"Dataset {dataset_path.name} has no evaluation labels.")
        labels = normalize_binary_labels(dataset.labels)
        # Keep the GBGAD input identical to export_gbgad_scores.py.  The KNN
        # and LUNAR helpers perform their own baseline-specific preprocessing.
        features = dataset.features
        for k in args.k_values:
            for method in args.methods:
                count = expected_repeats(method, args.repeats)
                for repeat_index in range(count):
                    seed = args.seed + repeat_index if method != "KNN" else -1
                    key = (signature, method, dataset_path.name, k, repeat_index + 1, seed)
                    if key in done:
                        print(f"Skipping completed {method} | {dataset_path.name} | k={k} | repeat={repeat_index + 1}")
                        continue
                    row: dict[str, object] = {
                        "signature": signature,
                        "method": method,
                        "dataset": dataset_path.name,
                        "k": k,
                        "repeat": repeat_index + 1,
                        "seed": seed,
                        "samples": int(features.shape[0]),
                        "features": int(features.shape[1]),
                        "requested_k": k,
                        "pyod_version": version if method in {"KNN", "LUNAR"} else "",
                        "feature_key": dataset.feature_key,
                        "label_key": dataset.label_key or "",
                    }
                    started = time.perf_counter()
                    try:
                        if method == "KNN":
                            auc, metadata = fit_pyod_knn(
                                features,
                                labels,
                                k=k,
                                standardize=not args.knn_no_standardize,
                                n_jobs=args.n_jobs,
                            )
                        elif method == "LUNAR":
                            auc, metadata = fit_pyod_lunar(
                                features,
                                labels,
                                k=k,
                                seed=seed,
                                model_type=args.lunar_model_type,
                                epochs=args.lunar_epochs,
                                n_jobs=args.n_jobs,
                            )
                        else:
                            auc, metadata = fit_gbgad(
                                features,
                                labels,
                                k=k,
                                seed=seed,
                                args=args,
                            )
                        status = str(metadata.pop("status", "ok"))
                        error = str(metadata.pop("error", ""))
                        row.update(metadata)
                        row.update(
                            {
                                "status": status,
                                "roc_auc": "" if auc is None else f"{auc:.10f}",
                                "fit_seconds": f"{time.perf_counter() - started:.6f}",
                                "error": error,
                            }
                        )
                    except Exception as exc:  # noqa: BLE001 - failures are recorded for resume.
                        row.update(
                            {
                                "status": "failed",
                                "fit_seconds": f"{time.perf_counter() - started:.6f}",
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                    all_rows.append({name: str(row.get(name, "")) for name in RUN_FIELDS})
                    write_rows(runs_path, list(RUN_FIELDS), all_rows)
                    print(
                        f"{row['status']} | {method} | {dataset_path.name} | k={k} "
                        f"| repeat={repeat_index + 1}"
                        + (f" | AUROC={float(row['roc_auc']):.6f}" if row.get("roc_auc") else "")
                        + (f" | {row['error']}" if row.get("error") else "")
                    )
                    if row["status"] == "failed" and args.fail_fast:
                        raise RuntimeError(str(row["error"]))
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    complete, total = build_outputs(
        args.output_dir,
        all_rows,
        signature=signature,
        methods=args.methods,
        datasets=dataset_paths,
        k_values=args.k_values,
        repeats=args.repeats,
    )
    print(f"Complete-case datasets: {complete}/{total}")
    print(f"Results saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
