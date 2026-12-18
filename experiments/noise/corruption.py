"""Data selection, deterministic corruption plans and output I/O for RQ3."""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from experiment_data import match_dataset_path
from export_gbgad_scores import build_config as build_gbgad_config, discover_datasets
from gbgad import GBGADConfig


DEFAULT_NOISE_LEVELS = tuple(index / 20 for index in range(11))

# RQ3 used the ADBench number in both random seeds. Keep these identifiers
# stable regardless of the order or subset of datasets selected for a run.
_ADBENCH_IDS = {
    "annthyroid.npz": 2, "breastw.npz": 4, "campaign.npz": 5, "cardio.npz": 6,
    "glass.npz": 14, "Hepatitis.npz": 15, "Ionosphere.npz": 18,
    "Lymphography.npz": 21, "mammography.npz": 23, "mnist.npz": 24,
    "musk.npz": 25, "PageBlocks.npz": 27, "pendigits.npz": 28, "Pima.npz": 29,
    "satellite.npz": 30, "satimage-2.npz": 31, "shuttle.npz": 32,
    "Stamps.npz": 37, "thyroid.npz": 38, "vowels.npz": 40, "Waveform.npz": 41,
    "WBC.npz": 42, "WDBC.npz": 43, "wine.npz": 45,
}


def noise_seed_key(filename: str) -> str:
    """Return the RQ3 seed identifier without changing the input or output name."""
    number = _ADBENCH_IDS.get(filename)
    return filename if number is None else f"{number}_{filename}"


@dataclass(frozen=True)
class CorruptionPlan:
    feature_index: int
    feature_min: float
    feature_max: float
    sample_order: np.ndarray
    replacement_values: np.ndarray
    seed: int


def resolve_dataset_paths(data_path: Path, selected: list[str] | None) -> list[Path]:
    available = discover_datasets(data_path)
    if not selected:
        return available

    resolved: list[Path] = []
    missing: list[str] = []
    for name in selected:
        path = match_dataset_path(available, name)
        if path is None:
            missing.append(name)
        elif path not in resolved:
            resolved.append(path)
    if missing:
        raise FileNotFoundError(
            f"Datasets not found under {data_path}: {', '.join(missing)}"
        )
    return resolved


def stable_corruption_seed(base_seed: int, dataset_name: str, repeat: int) -> int:
    payload = f"{int(base_seed)}|{dataset_name}|{int(repeat)}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
    return value % (2**63 - 1)


def build_corruption_plan(
    features: np.ndarray,
    *,
    dataset_name: str,
    noise_seed: int,
    repeat: int,
) -> CorruptionPlan:
    clean = np.asarray(features, dtype=np.float32)
    if clean.ndim != 2 or clean.shape[0] < 1 or clean.shape[1] < 1:
        raise ValueError(f"Expected a non-empty two-dimensional matrix, got {clean.shape}.")
    if not np.all(np.isfinite(clean)):
        raise ValueError("Features contain NaN or infinite values.")

    seed = stable_corruption_seed(noise_seed, dataset_name, repeat)
    rng = np.random.default_rng(seed)
    feature_index = int(rng.integers(0, clean.shape[1]))
    column = clean[:, feature_index].astype(np.float64, copy=False)
    feature_min = float(column.min())
    feature_max = float(column.max())
    sample_order = np.asarray(rng.permutation(clean.shape[0]), dtype=np.int64)
    replacement_values = rng.uniform(
        feature_min,
        feature_max,
        size=clean.shape[0],
    ).astype(np.float32)
    return CorruptionPlan(
        feature_index=feature_index,
        feature_min=feature_min,
        feature_max=feature_max,
        sample_order=sample_order,
        replacement_values=replacement_values,
        seed=seed,
    )


def build_reference_config(args: argparse.Namespace, model_seed: int) -> GBGADConfig:
    config_args = argparse.Namespace(**vars(args))
    config_args.seed = int(model_seed)
    return build_gbgad_config(config_args)


def validate_train_result(
    scores: np.ndarray,
    assignments: np.ndarray,
    *,
    sample_count: int,
    ball_count: int,
) -> None:
    if scores.shape != (sample_count,):
        raise ValueError(f"GBGAD returned {scores.shape} scores for {sample_count} samples.")
    if not np.all(np.isfinite(scores)):
        raise ValueError("GBGAD produced non-finite anomaly scores.")
    if np.any(scores < 0.0) or np.any(scores > 1.0):
        raise ValueError("GBGAD anomaly scores must lie in [0, 1].")
    if ball_count < 1:
        raise ValueError("GBGAD did not produce any granular balls.")
    if assignments.shape != (sample_count,):
        raise ValueError("The number of ball assignments does not match the sample count.")
    if assignments.min() < 0 or assignments.max() >= ball_count:
        raise ValueError("A ball assignment lies outside [0, M-1].")


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_rows(
    path: Path,
    fieldnames: tuple[str, ...] | list[str],
    rows: list[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})
    os.replace(temporary, path)


def validate_args(args: argparse.Namespace) -> None:
    args.noise_levels = sorted(set(float(value) for value in args.noise_levels))
    if not args.noise_levels or args.noise_levels[0] != 0.0:
        raise ValueError("--noise-levels must include 0 as the clean reference.")
    if args.noise_levels[0] < 0.0 or args.noise_levels[-1] > 1.0:
        raise ValueError("Every GBNOD noise level beta must lie in [0, 1].")
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1.")
    if args.epochs < 1 or args.pretrain_epochs < 0:
        raise ValueError("Training epoch settings are invalid.")
    if args.ball_update_interval < 1 or args.graph_k < 1:
        raise ValueError("Graph and structure-update settings must be positive.")
    if args.min_ball_size < 2:
        raise ValueError("--min-ball-size must be at least 2.")
    if args.gnn_layers < 1:
        raise ValueError("--gnn-layers must be at least 1.")
    if not 0.0 < args.pseudo_ratio < 0.5:
        raise ValueError("--pseudo-ratio must lie in (0, 0.5).")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
