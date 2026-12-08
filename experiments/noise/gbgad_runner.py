"""Run GBGAD on paired, nested attribute corruptions and report AUROC."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_CEILING
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from . import corruption
from experiment_data import load_experiment_dataset
from export_gbgad_scores import normalize_binary_labels
from gbgad import GBGADConfig, GBGADTrainer


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FEATURE_FRACTIONS = (0.10,)
PROTOCOL_NAME = "gbnod_multifeature_value_replacement_v1"
RUN_FIELDS = (
    "signature", "dataset", "feature_fraction", "noise_level", "repeat",
    "corruption_seed", "extension_seed", "noise_seed", "model_seed",
    "status", "roc_auc", "samples", "features", "selected_feature_count",
    "actual_feature_fraction", "selected_feature_indices", "selected_feature_minima",
    "selected_feature_maxima", "constant_feature_count", "selected_count",
    "selected_fraction", "replaced_cell_count", "changed_cell_count",
    "nested_corruption", "M", "M_over_N", "final_loss", "fit_seconds",
    "reused_from", "feature_key", "label_key", "noise_protocol", "error",
)
FIT_FIELDS = ("roc_auc", "M", "M_over_N", "final_loss")


def feature_count(d: int, feature_fraction: float) -> int:
    if d < 1:
        raise ValueError("The dataset must have at least one feature.")
    if not math.isfinite(feature_fraction) or not 0.0 < feature_fraction <= 1.0:
        raise ValueError("Feature fractions must be finite and lie in (0, 1].")
    # Decimal avoids e.g. ceil(100 * 0.07) spuriously becoming 8.
    count = int((Decimal(d) * Decimal(str(float(feature_fraction)))).to_integral_value(
        rounding=ROUND_CEILING
    ))
    return min(d, max(1, count))


@dataclass(frozen=True)
class CorruptionPlan:
    shape: tuple[int, int]
    feature_indices: np.ndarray
    feature_minima: np.ndarray
    feature_maxima: np.ndarray
    sample_order: np.ndarray
    replacement_values: np.ndarray
    seed: int
    extension_seed: int


def build_corruption_plan(
    features: np.ndarray,
    *,
    dataset_name: str,
    noise_seed: int,
    repeat: int,
    max_feature_fraction: float = 0.10,
) -> CorruptionPlan:
    clean = np.asarray(features, dtype=np.float32)
    # Use the original benchmark identifier to keep the paired perturbations reproducible.
    dataset_name = corruption.original_dataset_names().get(dataset_name, dataset_name)
    base = corruption.build_corruption_plan(
        clean, dataset_name=dataset_name, noise_seed=noise_seed, repeat=repeat
    )
    count = feature_count(clean.shape[1], max_feature_fraction)
    extension_seed = corruption.stable_corruption_seed(
        noise_seed, dataset_name + "|multifeature-extension-v1", repeat
    )
    rng = np.random.default_rng(extension_seed)
    others = np.delete(np.arange(clean.shape[1], dtype=np.int64), base.feature_index)
    indices = np.r_[base.feature_index, rng.permutation(others)][:count]
    minima = clean[:, indices].min(axis=0).astype(np.float64)
    maxima = clean[:, indices].max(axis=0).astype(np.float64)
    values = np.empty((clean.shape[0], count), dtype=np.float32)
    values[:, 0] = base.replacement_values
    for column in range(1, count):
        values[:, column] = rng.uniform(minima[column], maxima[column], clean.shape[0])
    return CorruptionPlan(
        shape=clean.shape, feature_indices=indices, feature_minima=minima,
        feature_maxima=maxima, sample_order=base.sample_order,
        replacement_values=values, seed=base.seed, extension_seed=extension_seed,
    )


def inject_multifeature_noise(
    features: np.ndarray,
    plan: CorruptionPlan,
    *,
    feature_fraction: float,
    noise_level: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clean = np.asarray(features, dtype=np.float32)
    if clean.ndim != 2 or clean.shape != plan.shape or not np.isfinite(clean).all():
        raise ValueError("Features must be finite and match the corruption plan shape.")
    if not math.isfinite(noise_level) or not 0.0 <= noise_level <= 1.0:
        raise ValueError("Sample noise level beta must be finite and lie in [0, 1].")
    count = feature_count(clean.shape[1], feature_fraction)
    if count > len(plan.feature_indices):
        raise ValueError("The requested attribute fraction exceeds this plan's capacity.")
    n_selected = int(np.ceil(clean.shape[0] * noise_level))
    rows = plan.sample_order[:n_selected]
    columns = plan.feature_indices[:count]
    noisy = np.array(clean, dtype=np.float32, copy=True, order="K")
    if n_selected:
        noisy[np.ix_(rows, columns)] = plan.replacement_values[:n_selected, :count]
    return noisy, rows.copy(), columns.copy()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = GBGADConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets" / "Classical")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "gbgad_multifeature_noise_results")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--feature-fractions", type=float, nargs="+", default=list(DEFAULT_FEATURE_FRACTIONS),
                        help="Fractions of attributes, e.g. 0.01 0.05 0.10 (not percentages).")
    parser.add_argument("--noise-levels", type=float, nargs="+", default=list(corruption.DEFAULT_NOISE_LEVELS),
                        help="Fractions beta of samples; must include the clean reference 0.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--noise-seed", type=int, default=42)
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--device", default=defaults.device)
    for name in ("latent_dim", "gnn_hidden_dim", "gnn_layers", "epochs", "pretrain_epochs",
                 "ball_update_interval", "graph_k", "min_ball_size"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    for name in ("ae_hidden_dims", "scorer_hidden_dims"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, nargs="+", default=list(getattr(defaults, name)))
    for name in ("dropout", "learning_rate", "weight_decay", "recon_weight", "compact_weight",
                 "pseudo_weight", "pseudo_ratio", "teacher_rec_weight", "offset_epsilon"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if not args.feature_fractions or not args.noise_levels:
        raise ValueError("Attribute fractions and sample noise levels must not be empty.")
    for fraction in args.feature_fractions:
        feature_count(1, fraction)
    if any(not math.isfinite(v) or not 0.0 <= v <= 1.0 for v in args.noise_levels):
        raise ValueError("All sample noise levels must be finite and lie in [0, 1].")
    args.feature_fractions = sorted(set(args.feature_fractions))
    corruption.validate_args(args)
    for name in ("latent_dim", "gnn_hidden_dim", "learning_rate", "offset_epsilon"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive and finite.")
    for name in ("weight_decay", "recon_weight", "compact_weight", "pseudo_weight"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be nonnegative and finite.")
    if not math.isfinite(args.dropout) or not 0.0 <= args.dropout < 1.0:
        raise ValueError("--dropout must lie in [0, 1).")
    if not math.isfinite(args.teacher_rec_weight) or not 0.0 <= args.teacher_rec_weight <= 1.0:
        raise ValueError("--teacher-rec-weight must lie in [0, 1].")
    if any(value < 1 for value in [*args.ae_hidden_dims, *args.scorer_hidden_dims]):
        raise ValueError("Every hidden layer width must be positive.")
    if args.model_seed < 0 or args.noise_seed < 0:
        raise ValueError("Random seeds must be nonnegative.")
    if args.model_seed + args.repeats - 1 >= 2**32:
        raise ValueError("All model seeds must be smaller than 2**32 (NumPy seed limit).")
    # Never allow --output-dir to redirect new output into existing single-feature results.
    output = args.output_dir.resolve()
    protected = [ROOT / "gbgad_gbnod_noise_results",
                 ROOT / "实验" / "实验结果" / "03_属性替换噪声"]
    if any(output == p.resolve() or p.resolve() in output.parents for p in protected):
        raise ValueError("Use a separate output directory for the multi-attribute experiment.")


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _stream_digest(handle)


def _stream_digest(handle) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def gbgad_sources() -> list[Path]:
    return [
        Path(__file__).resolve(), Path(corruption.__file__).resolve(),
        corruption.DATASET_NAME_MAPPING,
        ROOT / "export_gbgad_scores.py", ROOT / "experiment_data.py",
        *sorted((ROOT / "gbgad").glob("*.py")),
    ]


def experiment_manifest(args: argparse.Namespace, datasets: list[Path]) -> dict:
    sources = {path.relative_to(ROOT).as_posix(): file_sha256(path) for path in gbgad_sources()}
    data = [{"name": path.name, "path": str(path.resolve()), "sha256": file_sha256(path)} for path in datasets]
    settings = {key: value for key, value in vars(args).items()
                if key not in {"data", "output_dir", "datasets", "dry_run", "fail_fast"}}
    payload = {"protocol": PROTOCOL_NAME, "settings": settings,
               "sources": sources, "datasets": data,
               "feature_rounding": "max(1, ceil(D*q)); decimal arithmetic",
               "sample_rounding": "ceil(N*beta)",
               "software": {"python": platform.python_version(), "numpy": np.__version__,
                            "torch": torch.__version__, "scikit_learn": version("scikit-learn")}}
    signature = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    return {"signature": signature, **payload,
            "gbgad": asdict(corruption.build_reference_config(args, args.model_seed)),
            "noise_policy": {
                "replacement": "uniform in each selected attribute's clean-data [min, max]",
                "same_samples_across_selected_attributes": True,
                "nested_attribute_sets": True, "nested_sample_sets": True,
                "shared_replacement_draws": True, "first_attribute_matches_original": True,
                "constant_attributes": "retained; constant and changed-cell counts recorded",
                "repeat_policy": "both model_seed and noise_seed increment by repeat index",
                "identical_input_reuse": "within each dataset/repeat; explicit reused_from field",
            },
            "training_policy": "transductive GBGAD fit on corrupted X",
            "label_policy": "labels excluded from corruption and training; AUROC evaluation only",
            "summary_policy": "equal dataset weights; common complete datasets across all q/beta/repeats; SD uses ddof=1 and is blank for n=1"}


def run_key(row: dict) -> tuple:
    return (str(row["signature"]), str(row["dataset"]), float(row["feature_fraction"]),
            float(row["noise_level"]), int(row["repeat"]), int(row["noise_seed"]), int(row["model_seed"]))


def build_outputs(
    output_dir: Path, all_rows: list[dict], *, signature: str, datasets: list[Path],
    feature_fractions: list[float], noise_levels: list[float], repeats: int,
) -> tuple[int, int]:
    # The latest attempt wins. Successful keys are unique in normal execution.
    active = {run_key(row): row for row in all_rows if row.get("signature") == signature}
    groups: dict[tuple[str, float, float], dict[int, dict]] = {}
    for row in active.values():
        if row.get("status") == "ok":
            groups.setdefault((row["dataset"], float(row["feature_fraction"]),
                               float(row["noise_level"])), {})[int(row["repeat"])] = row
    expected = set(range(1, repeats + 1))
    complete_names: set[str] = set()
    status_rows = []
    for path in datasets:
        missing = []
        for q in feature_fractions:
            for beta in noise_levels:
                valid = set(groups.get((path.name, q, beta), {}))
                if valid != expected:
                    missing.append(f"q={q:g},beta={beta:g}: repeats={sorted(valid)} expected={sorted(expected)}")
        if not missing:
            complete_names.add(path.name)
        status_rows.append({"signature": signature, "dataset": path.name,
                            "complete": int(not missing), "reason": " | ".join(missing)})
    means = []
    for path in datasets:
        for q in feature_fractions:
            for beta in noise_levels:
                group = groups.get((path.name, q, beta), {})
                if not group:
                    continue
                records = [group[r] for r in sorted(expected & set(group))]
                if not records:
                    continue
                values = np.asarray([float(row["roc_auc"]) for row in records])
                baseline = groups.get((path.name, q, 0.0), {})
                paired = [(float(row["roc_auc"]), float(baseline[int(row["repeat"])]["roc_auc"]))
                          for row in records if int(row["repeat"]) in baseline]
                changes = [value - clean for value, clean in paired]
                relative = [(value - clean) / clean * 100.0 for value, clean in paired if clean > 0]
                retention = [value / clean for value, clean in paired if clean > 0]
                means.append({
                    "signature": signature, "dataset": path.name, "feature_fraction": q,
                    "noise_level": beta, "selected_feature_count": records[0]["selected_feature_count"],
                    "actual_feature_fraction": records[0]["actual_feature_fraction"],
                    "complete_dataset": int(path.name in complete_names), "run_count": len(values),
                    "roc_auc_mean": float(values.mean()),
                    "roc_auc_std": float(values.std(ddof=1)) if len(values) > 1 else "",
                    "roc_auc_min": float(values.min()), "roc_auc_max": float(values.max()),
                    "paired_clean_count": len(paired),
                    "auc_change": float(np.mean(changes)) if changes else "",
                    "relative_change_count": len(relative),
                    "auc_change_percent": float(np.mean(relative)) if relative else "",
                    "auc_retention": float(np.mean(retention)) if retention else "",
                })
    summaries = []
    for q in feature_fractions:
        for beta in noise_levels:
            group = [row for row in means if row["complete_dataset"]
                     and row["feature_fraction"] == q and row["noise_level"] == beta]
            if not group:
                continue
            values = np.asarray([row["roc_auc_mean"] for row in group])
            summary = {"signature": signature, "feature_fraction": q, "noise_level": beta,
                       "dataset_count": len(group), "roc_auc_mean": float(values.mean()),
                       "roc_auc_std_across_datasets": float(values.std(ddof=1)) if len(values) > 1 else "",
                       "roc_auc_median": float(np.median(values)),
                       "auc_change_mean": float(np.mean([row["auc_change"] for row in group]))}
            for source, target in [("auc_change_percent", "auc_change_percent_mean"),
                                   ("auc_retention", "auc_retention_mean")]:
                valid = [row[source] for row in group if row[source] != ""]
                summary[target] = float(np.mean(valid)) if valid else ""
                summary[target + "_dataset_count"] = len(valid)
            # Initialization/corruption variability of the macro-average is distinct
            # from heterogeneity across datasets.
            repeat_means = [np.mean([float(groups[(p.name, q, beta)][r]["roc_auc"])
                                    for p in datasets if p.name in complete_names])
                            for r in sorted(expected)]
            summary["roc_auc_macro_std_across_repeats"] = float(np.std(repeat_means, ddof=1)) if repeats > 1 else ""
            summaries.append(summary)
    corruption.write_rows(output_dir / "multifeature_noise_dataset_status.csv",
                        ["signature", "dataset", "complete", "reason"], status_rows)
    mean_fields = ["signature", "dataset", "feature_fraction", "noise_level", "selected_feature_count",
                   "actual_feature_fraction", "complete_dataset", "run_count", "roc_auc_mean", "roc_auc_std",
                   "roc_auc_min", "roc_auc_max", "paired_clean_count", "auc_change", "relative_change_count",
                   "auc_change_percent", "auc_retention"]
    corruption.write_rows(output_dir / "multifeature_noise_auc_dataset_mean.csv", mean_fields, means)
    summary_fields = ["signature", "feature_fraction", "noise_level", "dataset_count", "roc_auc_mean",
                      "roc_auc_std_across_datasets", "roc_auc_macro_std_across_repeats", "roc_auc_median",
                      "auc_change_mean", "auc_change_percent_mean", "auc_change_percent_mean_dataset_count",
                      "auc_retention_mean", "auc_retention_mean_dataset_count"]
    corruption.write_rows(output_dir / "multifeature_noise_auc_summary.csv", summary_fields, summaries)
    return len(complete_names), len(datasets)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    validate_args(args)
    paths = corruption.resolve_dataset_paths(args.data, args.datasets)
    if not paths:
        raise ValueError(f"No supported datasets found in {args.data}.")
    manifest = experiment_manifest(args, paths)
    signature = manifest["signature"]
    output = args.output_dir / signature
    logical_runs = len(paths) * len(args.feature_fractions) * len(args.noise_levels) * args.repeats
    print(f"Signature={signature} | datasets={len(paths)} | q={args.feature_fractions} "
          f"| beta={args.noise_levels} | repeats={args.repeats} | result rows={logical_runs}", flush=True)
    print(f"Output: {output.resolve()}", flush=True)
    if args.dry_run:
        for path in paths:
            data = load_experiment_dataset(path)
            n, d = data.features.shape
            counts = {q: feature_count(d, q) for q in args.feature_fractions}
            print(f"{path.name}: N={n}, D={d}, selected attributes={counts}")
        return 0
    output.mkdir(parents=True, exist_ok=True)
    (output / "multifeature_noise_experiment_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    runs_path = output / "multifeature_noise_auc_runs.csv"
    all_rows = corruption.read_rows(runs_path)
    attempts = {run_key(row): row for row in all_rows}

    def persist(row: dict) -> None:
        attempts[run_key(row)] = {name: str(row.get(name, "")) for name in RUN_FIELDS}
        corruption.write_rows(runs_path, RUN_FIELDS, list(attempts.values()))

    for path in paths:
        dataset = features = labels = None
        data_error = ""
        try:
            dataset = load_experiment_dataset(path)
            if dataset.labels is None:
                raise ValueError("Evaluation requires binary labels.")
            labels = normalize_binary_labels(dataset.labels)
            if set(np.unique(labels)) != {0, 1}:
                raise ValueError("AUROC requires both normal and anomalous samples.")
            features = np.asarray(dataset.features, dtype=np.float32)
        except Exception as exc:
            data_error = f"{type(exc).__name__}: {exc}"
        for repeat in range(1, args.repeats + 1):
            noise_seed = args.noise_seed + repeat - 1
            model_seed = args.model_seed + repeat - 1
            plan = None
            plan_error = data_error
            if not plan_error:
                try:
                    plan = build_corruption_plan(features, dataset_name=path.name, noise_seed=noise_seed,
                                                 repeat=repeat, max_feature_fraction=max(args.feature_fractions))
                except Exception as exc:
                    plan_error = f"{type(exc).__name__}: {exc}"
            cache = {}
            if plan is not None:
                for previous in attempts.values():
                    if (previous["signature"] == signature and previous["dataset"] == path.name
                            and int(previous["repeat"]) == repeat and previous["status"] == "ok"
                            and int(previous["model_seed"]) == model_seed
                            and int(previous["noise_seed"]) == noise_seed):
                        beta = float(previous["noise_level"])
                        cache[(beta, 0 if beta == 0 else int(previous["selected_feature_count"]))] = previous
            for q in args.feature_fractions:
                for beta in args.noise_levels:
                    row = {"signature": signature, "dataset": path.name, "feature_fraction": q,
                           "noise_level": beta, "repeat": repeat, "noise_seed": noise_seed,
                           "model_seed": model_seed, "noise_protocol": PROTOCOL_NAME, "nested_corruption": 1}
                    key = run_key(row)
                    if key in attempts and attempts[key]["status"] == "ok":
                        print(f"skip | {path.name} | q={q:g} | beta={beta:g} | repeat={repeat}", flush=True)
                        continue
                    started = time.perf_counter()
                    trainer = result = noisy = None
                    try:
                        if plan_error:
                            raise ValueError(plan_error)
                        noisy, selected_rows, columns = inject_multifeature_noise(
                            features, plan, feature_fraction=q, noise_level=beta
                        )
                        count, n_selected = len(columns), len(selected_rows)
                        row.update({
                            "corruption_seed": plan.seed, "extension_seed": plan.extension_seed,
                            "samples": features.shape[0], "features": features.shape[1],
                            "selected_feature_count": count, "actual_feature_fraction": count / features.shape[1],
                            "selected_feature_indices": json.dumps(columns.tolist()),
                            "selected_feature_minima": json.dumps(plan.feature_minima[:count].tolist()),
                            "selected_feature_maxima": json.dumps(plan.feature_maxima[:count].tolist()),
                            "constant_feature_count": int(np.count_nonzero(plan.feature_minima[:count] == plan.feature_maxima[:count])),
                            "selected_count": n_selected, "selected_fraction": n_selected / features.shape[0],
                            "replaced_cell_count": n_selected * count,
                            "changed_cell_count": int(np.count_nonzero(noisy[np.ix_(selected_rows, columns)] != features[np.ix_(selected_rows, columns)])),
                            "feature_key": dataset.feature_key, "label_key": dataset.label_key or "",
                        })
                        cache_key = (beta, 0 if beta == 0 else count)
                        if cache_key in cache:
                            source = cache[cache_key]
                            row.update({name: source[name] for name in FIT_FIELDS})
                            row.update({"fit_seconds": 0.0,
                                        "reused_from": f"q={source['feature_fraction']},beta={source['noise_level']}"})
                        else:
                            trainer = GBGADTrainer(corruption.build_reference_config(args, model_seed))
                            result = trainer.fit(noisy)
                            scores = np.asarray(result.scores, dtype=np.float64).reshape(-1)
                            ball_count = len(result.balls)
                            corruption.validate_train_result(scores, np.asarray(result.ball_assignments).reshape(-1),
                                                           sample_count=len(features), ball_count=ball_count)
                            row.update({"roc_auc": f"{roc_auc_score(labels, scores):.10f}", "M": ball_count,
                                        "M_over_N": ball_count / len(features),
                                        "final_loss": result.history[-1]["loss"] if result.history else "",
                                        "fit_seconds": time.perf_counter() - started, "reused_from": ""})
                        row.update({"status": "ok", "error": ""})
                        cache[cache_key] = dict(row)
                    except Exception as exc:
                        row.update({"status": "failed", "fit_seconds": time.perf_counter() - started,
                                    "error": f"{type(exc).__name__}: {exc}"})
                    finally:
                        del trainer, result, noisy
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    persist(row)
                    print(f"{row['status']} | {path.name} | q={q:g} | beta={beta:g} | repeat={repeat} "
                          f"| attributes={row.get('selected_feature_count', '?')} | AUROC={row.get('roc_auc', '')} "
                          f"| reused={row.get('reused_from', '')} | {row.get('error', '')}", flush=True)
                    if row["status"] == "failed" and args.fail_fast:
                        build_outputs(output, list(attempts.values()), signature=signature, datasets=paths,
                                      feature_fractions=args.feature_fractions, noise_levels=args.noise_levels,
                                      repeats=args.repeats)
                        raise RuntimeError(row["error"])
    complete, total = build_outputs(output, list(attempts.values()), signature=signature, datasets=paths,
                                    feature_fractions=args.feature_fractions, noise_levels=args.noise_levels,
                                    repeats=args.repeats)
    print(f"Complete datasets across all q/beta/repeats: {complete}/{total}", flush=True)
    print(f"Results saved to {output.resolve()}", flush=True)
    return 0 if complete == total else 1
