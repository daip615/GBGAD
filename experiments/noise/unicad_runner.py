"""UniCAD robustness at 10% attributes, paired with the GBGAD noise run.

Noise is generated before standardization. The main-experiment UniCAD fitter
trains and scores at every beta, including a clean-data fit at beta=0.
Requested dataset and beta subsets limit scheduling within the same experiment.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import inspect
import json
import math
import os
import platform
import sys
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from . import gbgad_runner as multi
from . import unicad_adapter as reference
from experiment_data import load_experiment_dataset, match_dataset_path

ROOT = Path(__file__).resolve().parents[2]
FEATURE_FRACTION = 0.10
DEFAULT_NOISE_LEVELS = tuple(i / 20 for i in range(11))
PROTOCOL = "unicad_gbgad_paired_q10_v2"
PARAMETERS = (
    "clusters", "outlier_ratio", "hidden_dim", "latent_dim", "pretrain_epochs",
    "pretrain_learning_rate", "batch_size", "training_iterations", "network_steps",
    "joint_learning_rate", "smm_max_iterations", "smm_tolerance", "score_type",
)
RUN_FIELDS = (
    "signature", "dataset", "method", "feature_fraction", "noise_level", "repeat",
    "noise_seed", "model_seed", "corruption_seed", "extension_seed", "status",
    "roc_auc", "samples", "features", "selected_feature_count",
    "actual_feature_fraction", "selected_feature_indices", "selected_feature_minima",
    "selected_feature_maxima", "selected_count", "selected_fraction", "replaced_cell_count",
    "changed_cell_count", "selected_rows_sha256", "input_sha256", "fit_seconds",
    "score_seconds", "retained_samples", "source_kind", "score_path", "error",
)


def main_defaults() -> argparse.Namespace:
    return reference.parse_args([])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = main_defaults()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets" / "Classical")
    parser.add_argument("--unicad-root", type=Path, default=defaults.unicad_root)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "noise" / "unicad")
    parser.add_argument("--gbgad-reference-dir", type=Path, required=True,
                        help="Directory containing the completed GBGAD noise run and its manifest.")
    parser.add_argument("--datasets", nargs="+", help="Schedule only these datasets, using file stems.")
    parser.add_argument("--noise-levels", type=float, nargs="+", default=list(DEFAULT_NOISE_LEVELS))
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--save-scores", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args(argv)
    for name in (*PARAMETERS, "seed"):
        setattr(args, name, getattr(defaults, name))
    return args


def file_sha256(path: Path) -> str:
    return multi.file_sha256(path)


def array_sha256(values: np.ndarray) -> str:
    a = np.ascontiguousarray(values)
    digest = hashlib.sha256(str((a.shape, a.dtype.str)).encode())
    digest.update(a.tobytes())
    return digest.hexdigest()


def validate_scores(scores: np.ndarray, sample_count: int) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if values.shape != (sample_count,) or not np.isfinite(values).all():
        raise ValueError("UniCAD scores must be finite, one per evaluation sample.")
    # Official vector GOF scores are not probabilities and can exceed one.
    return values


def fit_kwargs(args: argparse.Namespace, unicad_root: Path) -> dict:
    result = {name: getattr(args, name) for name in PARAMETERS if name != "clusters"}
    return {**result, "unicad_root": unicad_root, "device_name": args.device,
            "seed": args.seed, "components": args.clusters}


def run_key(row: dict) -> tuple:
    return str(row["signature"]), str(row["dataset"]), float(row["noise_level"])


def _atomic_csv(path: Path, fields: tuple | list, rows: list[dict]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def publish(output: Path, name: str, fields: tuple | list, rows: list[dict]) -> None:
    path = output / name
    checkpoint = path.with_suffix(".checkpoint.csv")
    _atomic_csv(checkpoint, fields, rows)
    try:
        _atomic_csv(path, fields, rows)
    except PermissionError:
        print(f"CSV busy: {path.name}; checkpoint saved, training continues.", flush=True)


@contextmanager
def output_lock(output: Path):
    """An OS-held lease is released even if a process exits unexpectedly."""
    with (output / "runner.lock").open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another process is using {output}") from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def restore_attempts(output: Path, signature: str, names: list[str]) -> dict:
    attempts: dict = {}
    for path in (output / "unicad_noise_auc_runs.csv", output / "unicad_noise_auc_runs.checkpoint.csv"):
        if not path.exists():
            continue
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        seen = set()
        for row in rows:
            key = run_key(row)
            if (key in seen or key[0] != signature or key[1] not in names
                    or key[2] not in DEFAULT_NOISE_LEVELS or row["status"] not in {"ok", "failed"}):
                raise ValueError(f"Invalid resume record in {path}: {key}")
            seen.add(key)
            if row["status"] == "ok":
                auc = float(row["roc_auc"])
                if row["source_kind"] != "main_script_fit" or not math.isfinite(auc) or not 0 <= auc <= 1:
                    raise ValueError(f"Invalid fitted result in {path}: {key}")
            old = attempts.get(key)
            if old and old["status"] == row["status"] == "ok" and old != row:
                raise ValueError(f"Conflicting successful snapshots: {key}")
            if not old or row["status"] == "ok":
                attempts[key] = row
    return attempts


def prepare(args: argparse.Namespace) -> dict:
    reference.validate_args(args)
    if not args.noise_levels or any(not math.isfinite(x) or x not in DEFAULT_NOISE_LEVELS for x in args.noise_levels):
        raise ValueError("Use beta values from 0, 0.05, ..., 0.50.")
    args.noise_levels = sorted(set(args.noise_levels))
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"} or device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Select cpu, or an available CUDA device.")
    protected = [ROOT / "reference_results", ROOT / "Classical_roc_scores", ROOT / "Classical_all_evaluation",
                 ROOT / "gbgad_multifeature_noise_results", ROOT / "实验", ROOT / "roc_scores"]
    target = args.output_dir.resolve()
    if any(target == x.resolve() or x.resolve() in target.parents for x in protected):
        raise ValueError("UniCAD noise results need a separate output directory.")
    root = reference.resolve_unicad_root(args.unicad_root)
    manifest_path = args.gbgad_reference_dir / "multifeature_noise_experiment_manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    settings = previous["settings"]
    if FEATURE_FRACTION not in settings["feature_fractions"] or settings["repeats"] != 1:
        raise ValueError("Expected the saved GBGAD q=10%, repeat=1 reference.")
    if previous["software"]["numpy"] != np.__version__:
        raise ValueError(f"Paired noise requires NumPy {previous['software']['numpy']}; current {np.__version__}.")
    for path in multi.gbgad_sources():
        name = path.relative_to(ROOT).as_posix()
        if previous["sources"].get(name) != file_sha256(path):
            raise ValueError(f"GBGAD noise source differs: {name}. Generate a reference with this package.")
    paths = [args.data / item["name"] for item in previous["datasets"]]
    names = [p.name for p in paths]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate reference dataset names.")
    for path, old in zip(paths, previous["datasets"]):
        if file_sha256(path) != old["sha256"]:
            raise ValueError(f"Dataset differs from the GBGAD noise reference: {path}")
    selected = paths
    if args.datasets:
        matches = {name: match_dataset_path(paths, name) for name in args.datasets}
        missing = [name for name, path in matches.items() if path is None]
        if missing:
            raise ValueError(f"Unknown dataset(s): {missing}")
        selected = list(dict.fromkeys(path for path in matches.values() if path is not None))
    runs_file = args.gbgad_reference_dir / "multifeature_noise_auc_runs.csv"
    with runs_file.open(encoding="utf-8-sig", newline="") as handle:
        saved = [r for r in csv.DictReader(handle) if float(r["feature_fraction"]) == FEATURE_FRACTION]
    pairs = {}
    for row in saved:
        key = row["dataset"], float(row["noise_level"])
        if key in pairs or row["signature"] != previous["signature"] or row["status"] != "ok" or int(row["repeat"]) != 1:
            raise ValueError(f"Invalid GBGAD reference record: {key}")
        pairs[key] = row
    if set(pairs) != {(n, b) for n in names for b in DEFAULT_NOISE_LEVELS}:
        raise ValueError("The GBGAD 10% reference is incomplete.")
    source_paths = [Path(__file__), Path(reference.__file__), *multi.gbgad_sources(),
                    *sorted((root / "unicad").glob("*.py"))]
    smm_class = reference.load_smm_class(root)
    reference.load_official_gof_class(root)
    source_paths.extend(sorted(Path(inspect.getfile(smm_class)).parent.glob("*.py")))
    sources = {str(p.resolve()): file_sha256(p) for p in source_paths}
    payload = {
        "protocol": PROTOCOL, "feature_fraction": FEATURE_FRACTION,
        "noise_levels": list(DEFAULT_NOISE_LEVELS), "repeat": 1, "noise_seed": settings["noise_seed"],
        "model": {**{n: getattr(args, n) for n in PARAMETERS}, "seed": args.seed, "device": args.device},
        "baseline_mode": "fit", "save_scores": args.save_scores,
        "datasets": previous["datasets"], "sources": sources,
        "gbgad_manifest_sha256": file_sha256(manifest_path), "gbgad_runs_sha256": file_sha256(runs_file),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                     "scikit_learn": version("scikit-learn")},
    }
    signature = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    return {"root": root, "paths": paths, "selected": selected, "names": names,
            "pairs": pairs,
            "noise_seed": settings["noise_seed"], "signature": signature,
            "manifest": {"signature": signature, **payload,
                         "training": "fit_unicad_scores on the features for each beta",
                         "baseline_policy": "fit the main-experiment algorithm at beta=0 on clean data",
                         "summary_policy": "equal dataset weights; only datasets complete at all eleven beta values"}}


def check_pair(row: dict, saved: dict) -> None:
    for key in ("corruption_seed", "extension_seed", "samples", "features", "selected_feature_count",
                "selected_count", "replaced_cell_count", "changed_cell_count"):
        if int(row[key]) != int(saved[key]):
            raise ValueError(f"GBGAD noise pairing mismatch: {key}")
    for key in ("selected_feature_indices", "selected_feature_minima", "selected_feature_maxima"):
        if json.loads(row[key]) != json.loads(saved[key]):
            raise ValueError(f"GBGAD noise pairing mismatch: {key}")


def build_outputs(output: Path, attempts: dict, context: dict) -> int:
    sig = context["signature"]
    successful = {(r["dataset"], float(r["noise_level"])): r for r in attempts.values() if r["status"] == "ok"}
    complete = [n for n in context["names"] if all((n, b) in successful for b in DEFAULT_NOISE_LEVELS)]
    status = [{"dataset": n, "complete": int(n in complete),
               "missing_beta": json.dumps([b for b in DEFAULT_NOISE_LEVELS if (n, b) not in successful])}
              for n in context["names"]]
    publish(output, "unicad_noise_dataset_status.csv", ["dataset", "complete", "missing_beta"], status)
    matrix = []
    for n in context["names"]:
        row = {"dataset": n}
        for b in DEFAULT_NOISE_LEVELS:
            record = successful.get((n, b))
            row[f"beta_{b:.2f}"] = float(record["roc_auc"]) if record else ""
        row["mean"] = fmean(row[f"beta_{b:.2f}"] for b in DEFAULT_NOISE_LEVELS) if n in complete else ""
        matrix.append(row)
    summary = []
    comparison = []
    if complete:
        ub = fmean(float(successful[n, 0.0]["roc_auc"]) for n in complete)
        gb = fmean(float(context["pairs"][n, 0.0]["roc_auc"]) for n in complete)
        for b in DEFAULT_NOISE_LEVELS:
            u = fmean(float(successful[n, b]["roc_auc"]) for n in complete)
            g = fmean(float(context["pairs"][n, b]["roc_auc"]) for n in complete)
            summary.append({"signature": sig, "feature_fraction": FEATURE_FRACTION, "noise_level": b,
                            "dataset_count": len(complete), "roc_auc_mean": u, "clean_auc_mean": ub, "auc_drop": ub - u})
            comparison.append({"noise_level": b, "dataset_count": len(complete), "GBGAD": g,
                               "UniCAD": u, "GBGAD_drop": gb - g, "UniCAD_drop": ub - u})
        avg = {"dataset": "AVG", **{f"beta_{b:.2f}": summary[j]["roc_auc_mean"] for j, b in enumerate(DEFAULT_NOISE_LEVELS)}}
        avg["mean"] = fmean(x["roc_auc_mean"] for x in summary)
        matrix.append(avg)
    publish(output, "unicad_noise_auc_matrix.csv", ["dataset", *[f"beta_{b:.2f}" for b in DEFAULT_NOISE_LEVELS], "mean"], matrix)
    publish(output, "unicad_noise_auc_summary.csv", ["signature", "feature_fraction", "noise_level", "dataset_count", "roc_auc_mean", "clean_auc_mean", "auc_drop"], summary)
    publish(output, "gbgad_unicad_noise_auc_comparison.csv", ["noise_level", "dataset_count", "GBGAD", "UniCAD", "GBGAD_drop", "UniCAD_drop"], comparison)
    return len(complete)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    context = prepare(args)
    output = args.output_dir / context["signature"]
    print(f"UniCAD | q=10% | scheduled={len(context['selected'])} datasets x {len(args.noise_levels)} beta values "
          f"| clean baseline=fit | device={args.device}", flush=True)
    print(f"Output: {output.resolve()}", flush=True)
    if args.dry_run:
        for path in context["selected"]:
            x = load_experiment_dataset(path).features
            print(f"{path.name}: N={len(x)}, D={x.shape[1]}, selected attributes={multi.feature_count(x.shape[1], FEATURE_FRACTION)}", flush=True)
        return 0
    output.mkdir(parents=True, exist_ok=True)
    with output_lock(output):
        manifest_path = output / "unicad_noise_experiment_manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != context["manifest"]:
            raise ValueError("Existing manifest does not match this configuration.")
        manifest_path.write_text(json.dumps(context["manifest"], ensure_ascii=False, indent=2), encoding="utf-8")
        attempts = restore_attempts(output, context["signature"], context["names"])
        failed = False
        try:
            for path in context["selected"]:
                dataset = load_experiment_dataset(path)
                labels = reference.normalize_binary_labels(dataset.labels)
                if labels is None or set(np.unique(labels)) != {0, 1}:
                    raise ValueError(f"Binary evaluation labels are required: {path}")
                x = np.asarray(dataset.features, dtype=np.float32)
                plan = multi.build_corruption_plan(x, dataset_name=path.name, noise_seed=context["noise_seed"], repeat=1, max_feature_fraction=FEATURE_FRACTION)
                for beta in args.noise_levels:
                    row = {"signature": context["signature"], "dataset": path.name, "method": "UniCAD",
                           "feature_fraction": FEATURE_FRACTION, "noise_level": beta, "repeat": 1,
                           "noise_seed": context["noise_seed"], "model_seed": args.seed}
                    key = run_key(row)
                    if key in attempts and attempts[key]["status"] == "ok":
                        print(f"skip | {path.name} | beta={beta:.2f}", flush=True)
                        continue
                    print(f"start | {path.name} | beta={beta:.2f}", flush=True)
                    noisy = result = None
                    try:
                        noisy, selected, columns = multi.inject_multifeature_noise(x, plan, feature_fraction=FEATURE_FRACTION, noise_level=beta)
                        row.update({"samples": len(x), "features": x.shape[1], "corruption_seed": plan.seed,
                                    "extension_seed": plan.extension_seed, "selected_feature_count": len(columns),
                                    "actual_feature_fraction": len(columns) / x.shape[1],
                                    "selected_feature_indices": json.dumps(columns.tolist()),
                                    "selected_feature_minima": json.dumps(plan.feature_minima[:len(columns)].tolist()),
                                    "selected_feature_maxima": json.dumps(plan.feature_maxima[:len(columns)].tolist()),
                                    "selected_count": len(selected), "selected_fraction": len(selected) / len(x),
                                    "replaced_cell_count": len(selected) * len(columns),
                                    "changed_cell_count": int(np.count_nonzero(noisy[np.ix_(selected, columns)] != x[np.ix_(selected, columns)])),
                                    "selected_rows_sha256": array_sha256(selected), "input_sha256": array_sha256(noisy)})
                        check_pair(row, context["pairs"][path.name, beta])
                        result = reference.fit_unicad_scores(noisy, **fit_kwargs(args, context["root"]))
                        scores = validate_scores(result.scores, len(x))
                        auc = float(roc_auc_score(labels, scores))
                        row.update({"fit_seconds": result.fit_seconds, "score_seconds": result.score_seconds,
                                    "retained_samples": result.retained_samples, "source_kind": "main_script_fit"})
                        if args.save_scores:
                            score_path = output / "scores" / path.stem / f"beta_{beta:.2f}.csv"
                            reference.save_scores(score_path, scores, labels)
                            row["score_path"] = str(score_path.resolve())
                        row.update({"status": "ok", "roc_auc": auc, "error": ""})
                    except Exception as exc:
                        row.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
                        failed = True
                    finally:
                        del noisy, result
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    attempts[key] = {name: str(row.get(name, "")) for name in RUN_FIELDS}
                    publish(output, "unicad_noise_auc_runs.csv", RUN_FIELDS, list(attempts.values()))
                    print(f"{row['status']} | {path.name} | beta={beta:.2f} | AUC={row.get('roc_auc', '')} | {row.get('error', '')}", flush=True)
                    if row["status"] == "failed" and args.fail_fast:
                        return 1
                build_outputs(output, attempts, context)
        finally:
            complete = build_outputs(output, attempts, context)
            print(f"Complete datasets (all 11 beta values): {complete}/{len(context['names'])}; output={output.resolve()}", flush=True)
        return 1 if failed else 0
