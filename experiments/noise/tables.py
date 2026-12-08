"""Generate noise comparison tables from a pair of completed RQ3 runs."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean


BETAS = tuple(i / 20 for i in range(11))


def _load_manifest(path: Path) -> tuple[dict, str]:
    data = path.read_bytes()
    return json.loads(data.decode("utf-8-sig")), hashlib.sha256(data).hexdigest()


def _read_runs(
    path: Path, signature: str, expected: set[tuple[str, float]], *, method: str,
) -> tuple[dict[tuple[str, float], float], str]:
    data = path.read_bytes()
    records = {}
    for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")):
        if row.get("status") != "ok":
            continue
        if row["signature"] != signature:
            raise ValueError(f"Unexpected signature in {path}")
        if float(row["feature_fraction"]) != 0.10 or int(row["repeat"]) != 1:
            raise ValueError(f"Expected q=0.10 and repeat=1 in {path}")
        beta = float(row["noise_level"])
        if beta not in BETAS:
            raise ValueError(f"Unexpected beta {beta} in {path}")
        key = row["dataset"], beta
        if key in records:
            raise ValueError(f"Duplicate successful result: {key}")
        if method == "UniCAD" and row.get("source_kind") != "main_script_fit":
            raise ValueError(f"UniCAD must use a fitted score for {key}.")
        if beta == 0 and (
            any(int(row[field]) != 0 for field in ("selected_count", "replaced_cell_count", "changed_cell_count"))
            or row.get("reused_from")
        ):
            raise ValueError(f"Expected an uncorrupted fitted baseline in {path} for {key}.")
        auc = float(row["roc_auc"])
        if not math.isfinite(auc) or not 0 <= auc <= 1:
            raise ValueError(f"Invalid AUROC for {key} in {path}")
        records[key] = auc

    if set(records) != expected:
        missing = sorted(expected - set(records))
        extra = sorted(set(records) - expected)
        raise ValueError(
            f"Incomplete or mismatched {method} grid: {len(missing)} missing, "
            f"{len(extra)} extra; first missing={missing[:3]}"
        )
    return records, hashlib.sha256(data).hexdigest()


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def publication_tables(gbgad_dir: Path, unicad_dir: Path, output_dir: Path) -> list[Path]:
    """Use the newly fitted beta=0 AUROC of each method as its clean baseline."""
    gbgad_manifest_path = gbgad_dir / "multifeature_noise_experiment_manifest.json"
    unicad_manifest_path = unicad_dir / "unicad_noise_experiment_manifest.json"
    gbgad_manifest, gbgad_manifest_hash = _load_manifest(gbgad_manifest_path)
    unicad_manifest, unicad_manifest_hash = _load_manifest(unicad_manifest_path)
    settings = gbgad_manifest["settings"]
    if settings["feature_fractions"] != [0.10] or settings["repeats"] != 1:
        raise ValueError("Expected a GBGAD q=0.10, repeat=1 experiment.")
    if (
        unicad_manifest.get("protocol") != "unicad_gbgad_paired_q10_v2"
        or unicad_manifest.get("baseline_mode") != "fit"
        or unicad_manifest.get("feature_fraction") != 0.10
        or unicad_manifest.get("repeat") != 1
    ):
        raise ValueError("Expected a UniCAD q=0.10, repeat=1 run that fits its clean baseline.")
    datasets = gbgad_manifest["datasets"]
    if datasets != unicad_manifest["datasets"] or (
        unicad_manifest["gbgad_manifest_sha256"] != gbgad_manifest_hash
    ):
        raise ValueError("The UniCAD run does not reference the supplied GBGAD manifest.")

    names = [item["name"] for item in datasets]
    dataset_ids = [Path(name).stem for name in names]
    if not names or len(set(dataset_ids)) != len(names) or "AVG" in dataset_ids:
        raise ValueError("Expected a nonempty set of unique dataset identifiers other than AVG.")
    expected = {(name, beta) for name in names for beta in BETAS}

    manifests = (("GBGAD", gbgad_manifest_path, gbgad_manifest, gbgad_manifest_hash,
                  gbgad_dir / "multifeature_noise_auc_runs.csv"),
                 ("UniCAD", unicad_manifest_path, unicad_manifest, unicad_manifest_hash,
                  unicad_dir / "unicad_noise_auc_runs.csv"))
    fields = ["dataset", *[f"beta={beta:.2f}" for beta in BETAS]]
    sources, provenance, summaries, matrices = {}, [], [], {}
    for method, manifest_path, manifest, manifest_hash, raw_path in manifests:
        records, raw_hash = _read_runs(raw_path, manifest["signature"], expected, method=method)
        if method == "GBGAD" and unicad_manifest["gbgad_runs_sha256"] != raw_hash:
            raise ValueError("The UniCAD run does not reference the supplied GBGAD run log.")
        sources[method] = {"signature": manifest["signature"],
                           "manifest": str(manifest_path.resolve()), "manifest_sha256": manifest_hash,
                           "raw_source_csv": str(raw_path.resolve()), "raw_source_sha256": raw_hash}
        matrix = []
        for name, dataset_id in zip(names, dataset_ids):
            clean_auc = records[name, 0.0]
            values = {"dataset": dataset_id}
            for beta in BETAS:
                auc = records[name, beta]
                values[f"beta={beta:.2f}"] = auc
                provenance.append({"method": method, "dataset": dataset_id, "input_dataset": name,
                                   "beta": beta, "auc": auc, "clean_baseline_auc": clean_auc,
                                   "auc_drop": clean_auc - auc, "run_signature": manifest["signature"],
                                   "raw_source_csv": str(raw_path.resolve()), "raw_source_sha256": raw_hash})
            matrix.append(values)
        avg = {"dataset": "AVG", **{field: fmean(row[field] for row in matrix) for field in fields[1:]}}
        matrices[method] = [*matrix, avg]
        for beta in BETAS:
            column = f"beta={beta:.2f}"
            summaries.append({"method": method, "beta": beta, "dataset_count": len(matrix),
                              "mean_auc": avg[column],
                              "mean_auc_drop_from_clean_baseline": fmean(
                                  row["beta=0.00"] - row[column] for row in matrix)})

    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = []
    for method, matrix in matrices.items():
        destination = output_dir / f"{method}_AUROC.csv"
        _write_csv(destination, fields, matrix)
        output_paths.append(destination)
    _write_csv(output_dir / "noise_table_provenance.csv", list(provenance[0]), provenance)
    _write_csv(output_dir / "noise_auc_summary.csv", list(summaries[0]), summaries)
    (output_dir / "noise_table_sources.json").write_text(
        json.dumps({"baseline_policy": "beta=0 fitted on clean input by each method",
                    "datasets": datasets, "sources": sources}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_paths
