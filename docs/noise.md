# Attribute-noise robustness (RQ3)

This experiment compares GBGAD and UniCAD when **10% of the attributes** are selected for random value replacement. The public entry point is `experiments/run_noise.py`; the supporting modules are in `experiments/noise/`.

## Protocol

For a dataset with `N` samples and `D` attributes, the selected attribute count is `max(1, ceil(0.10 * D))`. The sample corruption levels are `beta = 0, 0.05, ..., 0.50`; each level affects `ceil(N * beta)` samples. Values in every selected attribute of these samples are replaced with uniform draws from that attribute's clean observed range. Thus, 10% is the requested attribute fraction, whereas beta is the affected sample fraction. Rounding can make the actual attribute fraction larger than 10% (for example, 2 of 13 attributes).

The selected attributes, sample ordering and replacement values are fixed within a dataset/repetition. Sample sets are nested across beta. Both methods receive paired corrupted inputs. Replacement occurs **before** the model's feature standardization, and labels are used only for evaluation. The public experiment uses `q=0.10` and one repetition. Its evaluation metric is AUROC.

The base noise and GBGAD model seeds are 42. Use the filenames in `datasets/Classical/` directly (e.g., `--datasets glass`). To reproduce the RQ3 perturbations, [the shared noise code](../experiments/noise/corruption.py) includes the original ADBench number in the seed identifier for each of the 24 numbered benchmarks. For example, both runners read `glass.npz` and use `14_glass.npz` only when deriving the random seeds. For the four MVTec-AD categories and other unlisted files, the filename itself is the seed identifier.

## Dependencies

Install the repository requirements, including plotting dependencies, in the Python environment used to run the commands. GBGAD uses the shared model at the project root. UniCAD additionally requires:

- An externally supplied copy of the official UniCAD source, passed through `--unicad-root`. The adapter checks `unicad/model.py`, `unicad/em.py`, `unicad/gof.py`, and `unicad/utils.py`.
- The Student mixture dependency: `python -m pip install smm==0.1.5`. Alternatively, the original dependency source can be placed under the supplied UniCAD directory as `vendor/smm-0.1.5/src/smm/`.

Third-party UniCAD source is not redistributed in this package. Use the source and its applicable terms from the original UniCAD project. The adapter calls the official GOF scorer and uses the retained main-experiment training/scoring procedure in `experiments/noise/unicad_adapter.py`; installing the full Lightning/ADBench stack is not required for this adapter.

## 1. Run GBGAD

Run all commands from the repository root. Inspect the data, rounded attribute counts, and output location without training:

```bash
python experiments/run_noise.py gbgad --device cpu --dry-run
```

Run the full 28-dataset, 11-level experiment:

```bash
python experiments/run_noise.py gbgad --device cuda
```

Use `--device cpu` if CUDA is unavailable. Other retained runner options, such as `--datasets wine` or `--epochs`, are forwarded unchanged. Reducing epochs is only a functionality check and is not the paper configuration. Default GBGAD training uses 20 pretraining epochs and 100 joint epochs. New results are saved under `outputs/noise/gbgad/GBGAD_RUN_ID/`; the signature includes settings, source hashes, data hashes and software versions. Repeating the same invocation reuses successful rows and retries unsuccessful rows.

## 2. Run the paired UniCAD comparison

First finish GBGAD at **all 11 beta values**. Copy the printed signature directory into the following command:

```bash
python experiments/run_noise.py unicad --unicad-root /path/to/UniCAD --gbgad-reference-dir outputs/noise/gbgad/GBGAD_RUN_ID --device cuda --dry-run
```

Then run training by removing `--dry-run`:

```bash
python experiments/run_noise.py unicad --unicad-root /path/to/UniCAD --gbgad-reference-dir outputs/noise/gbgad/GBGAD_RUN_ID --device cuda
```

Replace `/path/to/UniCAD` and `GBGAD_RUN_ID` with the inputs for your run. The reference directory must contain `multifeature_noise_experiment_manifest.json` and a complete `multifeature_noise_auc_runs.csv` for q=0.10 and repeat=1. The runner verifies data and source hashes, requires the same NumPy version as the GBGAD reference, reconstructs its corruption plans, and checks pairing before training. The paired comparison uses the completed GBGAD run from this workflow.

UniCAD uses the settings in the main experiment's adapter, including 10 mixture components, hidden and latent dimensions of 128, 200 pretraining epochs, 3 alternating iterations with 100 network updates per iteration, seed 42, and vector GOF scoring. Outputs are written to `outputs/noise/unicad/UNICAD_RUN_ID/` with per-condition results, completeness status, manifests, and comparison summaries. The UniCAD runner supports subset scheduling and CSV checkpoints.

## Clean-data fits and comparison tables

For both methods, beta=0 supplies the clean feature matrix to the same fitting and scoring procedure used at the other noise levels. The resulting AUROC serves as the clean baseline for that method and dataset. At every beta the AUROC drop is the clean-data AUROC minus that condition's AUROC.

Generate comparison matrices from the two completed paired runs:

```bash
python experiments/run_noise.py tables --gbgad-reference-dir outputs/noise/gbgad/GBGAD_RUN_ID --unicad-results-dir outputs/noise/unicad/UNICAD_RUN_ID
```

This writes the following new files under `outputs/noise/tables/`:

- `GBGAD_AUROC.csv` and `UniCAD_AUROC.csv`: dataset rows, beta columns, and an AVG row, in the Fig. 5 input format.
- `noise_table_provenance.csv`: each matched condition's AUROC, its clean baseline, and the corresponding drop.
- `noise_auc_summary.csv`: equal-weight dataset mean AUROC and mean drop from the method's clean-data AUROC at each beta.
- `noise_table_sources.json`: the input run manifests and result files.

The table builder requires successful results for every dataset and noise level. It writes the computed tables to the specified output directory.

## Plot the comparison

Plot the two AUROC matrices generated under `outputs/noise/tables/`:

```bash
python experiments/plot_noise_robustness.py
```

The default output is `outputs/noise/fig5.png`, with PDF, SVG and provenance files generated alongside it. GBGAD and UniCAD are stacked vertically, and each method retains two panels containing 14 datasets each.

The following command redraws Fig. 5 from the reported AUROC matrices.

```bash
python experiments/plot_noise_robustness.py --gbgad-input reference_results/RQ3/GBGAD_AUROC.csv --unicad-input reference_results/RQ3/UniCAD_AUROC.csv --output outputs/noise/reference_fig5.png
```

The plotting input schema is exactly `dataset,beta=0.00,...,beta=0.50`, with 28 dataset rows and one `AVG` row.

## UniCAD source access

Obtain the original source from [BabelTower/UniCAD](https://github.com/BabelTower/UniCAD). For example, run `git clone https://github.com/BabelTower/UniCAD.git external/UniCAD` from the implementation directory, then use `--unicad-root external/UniCAD` in the UniCAD commands above. Downloading and extracting the official source archive is an alternative to Git.
