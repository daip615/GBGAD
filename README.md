# GBGAD: Unsupervised anomaly detection via latent-space granular-ball graph learning

The implementation is in the [GBGAD-main subdirectory](GBGAD-main/). All commands and paths below refer to that directory. After extracting this repository archive, enter the implementation directory first:

```bash
cd GBGAD-main
```


GBGAD learns sample representations with an autoencoder, constructs a granular-ball neighborhood graph, and combines sample and graph-derived regional representations for anomaly scoring. Reconstruction error, within-ball deviation and inter-ball isolation supply proxy supervision for joint training.

This package includes the previously distributed core, auxiliary experiment scripts with their dependencies, input feature datasets, and copies of the manuscript result tables. New runs are saved under `outputs/`; reference CSVs are kept separate.

## Implementation provenance and scope

There are two implementation snapshots. The root `gbgad/` uses center-only graph distances. The workspace implementation preserved in `experiments/_runtime/gbgad/` adds the two ball radii to center distances and uses a different neighbor-selection convention. The auxiliary launchers run the latter in a separate process; they do not silently import the root model. The snapshots are not numerically interchangeable. See `docs/provenance.md`.

The unified proxy-ablation entry runs four joint-training configurations plus the reconstruction-only AE control GBGAD-t_i. Complete GBGAD calls the main-exporter trainer bundled in `experiments/_runtime/`; the original root release is preserved separately. It does not import historical metrics. The two single-term deletion teachers were implemented from saved remove-and-renormalize settings; their deleted original source was not recovered. Outputs are three dataset-by-model CSVs, each with an AVG row over the common completed datasets. No separate average table is produced. See `docs/proxy_supervision.md`.

## Code information

| Manuscript component | Entry point | Coverage |
|---|---|---|
| Main GBGAD scores | `export_gbgad_scores.py` | Root implementation; scores and AUROC/AP |
| RQ2: sensitivity to k | `experiments/run_k_sensitivity.py` | KNN, LUNAR and GBGAD; 16 datasets, six k values |
| RQ3: attribute noise | `experiments/run_noise.py` | GBGAD and paired UniCAD; 10% of attributes |
| Module/proxy ablation | `experiments/run_ablation.py` | Seven module combinations; five proxy-supervision columns |
| Maximum G-mean | `experiments/evaluate_gmean.py` | Evaluate saved scores without fitting a model |
| Shared auxiliary implementations | `experiments/_runtime/` | Original experiment scripts and workspace dependencies |
| Original main inputs | `datasets/Classical/` | Original 28 NPZ files, unchanged |
| Auxiliary experiment inputs | `datasets/paper_inputs/` | Numbered copies of the same 28 NPZ files |
| Manuscript data | `reference_results/` | RQ1/RQ2/RQ3 and ablation CSV copies |

The three experiment launchers are convenient entry points, not self-contained implementations. The original main-model files are preserved; auxiliary dependencies are isolated under `experiments/_runtime/`. Upload the complete directory, including both `gbgad/` and `experiments/_runtime/`.

## Requirements

Use Python 3.10 or a compatible environment with NumPy, SciPy, scikit-learn and PyTorch. Install the auxiliary dependencies with:

```bash
python -m pip install -r requirements-experiments.txt
```

RQ2 loads KNN and LUNAR from PyOD, so the separate LUNAR repository is not required. PyOD 3.3.0 is the version recorded in the saved RQ2 manifest. Install a PyTorch build appropriate for the target CPU/GPU.

For UniCAD, install `requirements-unicad.txt` and supply the original UniCAD source directory using `--unicad-root`, following `docs/noise.md`. Third-party UniCAD source is not bundled. Obtain it from the [official UniCAD repository](https://github.com/BabelTower/UniCAD), for example with `git clone https://github.com/BabelTower/UniCAD.git external/UniCAD`, and pass `--unicad-root external/UniCAD`.

The manuscript reports Python 3.10.20, PyTorch 2.13.0/CUDA 13.0 on Ubuntu 24.04.2, an Intel Core Ultra 9 285K CPU, 62 GiB RAM and an NVIDIA GeForce RTX 5090 D v2 GPU. Archived auxiliary manifests record other environments; see `docs/provenance.md` for the actual records. The requirements are not a lockfile for every historical run.

## Dataset information

The datasets originate from [ADBench](https://github.com/Minqi824/ADBench): 24 conventional anomaly datasets and four category-specific MVTec-AD feature datasets. The MVTec inputs are the supplied 512-dimensional vectors, not raw images. NPZ files contain `X` (samples by features) and `y` (evaluation labels, 1=anomaly).

`docs/datasets.csv` lists dimensions, counts and SHA-256 values. `datasets/name_mapping.json` maps the unnumbered names in the previously distributed archive to the numbered identifiers used by the historical scripts and manuscript tables. Only names of package copies were changed; file bytes were preserved. Filenames matter because noise seeds are derived from the dataset filename. The original data sources' terms and citations continue to apply.

## Methodology

GBGAD uses feature-wise Z-score standardization (`StandardScaler`) fitted to all samples. It is fitted to and scores the same dataset under a transductive protocol. Labels do not enter model training. The auxiliary KNN/LUNAR and non-111 module paths additionally handle non-finite input values using feature medians, with zero as the fallback when an entire feature is non-finite. See the experiment-specific documents for these differences.

AUROC and AP assess rankings. Maximum G-mean is selected over score thresholds using evaluation labels; it is a post-hoc evaluation measure, not an unsupervised deployment threshold. The archived evaluator's score-rounding conventions are retained.

The default GBGAD configuration uses latent dimension 8, k=5, minimum child-ball size 5, 20 pretraining epochs, 100 joint-training epochs, refresh interval 5, proxy reconstruction weight 0.33, candidate fraction 0.15, and loss weights 1.0/0.2/0.5. See each command's `--help` for all options.

## Usage instructions

Run these commands from the package root. Replace `cpu` with `cuda` when appropriate. Launchers accept overrides for data/output paths and also work when invoked by full path from another directory.

```bash
# Root implementation: sample scores and AUROC/AP.
python export_gbgad_scores.py --data datasets/Classical --output-dir outputs/GBGAD --device cpu
python experiments/evaluate_gmean.py --method GBGAD=outputs/GBGAD

# RQ2: k={2,5,10,15,20,50} on 16 datasets.
python experiments/run_k_sensitivity.py --device cpu
python experiments/plot_k_sensitivity.py

# RQ3: GBGAD, q=0.10 (not the former single-attribute experiment).
python experiments/run_noise.py gbgad --device cpu

# Module ablation and its maximum G-mean evaluation.
python experiments/run_ablation.py module --device cpu
python experiments/run_ablation.py module-gmean

# Train five signal-ablation models; three CSVs with AVG rows.
python experiments/run_ablation.py proxy --device cpu
```

For paired UniCAD noise runs and figure generation, follow `docs/noise.md`. Raw GBGAD noise fitting includes a new beta=0 fit. Publication comparison tables instead use each method's main-experiment beta=0. The noise workflow keeps raw and comparison outputs separate and explicitly identifies the imported baseline.

## Outputs and reference results

New outputs are written to `outputs/k_sensitivity`, `outputs/noise*`, `outputs/module_ablation`, `outputs/module_ablation_gmean` and `outputs/proxy_ablation`. Details of schemas, continuation and plotting are in:

- `docs/k_sensitivity.md`
- `docs/noise.md`
- `docs/ablation.md`
- `docs/provenance.md`

`reference_results/` contains unmodified copies of the author-provided manuscript data. These are not new experiment runs. Full-GBGAD values in the published comparisons are retained from the main experiment; newly fitted full-model values must be identified as reruns rather than substituted silently.

The proxy entry fits all five models through the existing training implementations. Three CSVs retain AVG rows; no historical main-result metrics are read and no separate average table is generated.

## Citation

When using this work, cite the manuscript by Peng Dai, NianZhe Wu and Song Deng: *GBGAD: Unsupervised anomaly detection via latent-space granular-ball graph learning*. Also cite ADBench and the original datasets, PyOD/LUNAR for RQ2, and UniCAD for the applicable comparison. No unverified publication DOI is assigned here.

## License and contributions

This packaging update does not assign a new software license. Retain the applicable source/dataset notices and confirm the authors' intended license before making a licensing claim. Bug reports should include the command, dependency versions, implementation path, dataset identifier and generated manifest. Changes to preprocessing, graph geometry, supervision or evaluation should be described explicitly.