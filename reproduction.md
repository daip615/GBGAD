# GBGAD: Unsupervised anomaly detection via latent-space granular-ball graph learning

GBGAD learns sample representations with an autoencoder and constructs a neighborhood graph of granular balls in the latent space. The scoring network uses both the sample representation and its graph-derived regional representation. Reconstruction error, relative deviation within a ball, and ball isolation provide proxy supervision.

## Code and data

The main experiment and auxiliary scripts share the model, trainer, and data loader in `gbgad/` and `experiment_data.py`. The complete model constructs the graph using Euclidean distances between ball centers and excludes each ball from its own neighbor set.

| Path | Purpose |
|---|---|
| `export_gbgad_scores.py` | Train the complete GBGAD model and compute AUROC and AP |
| `plot_roc.py` | Draw the 28 ROC panels in Fig. 2 from sample scores |
| `evaluate_gmean.py` | Compute maximum G-mean from saved sample scores |
| `friedman_significance_analysis.py` | Generate significance tests, rank tables, and Fig. 3 |
| `experiments/run_k_sensitivity.py` | Compare AUROC for GBGAD, KNN, and LUNAR across six neighborhood sizes on 16 datasets |
| `experiments/run_noise.py` | Compute AUROC for GBGAD and UniCAD on paired corrupted inputs and prepare comparison tables |
| `experiments/run_module_ablation.py` | Run module ablation and evaluate AUROC, AP, and maximum G-mean |
| `experiments/run_proxy_ablation.py` | Run proxy-supervision ablation and evaluate AUROC, AP, and maximum G-mean |
| `experiments/plot_k_sensitivity.py` | Draw the RQ2 AUROC box plots |
| `experiments/plot_noise_robustness.py` | Draw the RQ3 AUROC curves in Fig. 5 |
| `datasets/Classical/` | 28 feature and label files used in the experiments |
| `Classical_roc_scores/` | Per-sample anomaly scores for all 14 main-experiment methods |
| `reference_results/` | Manuscript result tables |

The 28 datasets comprise 24 conventional anomaly detection datasets and four MVTec-AD categories from [ADBench](https://github.com/Minqi824/ADBench). The MVTec-AD files contain the supplied 512-dimensional feature vectors. Each NPZ file contains `X`, a matrix with one sample per row, and `y`, the evaluation labels with 1 denoting an anomaly. The bundled filenames are listed in [the dataset information table](docs/datasets.csv). For the noise experiment, `datasets/name_mapping.json` links them to the original benchmark filenames used to derive the corruption seeds.

## Installation

Use Python 3.10 and a PyTorch build appropriate for the available CPU or GPU. From the extracted `GBGAD-main` directory, install the model and auxiliary experiment dependencies.

```bash
python -m pip install -r requirements-experiments.txt
```

`requirements.txt` lists NumPy, SciPy, scikit-learn, and PyTorch. The experiment requirements add PyOD 3.3.0 for KNN and LUNAR, plus pandas and Matplotlib for plotting. The manuscript reports Ubuntu 24.04.2 LTS, Python 3.10.20, PyTorch 2.13.0 with CUDA 13.0, an Intel Core Ultra 9 285K, 62 GiB RAM, and an NVIDIA GeForce RTX 5090 D v2.

## Main experiment

GBGAD applies feature-wise Z-score standardization with means and standard deviations computed over all samples in each dataset. The transductive protocol fits the model and computes anomaly scores on the same set of samples. Ground-truth labels are used for evaluation. The default configuration uses seed 42, latent dimension 8, five graph neighbors, minimum child-ball size 5, 20 autoencoder pretraining epochs, and 100 joint-training epochs.

```bash
python export_gbgad_scores.py --data datasets/Classical --output-dir outputs/GBGAD --device cpu
python evaluate_gmean.py --datasets-dir datasets/Classical --method GBGAD=outputs/GBGAD
```

The exporter uses scikit-learn's `roc_auc_score` and `average_precision_score` to compute AUROC and AP. It saves these metrics in `gbgad_summary.csv` alongside the per-sample score files. The shared evaluation script reads those scores and computes the maximum geometric mean of sensitivity and specificity over score thresholds using evaluation labels. Use `--device cuda` with a compatible GPU and run each entry point with `--help` to inspect its options.

### ROC curves (Fig. 2)

```bash
python plot_roc.py --gbgad-scores-dir outputs/GBGAD
python plot_roc.py --gbgad-scores-dir Classical_roc_scores/GBGAD --baseline-scores-dir Classical_roc_scores
```

The first command plots GBGAD on all 28 datasets using the scores generated in the main experiment above. The second redraws Fig. 2 directly from the original per-sample scores for GBGAD and its 13 baselines, which are included in `Classical_roc_scores/`. The directory contains one subdirectory per method and one CSV per dataset. Each CSV uses the corresponding dataset stem and contains a `score` column. Scores follow the dataset's sample order or include a zero-based `index` column. The RQ1 tables in `reference_results/RQ1/` report the corresponding dataset-level metrics. The command writes a PDF, a PNG, and an AUROC CSV to `outputs/roc/` by default.

### Statistical comparisons (Fig. 3)

The following command uses `RQ1-AUROC.csv`, `RQ1-AP.csv`, and `RQ1-G_mean.csv` in `reference_results/RQ1/`. Each dataset contributes one paired observation per method. The script uses the 28 dataset rows and skips the `AVG` summary row. It applies the Friedman test with the Iman–Davenport correction and draws Nemenyi critical-difference diagrams at `--alpha 0.10`. It reports the average ranks and assigns the average rank to tied scores.

```bash
python friedman_significance_analysis.py
```

The combined figure is `outputs/statistical_tests/friedman_nemenyi_three_metrics.pdf`. The same folder contains the individual diagrams, rank tables, and statistical reports. The options `--auc-input`, `--ap-input`, and `--gmean-input` accept separate metric tables.

## Neighborhood size and ablations

```bash
python experiments/run_k_sensitivity.py --device cpu
python experiments/plot_k_sensitivity.py
python experiments/run_module_ablation.py --device cpu
python experiments/run_proxy_ablation.py --device cpu
```

The sensitivity study reports AUROC for `k = 2, 5, 10, 15, 20, 50`. The default run produces `outputs/k_sensitivity/neighborhood_auc_dataset_mean.csv`, which is the input to the default RQ2 plotting command. The module study runs seven combinations of model components and writes `Model-Structure-AUROC.csv`, `Model-Structure-AP.csv`, and `Model-Structure-G_mean.csv` to `outputs/module_ablation/` by default. Each file lists datasets by row and variants by column, with variant 111 labeled `GBGAD`. The `AVG` row uses the common set of datasets with valid metrics for all selected variants. The same command also saves sample scores and `module_ablation_summary.csv`.

The proxy-supervision study fits the complete model and three joint-training controls that omit either or both structural proxy terms. When a single term is omitted, the remaining weights are renormalized. The `GBGAD-t_i` control trains only the autoencoder with reconstruction loss and directly scores samples using the proxy formula.

The proxy study writes `Proxy-Supervision-AUROC.csv`, `Proxy-Supervision-AP.csv`, and `Proxy-Supervision-G_mean.csv`. Each file has one row per dataset, one column per model, and an `AVG` row computed over datasets completed by all five configurations. Details are in [the ablation guide](docs/ablation.md#proxy-supervision-ablation).

### Neighborhood-size box plots (Fig. 4)

The packaged AUROC tables in `reference_results/RQ2/` supply the values reported in Fig. 4. The plotting script uses the 16 datasets in manuscript order and writes a PNG and a PDF.

```bash
python experiments/plot_k_sensitivity.py --input reference_results/RQ2 --output outputs/k_sensitivity/reference_fig4.png
```

## Attribute noise and Fig. 5

The noise experiment reports AUROC. It selects 10% of attributes, rounded up to a whole feature, and replaces selected values for sample fractions from 0 to 0.50 in increments of 0.05. Replacement values are sampled uniformly from each selected attribute's observed range before standardization. GBGAD and UniCAD use paired corruptions. First complete the GBGAD grid, then provide its output directory to the UniCAD runner.

```bash
python experiments/run_noise.py gbgad --device cpu
python -m pip install -r requirements-unicad.txt
git clone https://github.com/BabelTower/UniCAD.git external/UniCAD
python experiments/run_noise.py unicad --unicad-root external/UniCAD --gbgad-reference-dir outputs/noise/gbgad/GBGAD_RUN_ID --device cpu
python experiments/run_noise.py tables --gbgad-reference-dir outputs/noise/gbgad/GBGAD_RUN_ID --unicad-results-dir outputs/noise/unicad/UNICAD_RUN_ID
```

Substitute the run IDs printed by the respective commands. Each method uses its main-experiment fitting and scoring procedure at every noise level, including a fresh fit on the clean data at zero noise. The UniCAD comparison checks its paired inputs against the completed GBGAD run. The table command computes drops using each method's clean-data AUROC from the same paired run. The following command reads the `GBGAD_AUROC.csv` and `UniCAD_AUROC.csv` matrices generated by the table command in `outputs/noise/tables/`.

```bash
python experiments/plot_noise_robustness.py
```

The following command redraws Fig. 5 from the reported GBGAD and UniCAD AUROC tables.

```bash
python experiments/plot_noise_robustness.py --gbgad-input reference_results/RQ3/GBGAD_AUROC.csv --unicad-input reference_results/RQ3/UniCAD_AUROC.csv --output outputs/noise/reference_fig5.png
```

See [the noise guide](docs/noise.md) for dependency details, paired run checks, and plot outputs.

## Reported results and run outputs

The files in `reference_results/` contain the results reported in the manuscript. The commands in this guide generate new results in `outputs/`. The reported RQ3 matrices supply the input for redrawing Fig. 5 as described in the [noise guide](docs/noise.md#plot-the-comparison).

## Citation and contributions

Cite Peng Dai, NianZhe Wu, and Song Deng, *GBGAD: Unsupervised anomaly detection via latent-space granular-ball graph learning*. Cite the original benchmark and datasets and the relevant baseline implementations when using them. [ADBench](https://github.com/Minqi824/ADBench) · [PyOD](https://github.com/yzhao062/pyod) · [UniCAD](https://github.com/BabelTower/UniCAD)

The original data and external repositories retain their respective terms. This package specifies no separate software license. Reports of reproducibility issues should include the command, dependency versions, dataset identifier, and any output manifest.
