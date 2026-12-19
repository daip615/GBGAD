# GBGAD: Unsupervised anomaly detection via latent-space granular-ball graph learning

Peng Dai, NianZhe Wu, and Song Deng

[Quick start with Glass](#quick-start-with-glass) · [Check the reported metrics](#check-the-reported-metrics) · [Redraw Figures 2–5](#redraw-the-reported-figures) · [Reproduction guide](reproduction.md)

## Description

GBGAD detects anomalies without labeled training data. It groups samples into granular balls in an autoencoder’s latent space. A graph of neighboring balls adds regional context to each sample’s representation. Within-ball deviation and ball isolation complement reconstruction error when constructing proxy supervision for the scoring network.

The repository provides GBGAD training and evaluation code, 28 datasets, and scripts for the auxiliary experiments. Archived sample scores for GBGAD and 13 baselines support independent checks of the main comparison. The three metrics are the area under the receiver operating characteristic curve (AUROC), average precision (AP), and the maximum geometric mean of sensitivity and specificity (G-mean).

## Dataset Information

[`datasets/Classical/`](datasets/Classical/) contains 28 NPZ files from [ADBench](https://github.com/Minqi824/ADBench). There are 24 conventional anomaly detection datasets and four MVTec AD categories (bottle, hazelnut, leather, and tile). The latter contain precomputed 512-dimensional image descriptors.

| Array | Contents |
| --- | --- |
| `X` | Numerical feature matrix with one row per sample and one column per feature |
| `y` | One evaluation label per row of `X`. A value of `0` denotes a normal sample and `1` denotes an anomaly. |

The [dataset inventory](docs/datasets.csv) lists sample counts, feature counts, anomaly counts, and SHA-256 checksums. Some reference tables retain the original ADBench numbers. For example, `14_glass` corresponds to `datasets/Classical/glass.npz`. Use the filenames supplied in the repository.

## Code Information

| Location | Purpose |
| --- | --- |
| [`experiment_data.py`](experiment_data.py) and [`gbgad/data.py`](gbgad/data.py) | Load features and labels separately |
| [`gbgad/`](gbgad/) | Construct granular balls, build the graph, define the networks and losses, and train GBGAD |
| [`export_gbgad_scores.py`](export_gbgad_scores.py) | Fit GBGAD, export sample scores, and compute AUROC and AP |
| [`evaluate_gmean.py`](evaluate_gmean.py) | Compute maximum G-mean from saved scores and labels |
| [`plot_roc.py`](plot_roc.py) and [`friedman_significance_analysis.py`](friedman_significance_analysis.py) | Draw ROC curves and compare method ranks across datasets |
| [`experiments/`](experiments/) | Run the sensitivity, noise, and ablation studies and plot the sensitivity and noise results |
| [`Classical_roc_scores/`](Classical_roc_scores/) | One score CSV per method and dataset, organized into 14 method folders |
| [`reference_results/`](reference_results/) and [`fig/`](fig/) | Reported metric tables and the four experimental figures |

## Usage Instructions

### Quick start with Glass

Download and extract the [repository ZIP](https://github.com/daip615/GBGAD/archive/refs/heads/main.zip) or use the supplied code and data archive. Open a terminal in the directory containing `export_gbgad_scores.py` and `requirements.txt`. Run all commands from this directory in a Python 3.10 environment. The quick start uses the CPU and the bundled Glass dataset. See [Requirements](#requirements) for the study environment and optional dependencies.

**1. Install the core dependencies.**

```bash
python -m pip install -r requirements.txt
```

**2. Load Glass in Python.** This optional check prints `(214, 7) (214,) 9` for 214 samples, seven features, and nine anomalies.

```python
import numpy as np

with np.load("datasets/Classical/glass.npz", allow_pickle=False) as data:
    X, y = data["X"], data["y"]
print(X.shape, y.shape, int((y == 1).sum()))
```

**3. Run training and evaluation in the terminal.**

```bash
python export_gbgad_scores.py --data datasets/Classical/glass.npz --output-dir outputs/quickstart/glass/scores --device cpu --seed 42 --fail-fast
python evaluate_gmean.py --datasets-dir datasets/Classical/glass.npz --method GBGAD=outputs/quickstart/glass/scores --output-dir outputs/quickstart/glass/gmean
```

**4. Check the files in `outputs/quickstart/glass/`.**

| Relative path | Expected contents |
| --- | --- |
| `scores/glass.csv` | 214 rows with `index`, `score`, `ball_id`, and `label`. Higher scores indicate stronger evidence of an anomaly. |
| `scores/gbgad_summary.csv` | One row with `status` set to `ok` and values for `roc_auc` and `average_precision` |
| `gmean/gmean_matrix.csv` | Maximum G-mean for Glass and an `AVG` row |

This example trains a new model. Its scores can vary across software versions and devices.

### Check the reported metrics

The following example recomputes the GBGAD metrics from the archived sample scores without training a model. Each dataset receives equal weight. After installing the core dependencies, save the code as `check_metrics.py` in the repository root and run `python check_metrics.py`.

```python
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from evaluate_gmean import maximum_g_mean

metrics = []
for path in sorted(Path("datasets/Classical").glob("*.npz")):
    with np.load(path, allow_pickle=False) as data:
        y = data["y"].reshape(-1)
    csv_path = Path("Classical_roc_scores/GBGAD") / (path.stem + ".csv")
    rows = np.genfromtxt(csv_path, delimiter=",", names=True)
    scores = rows["score"][np.argsort(rows["index"])]
    metrics.append((roc_auc_score(y, scores), average_precision_score(y, scores),
                    maximum_g_mean(y, scores)[0]))

assert len(metrics) == 28
print(np.round(np.mean(metrics, axis=0), 4))
```

The expected output is `[0.8848 0.5485 0.8543]`. These values correspond to the GBGAD means in [Table 5 (AUROC)](reference_results/RQ1/RQ1-AUROC.csv), [Table 6 (AP)](reference_results/RQ1/RQ1-AP.csv), and [Table 7 (maximum G-mean)](reference_results/RQ1/RQ1-G_mean.csv).

### Redraw the reported figures

These commands use the supplied scores and tables. They require no model training or external UniCAD installation.

```bash
python -m pip install -r requirements-experiments.txt
python plot_roc.py --gbgad-scores-dir Classical_roc_scores/GBGAD --baseline-scores-dir Classical_roc_scores
python friedman_significance_analysis.py
python experiments/plot_k_sensitivity.py --input reference_results/RQ2 --output outputs/k_sensitivity/reference_fig4.png
python experiments/plot_noise_robustness.py --gbgad-input reference_results/RQ3/GBGAD_AUROC.csv --unicad-input reference_results/RQ3/UniCAD_AUROC.csv --output outputs/noise/reference_fig5.png
```

| Figure | Analysis | Generated PDF under `outputs/` |
| --- | --- | --- |
| [2](fig/fig2.pdf) | ROC curves for 14 methods on 28 datasets | `roc/roc_comparison_7x4.pdf` |
| [3](fig/fig3.pdf) | Friedman test with the Iman–Davenport correction and Nemenyi comparisons at a significance level of 0.10 | `statistical_tests/friedman_nemenyi_three_metrics.pdf` |
| [4](fig/fig4.pdf) | Sensitivity to neighborhood size | `k_sensitivity/reference_fig4.pdf` |
| [5](fig/fig5.pdf) | Robustness to attribute noise | `noise/reference_fig5.pdf` |

### Train GBGAD on all 28 datasets (RQ1)

The first two commands train and evaluate GBGAD separately on each dataset. The optional third command plots the new curves and requires `python -m pip install -r requirements-experiments.txt`.

```bash
python export_gbgad_scores.py --data datasets/Classical --output-dir outputs/GBGAD --device cpu --seed 42 --fail-fast
python evaluate_gmean.py --datasets-dir datasets/Classical --method GBGAD=outputs/GBGAD --output-dir outputs/gmean
python plot_roc.py --gbgad-scores-dir outputs/GBGAD --output-dir outputs/roc_gbgad
```

Check for 28 successful rows in `outputs/GBGAD/gbgad_summary.csv`. The G-mean results are in `outputs/gmean/gmean_matrix.csv`. The training command fits GBGAD only. Figure 2 uses archived scores for all 14 methods.

### Neighborhood sensitivity (RQ2)

The [sensitivity study](docs/k_sensitivity.md) compares GBGAD, KNN, and LUNAR on 16 datasets at `k = 2, 5, 10, 15, 20, 50`.

```bash
python -m pip install -r requirements-experiments.txt
python experiments/run_k_sensitivity.py --device cpu
python experiments/plot_k_sensitivity.py
```

The plot reads `outputs/k_sensitivity/neighborhood_auc_dataset_mean.csv` from the completed run. Each box summarizes six AUROC values for one method and dataset.

### Attribute noise (RQ3)

GBGAD and UniCAD receive [identical perturbations](docs/noise.md). For each dataset, the script randomly selects 10% of its features, rounding the count up. For a fraction β of samples, it replaces the selected values with uniform draws from each feature’s observed range. Both methods standardize the perturbed data separately at each of 11 levels (β = 0, 0.05, …, 0.50).

Use the same environment for both runs. Install dependencies first. Skip `git clone` if the [UniCAD source](https://github.com/BabelTower/UniCAD) is already in `external/UniCAD/`.

```bash
python -m pip install -r requirements-unicad.txt
git clone https://github.com/BabelTower/UniCAD.git external/UniCAD
python experiments/run_noise.py gbgad --device cpu
```

After GBGAD finishes all 11 levels, replace `GBGAD_RUN_ID` with the last folder name in its printed output path.

```bash
python experiments/run_noise.py unicad --unicad-root external/UniCAD --gbgad-reference-dir outputs/noise/gbgad/GBGAD_RUN_ID --device cpu
```

Replace `UNICAD_RUN_ID` with the corresponding UniCAD folder name and reuse the same `GBGAD_RUN_ID` below. AUROC drops use each method’s own clean fit at β = 0. The plot reads `GBGAD_AUROC.csv` and `UniCAD_AUROC.csv` from `outputs/noise/tables/`.

```bash
python experiments/run_noise.py tables --gbgad-reference-dir outputs/noise/gbgad/GBGAD_RUN_ID --unicad-results-dir outputs/noise/unicad/UNICAD_RUN_ID
python experiments/plot_noise_robustness.py
```

### Ablation studies (Tables 8 and 9)

The [ablation studies](docs/ablation.md) evaluate seven model configurations and five proxy-supervision configurations. Both scripts fit the full GBGAD model and their respective variants.

```bash
python experiments/run_module_ablation.py --device cpu
python experiments/run_proxy_ablation.py --device cpu
```

Each script writes three metric tables under `outputs/module_ablation/` or `outputs/proxy_ablation/<run_id>/`. The `AVG` row covers datasets completed by every variant. Both scripts use the packaged datasets directly.

## Requirements

Use Python 3.10. Each requirements file includes the dependencies listed above it.

| Task | Installation file | Packages |
| --- | --- | --- |
| GBGAD, metric verification, and ablations | [`requirements.txt`](requirements.txt) | NumPy ≥ 1.22, SciPy ≥ 1.8, scikit-learn ≥ 1.1, PyTorch ≥ 2.0 |
| Plotting, statistical tests, and neighborhood sensitivity | [`requirements-experiments.txt`](requirements-experiments.txt) | Adds PyOD 3.3.0, pandas ≥ 1.5, and Matplotlib ≥ 3.6 |
| Paired UniCAD training | [`requirements-unicad.txt`](requirements-unicad.txt) | Adds `smm` 0.1.5. The UniCAD source is obtained separately. |

The study used Ubuntu 24.04.2 LTS, Python 3.10.20, PyTorch 2.13.0 with CUDA 13.0, an Intel Core Ultra 9 285K CPU, 62 GiB of RAM, and an NVIDIA GeForce RTX 5090 D v2 GPU. The commands above use the CPU. With a CUDA-enabled PyTorch build and a compatible GPU, replace `--device cpu` with `--device cuda` in training commands.

## Methodology

1. **Preprocessing.** GBGAD fits and scores the same samples under a transductive protocol. Within each dataset, scikit-learn’s `StandardScaler` applies feature-wise Z-score standardization to all rows of `X`. It centers every column and scales nonconstant features to unit variance. Constant columns become zero. The training procedure uses no ground-truth labels.
2. **Representation learning.** The default run pretrains the autoencoder for 20 epochs and partitions its eight-dimensional latent representations into granular balls. Each ball selects up to five neighbors by Euclidean distance between centers.
3. **Proxy supervision and training.** The proxy score combines normalized reconstruction error, within-ball relative deviation, and ball isolation with weights of 0.33, 0.335, and 0.335. Scores at or below the 15th percentile identify normal candidates. Scores at or above the 85th percentile identify anomalous candidates. Joint training of the autoencoder, graph convolutional network, and scoring network lasts 100 epochs. GBGAD updates the balls and graph every five epochs.
4. **Scoring and evaluation.** GBGAD rebuilds the graph after training. The scoring network combines each sample’s latent representation with the graph representation of its ball. AUROC and AP measure the ranking of samples. The evaluator uses ground-truth labels to maximize G-mean over distinct score thresholds.

## Citations

Peng Dai, NianZhe Wu, and Song Deng. *GBGAD: Unsupervised anomaly detection via latent-space granular-ball graph learning*. Manuscript.

Please cite the datasets and software used in your analysis.

- Han et al. (2022). [ADBench: Anomaly Detection Benchmark](https://papers.neurips.cc/paper_files/paper/2022/hash/cf93972b116ca5268827d575f2cc226b-Abstract-Datasets_and_Benchmarks.html). NeurIPS.
- Bergmann et al. (2019). [MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection](https://openaccess.thecvf.com/content_CVPR_2019/papers/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.pdf). CVPR.
- Pedregosa et al. (2011). [Scikit-learn: Machine Learning in Python](https://jmlr.org/papers/v12/pedregosa11a.html). Journal of Machine Learning Research.
- Zhao et al. (2019). [PyOD: A Python Toolbox for Scalable Outlier Detection](https://www.jmlr.org/papers/v20/19-011.html). Journal of Machine Learning Research.
- Fang et al. (2025). [Towards a Unified Framework of Clustering-based Anomaly Detection](https://proceedings.mlr.press/v267/fang25d.html). ICML.

## License and Contribution Guidelines

This repository does not specify a license for the GBGAD code. The original terms apply to each dataset and third-party implementation.

Report reproducibility issues through [GitHub Issues](https://github.com/daip615/GBGAD/issues). Include the dataset name, command, Python and package versions, device, and observed output. For proposed code changes, describe the affected experiment and provide a command that demonstrates the change.
