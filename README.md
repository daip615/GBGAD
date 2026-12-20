# GBGAD: Unsupervised anomaly detection via latent-space granular-ball graph learning

Peng Dai, NianZhe Wu, and Song Deng

## Description

GBGAD is an unsupervised anomaly detection method that represents local regions as granular balls in an autoencoder’s latent space. A graph of neighboring balls supplies regional context for individual samples. Within-ball deviation and ball isolation complement reconstruction error in the proxy supervision used to train the scoring network.

This repository provides the code, datasets, and results for anomaly detection performance (RQ1), sensitivity to neighborhood size (RQ2), robustness to attribute noise (RQ3), and ablation studies of model components and proxy supervision.

## Dataset Information

[`datasets/Classical/`](datasets/Classical/) contains 28 NPZ files from [ADBench](https://github.com/Minqi824/ADBench). These cover 24 conventional anomaly detection datasets and four MVTec AD categories (bottle, hazelnut, leather, and tile). The four image categories use precomputed 512-dimensional feature vectors.

Each file contains a feature matrix `X` with one row per sample and a label vector `y` with `0` for normal samples and `1` for anomalies. The [dataset inventory](docs/datasets.csv) lists the sample, feature, and anomaly counts and SHA-256 checksums.

## Code Information

- [`gbgad/`](gbgad/) implements granular-ball construction, graph learning, training, and anomaly scoring.
- [`experiment_data.py`](experiment_data.py) loads the feature matrix and evaluation labels.
- [`export_gbgad_scores.py`](export_gbgad_scores.py) trains GBGAD and exports sample scores. [`evaluate_gmean.py`](evaluate_gmean.py) computes maximum G-mean.
- [`experiments/`](experiments/) contains the auxiliary experiment and plotting scripts.
- [`Classical_roc_scores/`](Classical_roc_scores/) contains the sample scores used for Figure 2. [`reference_results/`](reference_results/) contains the tables used for Figures 3–5 and the results of both ablation studies.

## Usage Instructions

Run all commands from the repository root in a Python 3.10 environment. Install the dependencies once.

```bash
python -m pip install -r requirements.txt
```

The training commands use the CPU. For a compatible GPU and a CUDA-enabled PyTorch build, replace `--device cpu` with `--device cuda`.

### RQ1. Anomaly Detection Performance

Train GBGAD on all 28 datasets and evaluate the exported scores.

```bash
python export_gbgad_scores.py --data datasets/Classical --output-dir outputs/GBGAD --device cpu --seed 42 --fail-fast
python evaluate_gmean.py --datasets-dir datasets/Classical --method GBGAD=outputs/GBGAD --output-dir outputs/gmean
```

The first command writes the area under the receiver operating characteristic curve (AUROC) and average precision (AP) to `outputs/GBGAD/gbgad_summary.csv`. The second writes the maximum geometric mean of sensitivity and specificity (G-mean) to `outputs/gmean/gmean_matrix.csv`.

Generate the ROC curves in Figure 2 and the critical-difference diagrams in Figure 3 from the supplied sample scores and RQ1 metric tables.

```bash
python plot_roc.py --gbgad-scores-dir Classical_roc_scores/GBGAD --baseline-scores-dir Classical_roc_scores
python friedman_significance_analysis.py
```

The figures and statistical reports are saved in `outputs/roc/` and `outputs/statistical_tests/`.

### RQ2. Sensitivity to Neighborhood Size

Run the [neighborhood sensitivity experiment](docs/k_sensitivity.md) on 16 datasets at `k = 2, 5, 10, 15, 20, 50`. The plotting script reads `outputs/k_sensitivity/neighborhood_auc_dataset_mean.csv` from the completed run.

```bash
python experiments/run_k_sensitivity.py --device cpu
python experiments/plot_k_sensitivity.py
```

Reproduce Figure 4 from the supplied RQ2 tables.

```bash
python experiments/plot_k_sensitivity.py --input reference_results/RQ2 --output outputs/k_sensitivity/reference_fig4.png
```

### RQ3. Robustness to Attribute Noise

Obtain the [UniCAD source](https://github.com/BabelTower/UniCAD) once. Run GBGAD at all 11 noise levels using the [attribute noise protocol](docs/noise.md). Keep the same Python environment for both methods.

```bash
git clone https://github.com/BabelTower/UniCAD.git external/UniCAD
python experiments/run_noise.py gbgad --device cpu
```

After the GBGAD run finishes, replace `GBGAD_RUN_ID` with the last folder name in its printed output path.

```bash
python experiments/run_noise.py unicad --unicad-root external/UniCAD --gbgad-reference-dir outputs/noise/gbgad/GBGAD_RUN_ID --device cpu
```

Replace `UNICAD_RUN_ID` with the corresponding UniCAD folder name and reuse the same `GBGAD_RUN_ID`. Generate the two AUROC tables in `outputs/noise/tables/` and plot the resulting curves.

```bash
python experiments/run_noise.py tables --gbgad-reference-dir outputs/noise/gbgad/GBGAD_RUN_ID --unicad-results-dir outputs/noise/unicad/UNICAD_RUN_ID
python experiments/plot_noise_robustness.py
```

Reproduce Figure 5 from the supplied RQ3 tables.

```bash
python experiments/plot_noise_robustness.py --gbgad-input reference_results/RQ3/GBGAD_AUROC.csv --unicad-input reference_results/RQ3/UniCAD_AUROC.csv --output outputs/noise/reference_fig5.png
```

### Ablation Studies

Both [ablation studies](docs/ablation.md) use all 28 datasets in `datasets/Classical/` and include the full GBGAD model. Each command produces three CSV tables for AUROC, AP, and maximum G-mean. The `AVG` row averages each metric over datasets with valid results for every configuration in that study.

#### Model-Structure Ablation

Evaluate seven combinations of the autoencoder, granular-ball modeling, and graph convolution.

```bash
python experiments/run_module_ablation.py --device cpu --seed 42
```

The script saves the `Model-Structure-*.csv` tables in `outputs/module_ablation/`.

#### Proxy-Supervision Ablation

Evaluate GBGAD alongside three variants that omit one or both structural terms from proxy supervision and a fourth that uses the proxy score directly for anomaly detection.

```bash
python experiments/run_proxy_ablation.py --device cpu --seed 42
```

The script saves the `Proxy-Supervision-*.csv` tables in a run-specific subdirectory of `outputs/proxy_ablation/` and prints its path at startup.

## Requirements

The shared [`requirements.txt`](requirements.txt) specifies NumPy, SciPy, scikit-learn, PyTorch, PyOD, pandas, Matplotlib, and `smm`. Training UniCAD for RQ3 also requires its source code in `external/UniCAD/`.

The study used Ubuntu 24.04.2 LTS, Python 3.10.20, PyTorch 2.13.0 with CUDA 13.0, an Intel Core Ultra 9 285K CPU, 62 GiB of RAM, and an NVIDIA GeForce RTX 5090 D v2 GPU.

## Methodology

GBGAD uses a transductive protocol. It fits and scores the same samples within each dataset. Scikit-learn’s `StandardScaler` performs feature-wise Z-score standardization across all samples. Labels are used only for evaluation.

With the default seed of 42, GBGAD pretrains the autoencoder for 20 epochs and jointly trains the autoencoder, graph convolutional network, and scoring network for 100 epochs. It updates the granular balls and graph every five epochs and rebuilds them after training for final scoring.

In RQ3, the script randomly selects 10% of the features in each dataset, rounding the count up. The fraction of affected samples ranges from 0 to 0.50 in steps of 0.05. Values are replaced with uniform draws from each selected feature’s observed range before standardization.

## Citations

Peng Dai, NianZhe Wu, and Song Deng. *GBGAD: Unsupervised anomaly detection via latent-space granular-ball graph learning*. Manuscript.

- Han et al. (2022). [ADBench: Anomaly Detection Benchmark](https://papers.neurips.cc/paper_files/paper/2022/hash/cf93972b116ca5268827d575f2cc226b-Abstract-Datasets_and_Benchmarks.html). NeurIPS.
- Bergmann et al. (2019). [MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection](https://openaccess.thecvf.com/content_CVPR_2019/papers/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.pdf). CVPR.
- Pedregosa et al. (2011). [Scikit-learn: Machine Learning in Python](https://jmlr.org/papers/v12/pedregosa11a.html). Journal of Machine Learning Research.
- Zhao et al. (2019). [PyOD: A Python Toolbox for Scalable Outlier Detection](https://www.jmlr.org/papers/v20/19-011.html). Journal of Machine Learning Research.
- Fang et al. (2025). [Towards a Unified Framework of Clustering-based Anomaly Detection](https://proceedings.mlr.press/v267/fang25d.html). ICML.

## License & Contribution Guidelines

The repository does not specify a software license for GBGAD. The original terms apply to the datasets and third-party implementations.

Use [GitHub Issues](https://github.com/daip615/GBGAD/issues) to report reproducibility issues or suggest changes. Include the dataset name, command, package versions, device, and relevant output.
