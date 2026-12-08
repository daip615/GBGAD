# Neighborhood-size sensitivity (RQ2)

## Scope and implementation

`experiments/run_k_sensitivity.py` is the entry point for the neighborhood-size
comparison of GBGAD, KNN, and LUNAR. It runs the three methods and evaluates
AUROC. The runner uses the project's shared GBGAD model, data loader, and
training configuration. `experiments/plot_k_sensitivity.py` draws the boxplot
from the resulting AUROC table.

The experiment varies `k` over `2 5 10 15 20 50`. KNN and LUNAR use
sample-level neighborhoods; GBGAD uses neighborhoods between granular balls.
At each structure refresh GBGAD uses `min(k, M - 1)` neighbors, where `M` is the
current number of balls. The output records both requested and effective
neighbor counts and whether this clipping occurred.

The paper selected the following 16 datasets, whose default GBGAD partitions
had at least 51 balls:

| Dataset | Included NPZ filename |
| --- | --- |
| Annthyroid | `annthyroid.npz` |
| Breastw | `breastw.npz` |
| Campaign | `campaign.npz` |
| Cardio | `cardio.npz` |
| Mammography | `mammography.npz` |
| Mnist | `mnist.npz` |
| Musk | `musk.npz` |
| PageBlocks | `PageBlocks.npz` |
| Pendigits | `pendigits.npz` |
| Pima | `Pima.npz` |
| Satellite | `satellite.npz` |
| Satimage-2 | `satimage-2.npz` |
| Shuttle | `shuttle.npz` |
| Thyroid | `thyroid.npz` |
| Vowels | `vowels.npz` |
| Waveform | `Waveform.npz` |

Inputs are feature matrices `X` and evaluation labels `y` in the NPZ files.
Ground-truth labels are used to compute AUROC and are not passed to GBGAD
training. The runner retains method-specific preprocessing: GBGAD applies its
shared trainer's `StandardScaler`; KNN applies standardization by default;
KNN and LUNAR first replace nonfinite values by column medians (or zero when
no finite column median exists). These sanitized features are then passed
to PyOD's LUNAR implementation.

## Configuration

The default experiment uses seed `42` and one run per method/dataset/`k`
combination. KNN is deterministic in this driver and is always run once.
GBGAD uses latent dimension `8`, minimum child-ball size `5`, hidden dimensions
`128 64` for the autoencoder, two graph layers with hidden dimension `32`,
and scoring-network hidden dimensions `64 32`. It uses 20 pretraining epochs,
100 joint-training epochs, and a structure-refresh interval of 5 epochs.
The reconstruction, compactness, and pseudo-label loss weights are
`1.0`, `0.2`, and `0.5`; the reconstruction weight in the proxy score is
`0.33` and the candidate-tail fraction is `0.15`.

KNN is PyOD's `KNN` with `method="largest"` and Euclidean distance. LUNAR is
PyOD's `LUNAR`, `model_type="WEIGHT"`, with 200 epochs, mixed negative
sampling, and validation fraction `0.1`. The saved experiment manifest records
PyOD `3.3.0`. Install a compatible PyOD version and retain the version written
by each new run; changing library versions can change the results. Matplotlib
is also required for plotting. See the repository README for dependency
installation.

## Run

Run these commands from the repository root using the Python environment in
which the dependencies are installed:

```bash
python experiments/run_k_sensitivity.py --device cuda
```

Use `--device cpu` when CUDA is unavailable. Data defaults to
`datasets/Classical`, and new outputs go to `outputs/k_sensitivity`, both
resolved relative to the repository location. Override them explicitly when
using another data directory or keeping runs separate:

```bash
python experiments/run_k_sensitivity.py --data datasets/Classical --output-dir outputs/k_sensitivity_new --methods KNN LUNAR GBGAD --k-values 2 5 10 15 20 50 --repeats 1 --seed 42 --device cuda
```

Check arguments and dataset discovery without training GBGAD:

```bash
python experiments/run_k_sensitivity.py --help
python experiments/run_k_sensitivity.py --methods GBGAD --device cpu --dry-run
```

For a smaller diagnostic run, select methods, existing dataset stems, and
`k` values explicitly, for example:

```bash
python experiments/run_k_sensitivity.py --methods GBGAD --datasets 4_breastw --k-values 2 5 --device cpu --output-dir outputs/k_sensitivity_check
```

Rerunning the same command with the same output directory automatically skips
successful combinations with the same experiment signature. There is no
`--resume` flag. The signature covers the selected settings, the runner and
shared GBGAD source, and the PyOD version. Use a new output directory after
changing dataset contents or other dependencies.

## Outputs and plot

| Output under `outputs/k_sensitivity` | Contents |
| --- | --- |
| `neighborhood_experiment_manifest.json` | Requested configuration, dataset names, seeds, library version, and device |
| `neighborhood_auc_runs.csv` | Per-run AUROC, status, timing, effective neighbor counts, and errors |
| `neighborhood_dataset_status.csv` | Dataset completeness across the requested method/`k` grid |
| `neighborhood_auc_dataset_mean.csv` | Per-dataset and per-`k` means with completeness flags |
| `neighborhood_auc_summary.csv` | Across-dataset AUROC summaries for complete datasets |

```bash
python experiments/plot_k_sensitivity.py
```

This reads `outputs/k_sensitivity/neighborhood_auc_dataset_mean.csv` and
writes PNG and PDF boxplots in the same directory. The default plot requires
16 complete datasets. Each method's box for a dataset summarizes its six
AUROC values across `k`; it is not a distribution over random-seed repeats.
Use `--input` and `--output` to plot another run. For an intentionally smaller
diagnostic set, pass its number with `--expected-datasets` (or `0` to disable
that check) and consult `--help` for layout options.

### Plotting the reported results

The following command redraws Fig. 4 from the three method-specific AUROC tables.

```bash
python experiments/plot_k_sensitivity.py --input reference_results/RQ2 --output outputs/k_sensitivity/reference_fig4.png
```

## Relationship to the supplied results

The reported results are in `reference_results/RQ2/`. New runs use the shared GBGAD implementation and write their results to `outputs/k_sensitivity/` by default. Each run signature includes source hashes.
