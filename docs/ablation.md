# Ablation studies

The two training entry points are model-structure ablation and proxy-supervision ablation. Both depend on the GBGAD implementation,
dataset loader, and configuration helpers at the project root.
The scripts are therefore not independent single-file programs.

Run the commands below from the repository root. Supply the same 28 dataset files
used in the manuscript under `datasets/Classical/`, or replace that path with the
location of those files. New outputs are written under `outputs/`; the bundled
paper reference CSV files are not overwritten.

## Model-structure ablation

Source: `experiments/run_module_ablation.py`.

The three bits in a variant identifier indicate whether AE, granular-ball
modeling, and graph convolution are enabled, in that order:

| Runtime identifier | AE | Granular balls | Graph convolution |
| --- | --- | --- | --- |
| GBGAD-111 | Yes | Yes | Yes |
| GBGAD-110 | Yes | Yes | No |
| GBGAD-101 | Yes | No | Yes |
| GBGAD-100 | Yes | No | No |
| GBGAD-011 | No | Yes | Yes |
| GBGAD-010 | No | Yes | No |
| GBGAD-001 | No | No | Yes |

Graph-enabled variants without granular balls use a sample-level k-nearest-neighbor
graph. Every variant has an MLP anomaly scorer. Variant 111 calls the shared full GBGAD trainer. The remaining variants use the module-ablation trainer.

```bash
python experiments/run_module_ablation.py --device cpu --seed 42
```

Use `--device cuda` to request GPU execution. The main options are
`--pretrain-epochs`, `--epochs`, `--structure-update-interval`, `--graph-k`, and
`--min-ball-size`; run the script with `--help` for the complete list.

The training command writes all three metric tables to `outputs/module_ablation/`
by default. Use `--output-root` to choose another location.

- `Model-Structure-AUROC.csv`
- `Model-Structure-AP.csv`
- `Model-Structure-G_mean.csv`

Each table lists datasets by row and the selected variants by column. Variant 111
is labeled `GBGAD`. The final `AVG` row uses datasets with valid metrics for
every selected variant. The command also saves one sample-score CSV per dataset
and variant and writes `module_ablation_summary.csv`. AUROC and AP use the
original prediction scores. Maximum G-mean is computed with the shared evaluator
over distinct thresholds in the eight-decimal scores, using evaluation labels.

To re-evaluate maximum G-mean for previously saved scores, use the optional
`gmean` command. For example, for variant 110:

```bash
python experiments/run_module_ablation.py gmean --method GBGAD-110=outputs/module_ablation/GBGAD_110
```

Repeat `--method NAME=DIRECTORY` for additional variants to form a common
comparison matrix.

## Proxy-supervision ablation

The proxy-supervision script fits and evaluates the five model variants reported in the manuscript. The output matrices follow the manuscript's model order.

### Models and output columns

| CSV column | Experiment |
|---|---|
| `GBGAD-e_tilde` | Reconstruction-only proxy supervision; remove both structural teacher terms, retaining the complete architecture and joint training |
| `GBGAD-w/o-delta` | Remove only the within-ball relative-deviation term from the proxy teacher |
| `GBGAD-w/o-eta` | Remove only the granular-ball isolation term from the proxy teacher |
| `GBGAD-t_i` | Retained AE reconstruction-only training, followed by fixed-weight direct proxy scoring |
| `GBGAD` | Fit and score with the main-exporter `GBGADTrainer` and configuration builder at the project root |

For the two single deletions, only `_teacher_scores` is overridden. Graph geometry, node features, joint losses and learned scoring are inherited from the shared GBGAD core. Remaining original weights are renormalized: reconstruction weight `2*alpha/(1+alpha)` and retained structural weight `(1-alpha)/(1+alpha)`, where alpha defaults to 0.33. The reconstruction-only teacher is simply normalized reconstruction error.

The direct-proxy control retains the existing 20+100 epochs of AE reconstruction training and fixed weights 0.33/0.335/0.335. It does not use graph aggregation or the learned scoring network. No setting is changed to force a match to stored manuscript values.

### Files and requirements

- `experiments/run_proxy_ablation.py`: all five trainers/dispatch and output logic.
- `export_gbgad_scores.py`, `experiment_data.py`, and `gbgad/`: shared implementation files.
- `requirements.txt`: NumPy, SciPy, scikit-learn and PyTorch.

Use Python 3.10 or a compatible environment and install requirements:

```bash
python -m pip install -r requirements.txt
```

The launcher uses the shared GBGAD model and the datasets under `datasets/Classical/`. Supply another dataset directory with `--data` if required. Each input should contain features and binary evaluation labels. Labels never enter training. The experiment uses the existing transductive feature standardization and training procedures.

### Run

The default command uses the datasets in `datasets/Classical/` and prints the run directory under `outputs/proxy_ablation/`.

```bash
python experiments/run_proxy_ablation.py --device cpu --seed 42
```

```bash
# Inspect the experiment plan without training.
python experiments/run_proxy_ablation.py --data /path/to/datasets --device cpu --dry-run

# Train all five models, including the original full-GBGAD algorithm.
python experiments/run_proxy_ablation.py --data /path/to/datasets --output-dir outputs/proxy_supervision --device cpu

python experiments/run_proxy_ablation.py --help
```

`--data` can point to a directory or a single dataset. Use `--device cuda` for an available CUDA device. Complete GBGAD calls `export_gbgad_scores.GBGADTrainer` with `export_gbgad_scores.build_config(args)`, using the same algorithm and settings as the main exporter. Historical metric CSVs are not loaded. Supply only one copy of each dataset, rather than both numbered and unnumbered duplicates.

The usual model options retain the existing defaults: seed 42, latent dimension 8, k=5, minimum child-ball size 5, 20 AE pretraining epochs, 100 joint epochs, refresh interval 5 and candidate fraction 0.15. Reducing epochs is suitable only for a functionality check.

### Output format

Each signature-specific output directory contains:

1. `Proxy-Supervision-AUROC.csv`
2. `Proxy-Supervision-AP.csv`
3. `Proxy-Supervision-G_mean.csv`

All three use the same header:

```text
dataset,GBGAD-e_tilde,GBGAD-w/o-delta,GBGAD-w/o-eta,GBGAD-t_i,GBGAD
```

By default, each row is labeled with the dataset filename without its extension, and each column after `dataset` represents a model. The script uses the built-in column names and sorts datasets by filename. An optional `--format-template` JSON file can specify the dataset order and display names. Values are written to nine decimal places. **Each matrix ends with one AVG row. It uses the same common set of datasets completed by all five models. No separate average-result table is produced.** `_run/status.json` records the number and names of datasets contributing to AVG. Source files in the author's experimental-data folder are not overwritten.

`_run/manifest.json` records settings, sources, input hashes and implementation provenance. `_run/runs.csv` records per-condition metrics, status and errors. Completed conditions are reused on an identical invocation; failed ones are retried. A changed source, input or configuration creates a new signature directory. Each method initializes its own configured seed.

Outputs are checkpointed after each condition. Failed conditions retain blank matrix cells and cause a nonzero exit code. `--fail-fast` stops at the first failure while preserving completed outputs. A file lock prevents two writers from sharing one signature directory.

### Metric conventions

AUROC/AP use unrounded scores. Maximum G-mean is selected over thresholds using evaluation labels. The existing reconstruction-only control uses raw scores for G-mean; the other freshly fitted variants use eight-decimal scores, retaining the original full/direct-proxy convention and explicitly applying it to the newly implemented single deletions. Full-model metrics are calculated from the newly fitted main-experiment algorithm, using the same evaluation conventions.

The direct-proxy control computes isolation using the shared center-distance rule. Its AE training procedure and evidence weights follow the existing control.

### Citation and contributions

Cite the GBGAD manuscript by Peng Dai, NianZhe Wu and Song Deng, and the original benchmark/dataset sources. This packaging update does not assign a new software license. Report issues with the command, environment and generated manifest; changes to teacher terms, training or evaluation should be stated explicitly.
