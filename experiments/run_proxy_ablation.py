"""Unified five-variant proxy-supervision ablation.

Outputs three dataset-by-model metric CSVs in the author's supplied format.
All five models are fitted, including the original main-experiment GBGAD trainer.
An AVG row is appended to each metric matrix; no separate average table is written.
The reconstruction-only and direct-proxy implementations are retained from the
existing three-method script. The two single-term deletion teachers are newly
implemented from the saved remove-and-renormalize configuration, not recovered
historical source files. Core graph geometry and training losses are inherited.
"""
from __future__ import annotations

import argparse
import csv
import gc
import io
import sys
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import export_gbgad_scores as full_exporter
from gbgad.balls import GranularBall, build_granular_balls, center_distances_and_neighbors
from gbgad.losses import reconstruction_loss
from gbgad.model import AutoEncoder
from gbgad.trainer import GBGADConfig, GBGADTrainer, TrainResult

METRICS = ("auc", "ap", "g_mean")
FIELDS = ("dataset", "method", *METRICS)


# The controls share the main model's ball geometry.
class ReconstructionOnlyTeacherTrainer(GBGADTrainer):
    def _teacher_scores(self, reconstruction_errors, normalized_offsets, sample_isolation):
        return self._minmax_normalize(reconstruction_errors)


def validate_scores(scores, sample_count: int) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(scores) != sample_count:
        raise ValueError(f"Expected {sample_count} scores; received {len(scores)}.")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite anomaly scores.")
    if np.any(scores < 0.0) or np.any(scores > 1.0):
        raise ValueError("Anomaly scores must lie in [0, 1].")
    return scores


@dataclass
class NoGraphTiConfig:
    latent_dim: int = GBGADConfig.latent_dim
    ae_hidden_dims: tuple[int, ...] = GBGADConfig.ae_hidden_dims
    dropout: float = GBGADConfig.dropout
    learning_rate: float = GBGADConfig.learning_rate
    weight_decay: float = GBGADConfig.weight_decay
    pretrain_epochs: int = GBGADConfig.pretrain_epochs
    epochs: int = GBGADConfig.epochs
    graph_k: int = GBGADConfig.graph_k
    min_ball_size: int = GBGADConfig.min_ball_size
    offset_epsilon: float = GBGADConfig.offset_epsilon
    device: str = GBGADConfig.device
    random_state: int = GBGADConfig.random_state


def minmax_normalize(values: torch.Tensor) -> torch.Tensor:
    return (values - values.min()) / (values.max() - values.min() + 1e-8)


def proxy_components(
    latent: torch.Tensor,
    reconstruction_errors: torch.Tensor,
    balls: list[GranularBall],
    *,
    graph_k: int,
    offset_epsilon: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute GBGAD's geometric evidence without node features or adjacency."""
    centers = torch.stack([ball.center for ball in balls])
    radii = latent.new_tensor([ball.radius for ball in balls])
    isolation = latent.new_zeros(len(balls))
    if len(balls) > 1:
        distances, neighbors = center_distances_and_neighbors(centers, graph_k)
        for index, nearest in enumerate(neighbors):
            isolation[index] = distances[index, nearest].mean()

    assignments = torch.empty(len(latent), dtype=torch.long, device=latent.device)
    offsets = torch.empty(len(latent), dtype=latent.dtype, device=latent.device)
    sample_isolation = torch.empty_like(offsets)
    for ball in balls:
        indices = ball.sample_indices
        assignments[indices] = ball.index
        offsets[indices] = torch.norm(latent[indices] - centers[ball.index], dim=1) / (
            ball.radius + offset_epsilon
        )
        sample_isolation[indices] = isolation[ball.index]

    return assignments, {
        "reconstruction_error": reconstruction_errors,
        "within_ball_offset": offsets,
        "ball_isolation": sample_isolation,
        "rec_term": minmax_normalize(reconstruction_errors),
        "offset_term": minmax_normalize(offsets),
        "isolation_term": minmax_normalize(sample_isolation),
    }


class NoGraphTiTrainer:
    def __init__(self, config: NoGraphTiConfig):
        validate_no_graph_config(config)
        self.config = config
        self.device = torch.device(config.device)
        self.scaler = StandardScaler()
        self.model: AutoEncoder | None = None
        self.components: dict[str, np.ndarray] = {}
        torch.manual_seed(config.random_state)
        np.random.seed(config.random_state)

    def fit(self, x: np.ndarray) -> TrainResult:
        x = np.asarray(x)
        if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
            raise ValueError("Features must be a finite, non-empty two-dimensional matrix.")
        self.components = {}
        inputs = torch.from_numpy(self.scaler.fit_transform(x).astype(np.float32)).to(self.device)
        self.model = AutoEncoder(
            input_dim=inputs.shape[1], latent_dim=self.config.latent_dim,
            hidden_dims=list(self.config.ae_hidden_dims), dropout=self.config.dropout,
        ).to(self.device)
        history: list[dict[str, float]] = []
        for epoch_count in (self.config.pretrain_epochs, self.config.epochs):
            optimizer = torch.optim.Adam(
                self.model.parameters(), lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
            for _ in range(epoch_count):
                self.model.train()
                optimizer.zero_grad()
                _, reconstruction = self.model(inputs)
                loss = reconstruction_loss(inputs, reconstruction)
                if not torch.isfinite(loss):
                    raise ValueError("AE reconstruction loss became non-finite.")
                loss.backward()
                optimizer.step()
                history.append({
                    "epoch": float(len(history) + 1),
                    "loss": float(loss.item()), "recon": float(loss.item()),
                })

        self.model.eval()
        with torch.no_grad():
            latent, reconstruction = self.model(inputs)
            errors = torch.norm(inputs - reconstruction, dim=1).pow(2)
            balls = build_granular_balls(latent, min_ball_size=self.config.min_ball_size)
            assignments, components = proxy_components(
                latent, errors, balls, graph_k=self.config.graph_k,
                offset_epsilon=self.config.offset_epsilon,
            )
            scores = (0.33 * components["rec_term"] + 0.335 * components["offset_term"]
                      + 0.335 * components["isolation_term"])
        if not torch.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
            raise ValueError("Proxy anomaly scores must be finite and in [0, 1].")
        self.components = {name: values.cpu().numpy().copy() for name, values in components.items()}
        return TrainResult(
            scores=scores.cpu().numpy(), latent=latent.cpu().numpy(),
            ball_assignments=assignments.cpu().numpy(), balls=balls, history=history,
        )

    def fit_predict(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).scores


def validate_no_graph_config(config: NoGraphTiConfig) -> None:
    if config.pretrain_epochs < 0 or config.epochs < 0 or config.pretrain_epochs + config.epochs < 1:
        raise ValueError("Epoch counts must be non-negative and total at least 1.")
    if config.graph_k < 1 or config.min_ball_size < 2:
        raise ValueError("--graph-k must be at least 1; --min-ball-size must be at least 2.")
    if config.latent_dim < 1 or not config.ae_hidden_dims or min(config.ae_hidden_dims) < 1:
        raise ValueError("AE dimensions must be positive.")
    if not 0 <= config.dropout < 1:
        raise ValueError("--dropout must lie in [0, 1).")
    for name in ("learning_rate", "offset_epsilon"):
        value = getattr(config, name)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    if not np.isfinite(config.weight_decay) or config.weight_decay < 0:
        raise ValueError("--weight-decay must be finite and non-negative.")


def build_no_graph_config(args: argparse.Namespace) -> NoGraphTiConfig:
    values = {field.name: getattr(args, "seed" if field.name == "random_state" else field.name)
              for field in fields(NoGraphTiConfig)}
    values["ae_hidden_dims"] = tuple(values["ae_hidden_dims"])
    return NoGraphTiConfig(**values)


def maximum_g_mean(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, float, float, float, int, int, int, int]:
    """Compute the maximum G-mean over all distinct score thresholds.

    A sample is predicted anomalous when its score is greater than or
    equal to the returned threshold. Equal scores are evaluated as one
    threshold group so that tied samples are never split arbitrarily.
    """
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if labels.size != scores.size:
        raise ValueError("Label and score counts do not match.")
    if not np.all(np.isin(np.unique(labels), (0, 1))):
        raise ValueError("G-mean requires binary labels encoded as 0 and 1.")
    if not np.isfinite(scores).all():
        raise ValueError("Scores contain NaN or infinite values.")

    anomaly_count = int(labels.sum())
    normal_count = int(labels.size - anomaly_count)
    if anomaly_count <= 0 or normal_count <= 0:
        raise ValueError(
            "G-mean requires both normal and anomalous samples."
        )

    sample_indices = np.arange(scores.size, dtype=np.int64)
    ranking = np.lexsort((sample_indices, -scores))
    sorted_scores = scores[ranking]
    sorted_labels = labels[ranking]

    group_ends = np.flatnonzero(
        np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    )
    cumulative_tp = np.cumsum(sorted_labels, dtype=np.int64)[group_ends]
    predicted_positive = group_ends + 1
    false_positive = predicted_positive - cumulative_tp
    false_negative = anomaly_count - cumulative_tp
    true_negative = normal_count - false_positive

    true_abnormal_rate = cumulative_tp / anomaly_count
    true_normal_rate = true_negative / normal_count
    g_means = np.sqrt(true_abnormal_rate * true_normal_rate)

    # When several thresholds have the same G-mean, retain the highest
    # threshold (the first group) for deterministic, conservative output.
    best_index = int(np.flatnonzero(g_means == g_means.max())[0])
    return (
        float(g_means[best_index]),
        float(sorted_scores[group_ends[best_index]]),
        float(true_abnormal_rate[best_index]),
        float(true_normal_rate[best_index]),
        int(cumulative_tp[best_index]),
        int(true_negative[best_index]),
        int(false_positive[best_index]),
        int(false_negative[best_index]),
    )




import hashlib
import inspect
import json
import os
import platform
import re
from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import version

METHODS = ('GBGAD-e_tilde', 'GBGAD-w/o-delta', 'GBGAD-w/o-eta', 'GBGAD-t_i', 'GBGAD')
METRIC_FILES = {'auc': 'Proxy-Supervision-AUROC.csv', 'ap': 'Proxy-Supervision-AP.csv',
                'g_mean': 'Proxy-Supervision-G_mean.csv'}
RUN_FIELDS = ('dataset', 'method', 'auc', 'ap', 'g_mean', 'status', 'source', 'error')


class NoOffsetTeacherTrainer(GBGADTrainer):
    """Delete only the within-ball deviation term from proxy supervision."""
    def _teacher_scores(self, reconstruction_errors, normalized_offsets, sample_isolation):
        alpha = self.config.teacher_rec_weight
        beta = (1.0 - alpha) * 0.5
        return (alpha * self._minmax_normalize(reconstruction_errors)
                + beta * self._minmax_normalize(sample_isolation)) / (alpha + beta)


class NoIsolationTeacherTrainer(GBGADTrainer):
    """Delete only the ball-isolation term from proxy supervision."""
    def _teacher_scores(self, reconstruction_errors, normalized_offsets, sample_isolation):
        alpha = self.config.teacher_rec_weight
        beta = (1.0 - alpha) * 0.5
        return (alpha * self._minmax_normalize(reconstruction_errors)
                + beta * self._minmax_normalize(normalized_offsets)) / (alpha + beta)


def canonical_name(value):
    return re.sub(r'[^a-z0-9]', '', re.sub(r'^\d+_', '', Path(value).stem).lower())


def read_format(path):
    expected = ['dataset', *METHODS]
    if not path.exists():
        return {'columns': expected, 'dataset_order': []}
    result = json.loads(path.read_text(encoding='utf-8-sig'))
    if result['columns'] != expected:
        raise ValueError('The format template must use the five declared model columns.')
    return result


def parse_args(argv=None):
    parser = full_exporter.build_parser()
    parser.description = __doc__
    # This runner writes metric matrices, not the exporter's summary table.
    action = parser._option_string_actions.pop('--summary')
    parser._remove_action(action)
    for group in parser._action_groups:
        if action in group._group_actions:
            group._group_actions.remove(action)
    parser.set_defaults(data=ROOT/'datasets/Classical', output_dir=ROOT/'outputs/proxy_ablation')
    parser.add_argument('--format-template', type=Path,
                        default=ROOT/'datasets/signal_ablation_format.json')
    parser.add_argument('--dry-run', action='store_true')
    return parser.parse_args(argv)


def make_trainer(method, args):
    if method == 'GBGAD-t_i':
        return NoGraphTiTrainer(build_no_graph_config(args))
    classes = {'GBGAD-e_tilde': ReconstructionOnlyTeacherTrainer,
               'GBGAD-w/o-delta': NoOffsetTeacherTrainer,
               'GBGAD-w/o-eta': NoIsolationTeacherTrainer, 'GBGAD': full_exporter.GBGADTrainer}
    return classes[method](full_exporter.build_config(args))


def evaluate_metrics(method, labels, scores):
    scores = validate_scores(scores, len(labels))
    auc, ap = full_exporter.evaluate_if_possible(labels, scores)
    if auc is None or ap is None:
        raise ValueError('AUROC, AP and G-mean require both binary classes.')
    if method == 'GBGAD-e_tilde':
        fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
        gmean = float(np.sqrt(np.clip(tpr * (1-fpr), 0, 1)).max())
    else:
        # Retain the old full/direct-proxy exported-score convention. The newly
        # implemented single deletions use this explicitly documented rule too.
        stored_scores = np.asarray([float(f'{s:.8f}') for s in scores])
        gmean = maximum_g_mean(labels, stored_scores)[0]
    return {'auc': auc, 'ap': ap, 'g_mean': gmean}


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def save_outputs(directory, names, attempts):
    checkpoint = []
    for name in names:
        for method in METHODS:
            row = attempts.get((name, method))
            if row is not None:
                checkpoint.append(row)
    atomic_csv(directory/'_run/runs.csv', RUN_FIELDS, checkpoint)
    complete = [name for name in names
                if all(attempts.get((name, method), {}).get('status') == 'ok' for method in METHODS)]
    for metric, filename in METRIC_FILES.items():
        rows = []
        for name in names:
            row = {'dataset': name}
            for method in METHODS:
                saved = attempts.get((name, method), {})
                value = saved.get(metric)
                row[method] = f'{float(value):.9f}' if saved.get('status') == 'ok' else ''
            rows.append(row)
        average = {'dataset': 'AVG'}
        for method in METHODS:
            average[method] = (f'{float(np.mean([float(attempts[(name,method)][metric]) for name in complete])):.9f}'
                               if complete else '')
        rows.append(average)
        atomic_csv(directory/filename, ['dataset', *METHODS], rows)
    status = {'requested_dataset_count': len(names), 'average_dataset_count': len(complete),
              'average_datasets': complete, 'average_policy': 'common datasets completed by all five fitted models'}
    (directory/'_run/status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')


def restore_attempts(directory, names):
    path = directory/'_run/runs.csv'
    if not path.exists():
        return {}
    attempts = {}
    with path.open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            key = row['dataset'], row['method']
            if key in attempts or key[0] not in names or key[1] not in METHODS:
                raise ValueError('Invalid or duplicate checkpoint row.')
            if row['status'] == 'ok':
                for metric in METRICS:
                    value = float(row[metric])
                    if not np.isfinite(value) or not 0 <= value <= 1:
                        raise ValueError('Invalid checkpoint metric.')
                    row[metric] = value
            attempts[key] = row
    return attempts


@contextmanager
def output_lock(directory):
    path = directory/'_run/output.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError as exc:
        raise RuntimeError(f'Output is locked: {path}. Check that no runner is active before removing a stale lock.') from exc
    try:
        with os.fdopen(fd, 'w') as handle:
            handle.write(str(os.getpid()))
        yield
    finally:
        path.unlink()


def prepare(args):
    full_exporter.validate_args(args)
    validate_no_graph_config(build_no_graph_config(args))
    alpha = args.teacher_rec_weight
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('--teacher-rec-weight must lie in [0, 1].')
    paths = full_exporter.discover_datasets(args.data)
    if not paths:
        raise ValueError(f'No supported datasets in {args.data}.')
    template = read_format(args.format_template)
    order = {canonical_name(n): i for i,n in enumerate(template['dataset_order'])}
    display = {canonical_name(n): n for n in template['dataset_order']}
    paths.sort(key=lambda p: (order.get(canonical_name(p.name), len(order)), p.name))
    names = [display.get(canonical_name(p.name), p.stem) for p in paths]
    if len(set(map(canonical_name,names))) != len(names):
        raise ValueError('Ambiguous dataset identifiers.')
    source_paths = [Path(__file__).resolve(), ROOT/'export_gbgad_scores.py', ROOT/'experiment_data.py',
                    *sorted((ROOT/'gbgad').glob('*.py'))]
    excluded = {'data','output_dir','format_template','dry_run','fail_fast'}
    payload = {'protocol':'five_signal_ablation_v2_all_fitted_avg_row',
               'settings':{k:v for k,v in vars(args).items() if k not in excluded},
               'models':list(METHODS), 'config':asdict(full_exporter.build_config(args)),
               'datasets':[{'name':n,'sha256':file_sha(p)} for n,p in zip(names,paths)],
               'sources':{str(p.relative_to(ROOT)).replace('\\','/'):file_sha(p) for p in source_paths},
               'format':template,
               'software':{'python':platform.python_version(),'numpy':np.__version__,
                           'torch':torch.__version__,'scikit_learn':version('scikit-learn')}}
    signature = hashlib.sha256(json.dumps(payload,sort_keys=True,default=str).encode()).hexdigest()[:16]
    manifest = {'signature':signature, **payload,
                'implementation_note':'Single-deletion teacher overrides implemented from archived configuration; historical deleted source was not recovered.',
                'teacher_weights':{'without_delta':[2*alpha/(1+alpha),0,(1-alpha)/(1+alpha)],
                                   'without_eta':[2*alpha/(1+alpha),(1-alpha)/(1+alpha),0]},
                'gmean_note':'RecTeacher uses raw scores; the other newly fitted variants use 8-decimal scores. Full GBGAD uses the original main-exporter trainer and configuration, without importing historical metrics.',
                'averages':'AVG row over common complete datasets; no separate average table.',
                'full_model_policy':'fit using export_gbgad_scores.GBGADTrainer and build_config, with labels only for evaluation'}
    return paths, names, args.output_dir/signature, manifest


def main(argv=None):
    args = parse_args(argv)
    paths, names, output, manifest = prepare(args)
    print(f'Signal ablation: {len(paths)} datasets x {len(METHODS)} models | {manifest["signature"]}',flush=True)
    print(f'All five models are fitted; full GBGAD calls the main-experiment trainer. Output: {output.resolve()}',flush=True)
    if args.dry_run:
        for name,path in zip(names,paths): print(f'{name}: {path}',flush=True)
        print('Dry run only: no model training or result changes.',flush=True)
        return 0
    output.mkdir(parents=True,exist_ok=True)
    with output_lock(output):
        (output/'_run/manifest.json').write_text(json.dumps(manifest,indent=2,default=str),encoding='utf-8')
        attempts = restore_attempts(output,names)
        save_outputs(output,names,attempts)
        for name,path in zip(names,paths):
            dataset = labels = None
            for method in METHODS:
                key = name,method
                if attempts.get(key,{}).get('status')=='ok':
                    print(f'{name} | {method} | checkpoint reused',flush=True)
                    continue
                row = {'dataset':name,'method':method, 'auc':'','ap':'','g_mean':'',
                       'status':'failed','source':'fit', 'error':''}
                trainer = result = None
                print(f'{name} | {method} | starting',flush=True)
                try:
                    if dataset is None:
                        candidate=full_exporter.load_experiment_dataset(path)
                        candidate_labels,_=full_exporter.load_labels(candidate.labels)
                        if candidate_labels is None or set(np.unique(candidate_labels))!={0,1}:
                            raise ValueError('Both binary classes are required for evaluation.')
                        dataset,labels=candidate,candidate_labels
                    trainer=make_trainer(method,args)
                    kwargs={}
                    if 'phase_callback' in inspect.signature(trainer.fit).parameters:
                        kwargs['phase_callback']=lambda phase: print(f'{name} | {method} | {phase}',flush=True)
                    result=trainer.fit(dataset.features,**kwargs)
                    row.update(evaluate_metrics(method,labels,result.scores))
                    row['status']='ok'
                    print(f'{name} | {method} | AUROC={row["auc"]:.9f} AP={row["ap"]:.9f} G-mean={row["g_mean"]:.9f}',flush=True)
                except Exception as exc:
                    row['error']=f'{type(exc).__name__}: {exc}'
                    print(f'{name} | {method} | {row["error"]}',file=sys.stderr,flush=True)
                    if args.fail_fast:
                        attempts[key]=row
                        save_outputs(output,names,attempts)
                        raise
                finally:
                    attempts[key]=row
                    save_outputs(output,names,attempts)
                    del trainer,result
                    gc.collect()
                    if torch.cuda.is_available(): torch.cuda.empty_cache()
        failed=[key for key,row in attempts.items() if row['status']!='ok']
        complete = [name for name in names if all(attempts.get((name,m),{}).get('status')=='ok' for m in METHODS)]
        print(f'Saved three per-dataset matrices; AVG uses {len(complete)}/{len(names)} common complete datasets; failed conditions={len(failed)}.',flush=True)
        return 1 if failed else 0


if __name__=='__main__':
    raise SystemExit(main())
