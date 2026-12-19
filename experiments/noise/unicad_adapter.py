from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import random
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

# Avoid a harmless joblib physical-core probe warning on newer Windows builds.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset





@dataclass
class UniCADResult:
    scores: np.ndarray
    fit_seconds: float
    score_seconds: float
    retained_samples: int
    retained_features: int


class ArrayDataset(Dataset):
    """Equivalent to UniCAD-main/unicad/utils.py::CustomDataset."""

    def __init__(self, data: np.ndarray) -> None:
        self.data = torch.as_tensor(data, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.data[index]


class Encoder(nn.Module):
    """Encoder architecture used by the official UniCAD implementation."""

    def __init__(self, input_size: int, hidden_size: int, latent_size: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, latent_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.relu(self.linear1(x)))


class Decoder(nn.Module):
    """Decoder architecture used by the official UniCAD implementation."""

    def __init__(self, latent_size: int, hidden_size: int, output_size: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(latent_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.relu(self.linear1(z)))


class UniCADAutoEncoder(nn.Module):
    """Pure-PyTorch equivalent of the official LitAutoEncoder."""

    def __init__(self, input_size: int, hidden_size: int, latent_size: int) -> None:
        super().__init__()
        self.encoder = Encoder(input_size, hidden_size, latent_size)
        self.decoder = Decoder(latent_size, hidden_size, input_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encoder(x)
        reconstruction = self.decoder(embedding)
        return embedding, reconstruction


def save_scores(
    output_path: Path,
    scores: np.ndarray,
    labels: np.ndarray | None,
) -> None:
    columns: list[np.ndarray] = [
        np.arange(len(scores), dtype=np.int64),
        np.asarray(scores, dtype=np.float64),
    ]
    header = "index,score"
    formats: list[str] = ["%d", "%.8f"]
    if labels is not None:
        columns.append(np.asarray(labels, dtype=np.int64))
        header += ",label"
        formats.append("%d")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        output_path,
        np.column_stack(columns),
        delimiter=",",
        fmt=formats,
        header=header,
        comments="",
    )


def normalize_binary_labels(labels: np.ndarray | None) -> np.ndarray | None:
    if labels is None:
        return None
    values = np.asarray(labels).reshape(-1)
    unique, counts = np.unique(values, return_counts=True)
    if unique.size != 2:
        raise ValueError(
            f"Expected binary labels for evaluation, found {unique.size} classes."
        )
    normal_label = unique[int(np.argmax(counts))]
    return (values != normal_label).astype(np.int64)


def sanitize_and_standardize(features: np.ndarray) -> np.ndarray:
    clean = np.asarray(features, dtype=np.float64).copy()
    if clean.ndim != 2:
        raise ValueError(f"Expected a two-dimensional feature matrix, got {clean.shape}.")
    if clean.shape[0] < 2 or clean.shape[1] < 1:
        raise ValueError("UniCAD requires at least two samples and one feature.")

    clean[~np.isfinite(clean)] = np.nan
    if np.isnan(clean).any():
        medians = np.nanmedian(clean, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        row_indices, column_indices = np.where(np.isnan(clean))
        clean[row_indices, column_indices] = medians[column_indices]

    scaled = StandardScaler().fit_transform(clean)
    return np.ascontiguousarray(scaled, dtype=np.float32)


def resolve_unicad_root(root: Path) -> Path:
    candidates = (root, root / "UniCAD-main")
    required = ("model.py", "em.py", "gof.py", "utils.py")
    for candidate in candidates:
        source_dir = candidate / "unicad"
        if all((source_dir / name).is_file() for name in required):
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not locate the official UniCAD source under {root}. "
        "Expected unicad/model.py, em.py, gof.py, and utils.py."
    )


def load_official_gof_class(unicad_root: Path):
    source_file = (unicad_root / "unicad" / "gof.py").resolve()
    module_name = "_gbgnn_official_unicad_gof"
    module = sys.modules.get(module_name)
    if module is None:
        specification = importlib.util.spec_from_file_location(module_name, source_file)
        if specification is None or specification.loader is None:
            raise ImportError(f"Unable to load official UniCAD scorer from {source_file}.")
        module = importlib.util.module_from_spec(specification)
        sys.modules[module_name] = module
        specification.loader.exec_module(module)
    if not hasattr(module, "GOFScorer"):
        raise ImportError(f"{source_file} does not define GOFScorer.")
    return module.GOFScorer


def load_smm_class(unicad_root: Path):
    """Load the exact `smm` dependency declared by UniCAD's install script."""

    vendor_roots = sorted((unicad_root / "vendor").glob("smm-*/src"))
    for vendor_root in reversed(vendor_roots):
        source_text = str(vendor_root.resolve())
        if source_text not in sys.path:
            sys.path.insert(0, source_text)

    # NumPy 2 removed this alias, while smm==0.1.5 still references it.
    if not hasattr(np, "infty"):
        np.infty = np.inf  # type: ignore[attr-defined]

    try:
        module = importlib.import_module("smm")
    except ImportError as exc:
        raise ImportError(
            "UniCAD requires the t-Student mixture package `smm==0.1.5`. "
            "Run `python -m pip install -r requirements.txt` from the project root, or place its source under "
            f"{unicad_root / 'vendor'}."
        ) from exc
    if not hasattr(module, "SMM"):
        raise ImportError(
            "The imported `smm` package is not the t-Student mixture package "
            "required by UniCAD because it does not expose SMM."
        )
    return module.SMM


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def pretrain_autoencoder(
    model: UniCADAutoEncoder,
    features: np.ndarray,
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> None:
    if epochs == 0:
        return

    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        ArrayDataset(features),
        batch_size=min(batch_size, len(features)),
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = StepLR(optimizer, step_size=100, gamma=0.1)
    model.train()
    for _ in range(epochs):
        for batch in loader:
            batch = batch.to(device)
            _, reconstruction = model(batch)
            loss = F.mse_loss(reconstruction, batch, reduction="sum")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()


def fit_student_mixture(
    smm_class,
    model: UniCADAutoEncoder,
    features: torch.Tensor,
    *,
    components: int,
    max_iterations: int,
    tolerance: float,
    seed: int,
):
    model.eval()
    with torch.no_grad():
        embeddings = model.encoder(features).detach().cpu().numpy()
    mixture = smm_class(
        n_components=components,
        covariance_type="diag",
        n_iter=max_iterations,
        tol=tolerance,
        random_state=seed,
        params="wmc",
        init_params="wmcd",
    )
    # UniCAD's em.py suppresses warnings globally. Keep the suppression local so
    # unrelated warnings from the batch exporter remain visible.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mixture.fit(embeddings)
    return mixture


def mixture_tensors(mixture, device: torch.device) -> tuple[torch.Tensor, ...]:
    means = torch.as_tensor(mixture.means_, dtype=torch.float32, device=device)
    weights = torch.as_tensor(mixture.weights_, dtype=torch.float32, device=device)
    covariances = torch.as_tensor(mixture.covars_, dtype=torch.float32, device=device)
    if not torch.isfinite(means).all():
        raise FloatingPointError("UniCAD SMM produced non-finite cluster prototypes.")
    if not torch.isfinite(weights).all() or not torch.isfinite(covariances).all():
        raise FloatingPointError("UniCAD SMM produced non-finite mixture parameters.")
    return means, weights, covariances


def mahalanobis_distance_diag(
    embeddings: torch.Tensor,
    means: torch.Tensor,
    covariances: torch.Tensor,
) -> torch.Tensor:
    result = torch.empty(
        (embeddings.shape[0], means.shape[0]),
        dtype=embeddings.dtype,
        device=embeddings.device,
    )
    for component in range(means.shape[0]):
        centered = embeddings - means[component]
        result[:, component] = (
            centered * (1.0 / covariances[component]) * centered
        ).sum(dim=1)
    return result


def update_representation_network(
    model: UniCADAutoEncoder,
    features: torch.Tensor,
    mixture,
    *,
    device: torch.device,
    steps: int,
    learning_rate: float,
) -> None:
    means, weights, covariances = mixture_tensors(mixture, device)
    covariance_values = torch.as_tensor(
        np.asarray(mixture.covars_, dtype=np.float64),
        dtype=torch.float64,
        device=device,
    )
    if torch.any(covariance_values <= 0.0):
        raise FloatingPointError(
            "UniCAD SMM produced a non-positive diagonal covariance."
        )
    # This is algebraically equivalent to the official force likelihood, but
    # avoids forming prod(covariances) directly.  In a 128-dimensional latent
    # space that product can underflow to zero even when every covariance is
    # finite and strictly positive.
    log_determinant = torch.log(covariance_values).sum(dim=1)
    log_weights = torch.log(weights.to(torch.float64))
    log_pi = torch.log(torch.tensor(torch.pi, dtype=torch.float64, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for _ in range(steps):
        model.train()
        embeddings, reconstruction = model(features)
        reconstruction_loss = F.mse_loss(
            reconstruction,
            features,
            reduction="sum",
        )
        distances = mahalanobis_distance_diag(embeddings, means, covariances)
        log_forces = (
            log_weights.unsqueeze(0)
            - log_pi
            - 0.5 * log_determinant.unsqueeze(0)
            - torch.log1p(distances.to(torch.float64))
        )
        log_likelihood = torch.logsumexp(log_forces, dim=1)
        likelihood_loss = -log_likelihood.sum()
        loss = reconstruction_loss + likelihood_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(
                "UniCAD joint objective became non-finite during representation updating."
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


def official_gof_scores(
    gof_class,
    embeddings: torch.Tensor,
    means: torch.Tensor,
    *,
    device: torch.device,
    score_type: str,
) -> np.ndarray:
    scorer = gof_class(device=str(device))
    scores = scorer.get_score(
        embeddings,
        means,
        score_type=score_type,
    )
    return np.asarray(scores, dtype=np.float64).reshape(-1)


def fit_unicad_scores(
    features: np.ndarray,
    *,
    unicad_root: Path,
    device_name: str,
    seed: int,
    components: int,
    outlier_ratio: float,
    hidden_dim: int,
    latent_dim: int,
    pretrain_epochs: int,
    pretrain_learning_rate: float,
    batch_size: int,
    training_iterations: int,
    network_steps: int,
    joint_learning_rate: float,
    smm_max_iterations: int,
    smm_tolerance: float,
    score_type: str,
) -> UniCADResult:
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    clean = sanitize_and_standardize(features)
    if clean.shape[0] < components:
        raise ValueError(
            f"UniCAD requires at least K={components} samples, got {clean.shape[0]}."
        )
    smm_class = load_smm_class(unicad_root)
    gof_class = load_official_gof_class(unicad_root)

    set_seed(seed)
    model = UniCADAutoEncoder(
        input_size=clean.shape[1],
        hidden_size=hidden_dim,
        latent_size=latent_dim,
    ).to(device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fit_start = time.perf_counter()
    pretrain_autoencoder(
        model,
        clean,
        device=device,
        epochs=pretrain_epochs,
        batch_size=batch_size,
        learning_rate=pretrain_learning_rate,
        seed=seed,
    )

    all_features = torch.as_tensor(clean, dtype=torch.float32, device=device)
    mixture = fit_student_mixture(
        smm_class,
        model,
        all_features,
        components=components,
        max_iterations=smm_max_iterations,
        tolerance=smm_tolerance,
        seed=seed,
    )
    retained_samples = clean.shape[0]

    for _ in range(training_iterations):
        model.eval()
        means, _, _ = mixture_tensors(mixture, device)
        with torch.no_grad():
            embeddings = model.encoder(all_features)
            current_scores = official_gof_scores(
                gof_class,
                embeddings,
                means,
                device=device,
                score_type=score_type,
            )
        threshold = float(np.percentile(current_scores, 100.0 * (1.0 - outlier_ratio)))
        retained_mask = np.asarray(current_scores <= threshold, dtype=bool)
        retained_samples = int(retained_mask.sum())
        if retained_samples < components:
            raise ValueError(
                f"Only {retained_samples} samples remain after anomaly exclusion, "
                f"fewer than K={components}."
            )
        mask_tensor = torch.as_tensor(retained_mask, dtype=torch.bool, device=device)
        retained_features = all_features[mask_tensor]
        update_representation_network(
            model,
            retained_features,
            mixture,
            device=device,
            steps=network_steps,
            learning_rate=joint_learning_rate,
        )
        mixture = fit_student_mixture(
            smm_class,
            model,
            retained_features,
            components=components,
            max_iterations=smm_max_iterations,
            tolerance=smm_tolerance,
            seed=seed,
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fit_seconds = time.perf_counter() - fit_start

    # The official predict_score method moves both representations and
    # prototypes to CPU before applying the vector GOF scorer.
    score_start = time.perf_counter()
    model.eval()
    with torch.no_grad():
        embeddings_cpu = model.encoder(all_features).detach().cpu()
    means_cpu = torch.as_tensor(mixture.means_, dtype=torch.float32, device="cpu")
    final_scores = official_gof_scores(
        gof_class,
        embeddings_cpu,
        means_cpu,
        device=torch.device("cpu"),
        score_type=score_type,
    )
    score_seconds = time.perf_counter() - score_start

    if final_scores.shape[0] != clean.shape[0]:
        raise ValueError(
            f"UniCAD returned {final_scores.shape[0]} scores for N={clean.shape[0]}."
        )
    if not np.isfinite(final_scores).all():
        raise FloatingPointError("UniCAD produced non-finite anomaly scores.")
    return UniCADResult(
        scores=final_scores,
        fit_seconds=fit_seconds,
        score_seconds=score_seconds,
        retained_samples=retained_samples,
        retained_features=clean.shape[1],
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export UniCAD anomaly scores using the supplied official implementation "
            "and the project's full-data unlabeled benchmark protocol."
        )
    )
    parser.add_argument("--data", type=Path, default=Path("datasets") / "Classical")
    parser.add_argument(
        "--unicad-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "UniCAD-main",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("roc_scores") / "UniCAD",
    )
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clusters", type=int, default=10)
    parser.add_argument("--outlier-ratio", type=float, default=0.01)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--pretrain-epochs", type=int, default=200)
    parser.add_argument("--pretrain-learning-rate", type=float, default=3e-3)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--training-iterations", type=int, default=3)
    parser.add_argument("--network-steps", type=int, default=100)
    parser.add_argument("--joint-learning-rate", type=float, default=3e-4)
    parser.add_argument("--smm-max-iterations", type=int, default=100)
    parser.add_argument("--smm-tolerance", type=float, default=1e-3)
    parser.add_argument("--score-type", choices=("vector", "scalar"), default="vector")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if args.clusters < 1:
        raise ValueError("--clusters must be at least 1.")
    if not 0.0 <= args.outlier_ratio < 1.0:
        raise ValueError("--outlier-ratio must lie in [0, 1).")
    if args.hidden_dim < 1 or args.latent_dim < 1:
        raise ValueError("--hidden-dim and --latent-dim must be positive.")
    if args.pretrain_epochs < 0 or args.training_iterations < 0:
        raise ValueError("Epoch and iteration counts cannot be negative.")
    if args.network_steps < 1 or args.smm_max_iterations < 1:
        raise ValueError("--network-steps and --smm-max-iterations must be positive.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    if args.pretrain_learning_rate <= 0 or args.joint_learning_rate <= 0:
        raise ValueError("Learning rates must be positive.")
    if args.smm_tolerance <= 0:
        raise ValueError("--smm-tolerance must be positive.")
