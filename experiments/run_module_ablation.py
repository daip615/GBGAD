from __future__ import annotations

import argparse
import gc
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Callable

import numpy as np
import torch
from scipy import sparse
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torch import nn, optim

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate_gmean import atomic_write_csv, maximum_g_mean
from experiment_data import load_experiment_dataset
from gbgad import GBGADConfig, GBGADTrainer
from gbgad.balls import GranularBall, build_granular_balls, center_distances_and_neighbors
from gbgad.losses import compactness_loss, pseudo_label_loss, reconstruction_loss
from gbgad.model import AutoEncoder, build_mlp


SUPPORTED_SUFFIXES = {".csv", ".mat", ".npz"}
VARIANT_ORDER = ("111", "110", "101", "100", "011", "010", "001")
SCORE_FORMAT = "%.8f"
METRIC_FILES = {
    "roc_auc": "Model-Structure-AUROC.csv",
    "average_precision": "Model-Structure-AP.csv",
    "g_mean": "Model-Structure-G_mean.csv",
}


@dataclass(frozen=True)
class ModuleVariant:
    code: str
    use_autoencoder: bool
    use_granular_balls: bool
    use_graph: bool

    @property
    def method_name(self) -> str:
        return f"GBGAD-{self.code}"

    @property
    def scoring_vector(self) -> str:
        representation = "z_i" if self.use_autoencoder else "x_i"
        if not self.use_graph:
            return f"[{representation}]"
        graph_embedding = "h_b(i)" if self.use_granular_balls else "h_i"
        return f"[{representation},{graph_embedding}]"

    @property
    def teacher_evidence(self) -> str:
        evidence: list[str] = []
        if self.use_autoencoder:
            evidence.append("reconstruction")
        if self.use_granular_balls:
            evidence.append("within_ball_offset")
        if self.use_graph:
            evidence.append(
                "ball_isolation" if self.use_granular_balls else "sample_knn_isolation"
            )
        return "+".join(evidence)

    @property
    def graph_scope(self) -> str:
        if not self.use_graph:
            return "none"
        return "granular_ball" if self.use_granular_balls else "sample_knn"


@dataclass
class StructureState:
    balls: list[GranularBall]
    node_features: torch.Tensor | None
    normalized_adjacency: torch.Tensor | None
    assignments: torch.Tensor | None
    offsets: torch.Tensor | None
    centers: torch.Tensor | None
    sample_isolation: torch.Tensor | None
    edge_count: int


@dataclass
class ModuleAblationResult:
    scores: np.ndarray
    assignments: np.ndarray
    ball_count: int
    graph_node_count: int
    graph_edge_count: int | None
    history: list[dict[str, float]]


def parse_variant(code: str) -> ModuleVariant:
    if code not in VARIANT_ORDER:
        raise ValueError(
            f"Unsupported module code {code!r}; choose from {', '.join(VARIANT_ORDER)}."
        )
    return ModuleVariant(
        code=code,
        use_autoencoder=code[0] == "1",
        use_granular_balls=code[1] == "1",
        use_graph=code[2] == "1",
    )


def discover_datasets(data_path: Path) -> list[Path]:
    if data_path.is_file():
        if data_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(f"Unsupported dataset file: {data_path}")
        return [data_path]
    if not data_path.is_dir():
        raise FileNotFoundError(f"Dataset path does not exist: {data_path}")
    return sorted(
        path
        for path in data_path.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def preprocess_features(features: np.ndarray) -> np.ndarray:
    clean = np.asarray(features, dtype=np.float64).copy()
    clean[~np.isfinite(clean)] = np.nan
    if np.isnan(clean).any():
        medians = np.nanmedian(clean, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        row_indices, column_indices = np.where(np.isnan(clean))
        clean[row_indices, column_indices] = medians[column_indices]
    return np.asarray(StandardScaler().fit_transform(clean), dtype=np.float32)


def minmax_normalize(values: torch.Tensor) -> torch.Tensor:
    minimum = values.min()
    maximum = values.max()
    return (values - minimum) / (maximum - minimum + 1e-8)


def normalize_sparse_adjacency(adjacency: sparse.spmatrix, device: torch.device) -> torch.Tensor:
    csr = adjacency.tocsr().astype(np.float32)
    degree = np.asarray(csr.sum(axis=1), dtype=np.float64).reshape(-1)
    inverse_sqrt = np.power(np.maximum(degree, 1e-12), -0.5)
    degree_matrix = sparse.diags(inverse_sqrt)
    normalized = (degree_matrix @ csr @ degree_matrix).tocoo()
    indices = torch.from_numpy(
        np.vstack((normalized.row, normalized.col)).astype(np.int64)
    ).to(device)
    values = torch.from_numpy(normalized.data.astype(np.float32)).to(device)
    return torch.sparse_coo_tensor(
        indices,
        values,
        size=normalized.shape,
        device=device,
    ).coalesce()


class SparseGraphConv(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(self, features: torch.Tensor, normalized_adjacency: torch.Tensor) -> torch.Tensor:
        propagated = torch.sparse.mm(normalized_adjacency, features)
        return self.activation(self.linear(self.dropout(propagated)))


class ModuleAblationModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        variant: ModuleVariant,
        latent_dim: int,
        ae_hidden_dims: list[int],
        gnn_hidden_dim: int,
        gnn_layers: int,
        scorer_hidden_dims: list[int],
        dropout: float,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.representation_dim = latent_dim if variant.use_autoencoder else input_dim
        self.autoencoder: AutoEncoder | None = None
        if variant.use_autoencoder:
            self.autoencoder = AutoEncoder(
                input_dim=input_dim,
                latent_dim=latent_dim,
                hidden_dims=ae_hidden_dims,
                dropout=dropout,
            )

        self.gnn_layers = nn.ModuleList()
        if variant.use_graph:
            graph_input_dim = self.representation_dim
            if variant.use_granular_balls:
                graph_input_dim += 5
            current_dim = graph_input_dim
            for _ in range(gnn_layers):
                self.gnn_layers.append(
                    SparseGraphConv(current_dim, gnn_hidden_dim, dropout)
                )
                current_dim = gnn_hidden_dim

        scorer_input_dim = self.representation_dim
        if variant.use_graph:
            scorer_input_dim += gnn_hidden_dim
        self.scorer = build_mlp(
            scorer_input_dim,
            scorer_hidden_dims,
            1,
            dropout=dropout,
        )

    def represent(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.autoencoder is None:
            return inputs, None
        latent, reconstruction = self.autoencoder(inputs)
        return latent, reconstruction

    def graph_encode(
        self,
        node_features: torch.Tensor,
        normalized_adjacency: torch.Tensor,
    ) -> torch.Tensor:
        embeddings = node_features
        for layer in self.gnn_layers:
            embeddings = layer(embeddings, normalized_adjacency)
        return embeddings

    def score(
        self,
        representation: torch.Tensor,
        structure: StructureState,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scorer_inputs = [representation]
        if self.variant.use_graph:
            if structure.node_features is None or structure.normalized_adjacency is None:
                raise RuntimeError("Graph inputs are unavailable for a graph-enabled variant.")
            graph_embeddings = self.graph_encode(
                structure.node_features,
                structure.normalized_adjacency,
            )
            if self.variant.use_granular_balls:
                if structure.assignments is None:
                    raise RuntimeError("Ball assignments are unavailable.")
                graph_embeddings = graph_embeddings[structure.assignments]
            scorer_inputs.append(graph_embeddings)
        logits = self.scorer(torch.cat(scorer_inputs, dim=1)).squeeze(1)
        return logits, torch.sigmoid(logits)


class ModuleAblationTrainer:
    def __init__(
        self,
        variant: ModuleVariant,
        args: argparse.Namespace,
    ) -> None:
        self.variant = variant
        self.args = args
        self.device = torch.device(args.device)
        self.model: ModuleAblationModel | None = None

    @staticmethod
    def reconstruction_errors(
        inputs: torch.Tensor,
        reconstructions: torch.Tensor | None,
    ) -> torch.Tensor:
        if reconstructions is None:
            return torch.zeros(inputs.shape[0], dtype=inputs.dtype, device=inputs.device)
        return torch.norm(inputs - reconstructions, dim=1).pow(2)

    def pretrain_autoencoder(self, inputs: torch.Tensor) -> None:
        if self.model is None or self.model.autoencoder is None:
            return
        optimizer = optim.Adam(
            self.model.autoencoder.parameters(),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay,
        )
        for _ in range(self.args.pretrain_epochs):
            self.model.train()
            optimizer.zero_grad()
            _, reconstruction = self.model.autoencoder(inputs)
            loss = reconstruction_loss(inputs, reconstruction)
            loss.backward()
            optimizer.step()

    def build_ball_structure(
        self,
        representation: torch.Tensor,
        reconstruction_errors: torch.Tensor,
    ) -> StructureState:
        balls = build_granular_balls(
            representation.detach(),
            min_ball_size=self.args.min_ball_size,
        )
        if not balls:
            raise RuntimeError("Granular-ball construction returned no balls.")

        centers = torch.stack([ball.center for ball in balls], dim=0)
        radii = torch.tensor(
            [ball.radius for ball in balls],
            device=self.device,
            dtype=representation.dtype,
        )
        sizes = torch.tensor(
            [len(ball.sample_indices) for ball in balls],
            device=self.device,
            dtype=representation.dtype,
        )
        dispersions = torch.tensor(
            [ball.compactness for ball in balls],
            device=self.device,
            dtype=representation.dtype,
        )

        assignments = torch.empty(
            representation.shape[0],
            dtype=torch.long,
            device=self.device,
        )
        offsets = torch.empty(
            representation.shape[0],
            dtype=representation.dtype,
            device=self.device,
        )
        for ball in balls:
            assignments[ball.sample_indices] = ball.index
            distances = torch.norm(
                representation[ball.sample_indices] - centers[ball.index],
                dim=1,
            )
            offsets[ball.sample_indices] = distances / (
                ball.radius + self.args.offset_epsilon
            )

        if not self.variant.use_graph:
            return StructureState(
                balls=balls,
                node_features=None,
                normalized_adjacency=None,
                assignments=assignments,
                offsets=offsets,
                centers=centers,
                sample_isolation=None,
                edge_count=0,
            )

        ball_count = len(balls)
        adjacency = torch.eye(
            ball_count,
            device=self.device,
            dtype=representation.dtype,
        )
        isolation = torch.zeros(
            ball_count,
            device=self.device,
            dtype=representation.dtype,
        )
        ball_average_reconstruction = torch.zeros_like(isolation)
        for ball in balls:
            ball_average_reconstruction[ball.index] = reconstruction_errors[
                ball.sample_indices
            ].mean()

        if ball_count > 1:
            graph_distances, nearest = center_distances_and_neighbors(centers, self.args.graph_k)
            positive_distances = graph_distances[graph_distances > 0]
            sigma = (
                float(positive_distances.mean().item())
                if positive_distances.numel() > 0
                else 1.0
            )
            sigma = max(sigma, 1e-6)
            for ball_index, neighbors in enumerate(nearest):
                isolation[ball_index] = graph_distances[ball_index, neighbors].mean()
                weights = torch.exp(
                    -graph_distances[ball_index, neighbors].pow(2)
                    / (2.0 * sigma * sigma)
                )
                adjacency[ball_index, neighbors] = torch.maximum(
                    adjacency[ball_index, neighbors],
                    weights,
                )
                adjacency[neighbors, ball_index] = torch.maximum(
                    adjacency[neighbors, ball_index],
                    weights,
                )

        degree = adjacency.sum(dim=1)
        inverse_sqrt = torch.pow(degree.clamp_min(1e-8), -0.5)
        normalized_dense = (
            inverse_sqrt.unsqueeze(1) * adjacency * inverse_sqrt.unsqueeze(0)
        )
        normalized_adjacency = normalized_dense.to_sparse().coalesce()
        edge_count = int(normalized_adjacency._nnz())
        sample_isolation = isolation[assignments]
        node_features = torch.cat(
            [
                centers,
                radii.unsqueeze(1),
                torch.log1p(sizes).unsqueeze(1),
                dispersions.unsqueeze(1),
                ball_average_reconstruction.unsqueeze(1),
                isolation.unsqueeze(1),
            ],
            dim=1,
        )
        return StructureState(
            balls=balls,
            node_features=node_features.detach(),
            normalized_adjacency=normalized_adjacency.detach(),
            assignments=assignments,
            offsets=offsets,
            centers=centers,
            sample_isolation=sample_isolation,
            edge_count=edge_count,
        )

    def build_sample_graph(self, representation: torch.Tensor) -> StructureState:
        sample_count = int(representation.shape[0])
        if sample_count < 1:
            raise ValueError("Cannot construct a graph for an empty dataset.")
        if sample_count == 1:
            adjacency = sparse.eye(1, format="csr", dtype=np.float32)
            isolation = np.zeros(1, dtype=np.float32)
        else:
            graph_features = representation.detach().cpu().numpy().astype(np.float32)
            search_count = min(self.args.graph_k + 1, sample_count)
            neighbor_model = NearestNeighbors(
                n_neighbors=search_count,
                metric="euclidean",
                algorithm="auto",
                n_jobs=1,
            )
            neighbor_model.fit(graph_features)
            distances, indices = neighbor_model.kneighbors(
                graph_features,
                return_distance=True,
            )

            source_parts: list[np.ndarray] = []
            target_parts: list[np.ndarray] = []
            distance_parts: list[np.ndarray] = []
            isolation = np.zeros(sample_count, dtype=np.float32)
            for sample_index in range(sample_count):
                valid = indices[sample_index] != sample_index
                targets = indices[sample_index][valid][: self.args.graph_k]
                local_distances = distances[sample_index][valid][: self.args.graph_k]
                if targets.size == 0:
                    continue
                source_parts.append(
                    np.full(targets.shape[0], sample_index, dtype=np.int64)
                )
                target_parts.append(targets.astype(np.int64))
                distance_parts.append(local_distances.astype(np.float64))
                isolation[sample_index] = float(np.mean(local_distances))

            if distance_parts:
                sources = np.concatenate(source_parts)
                targets = np.concatenate(target_parts)
                neighbor_distances = np.concatenate(distance_parts)
                positive = neighbor_distances[neighbor_distances > 0]
                sigma = float(np.mean(positive)) if positive.size > 0 else 1.0
                sigma = max(sigma, 1e-12)
                weights = np.exp(
                    -(neighbor_distances**2) / (2.0 * sigma * sigma)
                ).astype(np.float32)
                directed = sparse.coo_matrix(
                    (weights, (sources, targets)),
                    shape=(sample_count, sample_count),
                    dtype=np.float32,
                ).tocsr()
                adjacency = directed.maximum(directed.transpose()).tocsr()
            else:
                adjacency = sparse.csr_matrix(
                    (sample_count, sample_count),
                    dtype=np.float32,
                )
            adjacency = adjacency.maximum(
                sparse.eye(sample_count, format="csr", dtype=np.float32)
            ).tocsr()
            adjacency.eliminate_zeros()

        normalized_adjacency = normalize_sparse_adjacency(adjacency, self.device)
        sample_isolation = torch.from_numpy(isolation).to(
            device=self.device,
            dtype=representation.dtype,
        )
        return StructureState(
            balls=[],
            node_features=representation.detach(),
            normalized_adjacency=normalized_adjacency,
            assignments=None,
            offsets=None,
            centers=None,
            sample_isolation=sample_isolation,
            edge_count=int(adjacency.nnz),
        )

    def build_structure(
        self,
        representation: torch.Tensor,
        reconstruction_errors: torch.Tensor,
    ) -> StructureState:
        if self.variant.use_granular_balls:
            return self.build_ball_structure(representation, reconstruction_errors)
        if self.variant.use_graph:
            return self.build_sample_graph(representation)
        return StructureState(
            balls=[],
            node_features=None,
            normalized_adjacency=None,
            assignments=None,
            offsets=None,
            centers=None,
            sample_isolation=None,
            edge_count=0,
        )

    def teacher_scores(
        self,
        reconstruction_errors: torch.Tensor,
        structure: StructureState,
    ) -> torch.Tensor:
        weighted_terms: list[torch.Tensor] = []
        active_weights: list[float] = []
        if self.variant.use_autoencoder:
            weighted_terms.append(
                self.args.teacher_rec_weight * minmax_normalize(reconstruction_errors)
            )
            active_weights.append(self.args.teacher_rec_weight)
        if self.variant.use_granular_balls:
            if structure.offsets is None:
                raise RuntimeError("Within-ball offsets are unavailable.")
            weighted_terms.append(
                self.args.teacher_offset_weight * minmax_normalize(structure.offsets)
            )
            active_weights.append(self.args.teacher_offset_weight)
        if self.variant.use_graph:
            if structure.sample_isolation is None:
                raise RuntimeError("Graph isolation scores are unavailable.")
            weighted_terms.append(
                self.args.teacher_isolation_weight
                * minmax_normalize(structure.sample_isolation)
            )
            active_weights.append(self.args.teacher_isolation_weight)
        if not weighted_terms:
            raise RuntimeError("At least one teacher-evidence source must be active.")
        return torch.stack(weighted_terms, dim=0).sum(dim=0) / sum(active_weights)

    def pseudo_masks(self, teacher_scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lower = torch.quantile(teacher_scores, self.args.pseudo_ratio)
        upper = torch.quantile(teacher_scores, 1.0 - self.args.pseudo_ratio)
        return teacher_scores <= lower, teacher_scores >= upper

    def fit(
        self,
        features: np.ndarray,
        *,
        phase_callback: Callable[[str], None] | None = None,
    ) -> ModuleAblationResult:
        set_seed(self.args.seed)
        scaled = preprocess_features(features)
        inputs = torch.from_numpy(scaled).to(self.device)
        self.model = ModuleAblationModel(
            input_dim=int(inputs.shape[1]),
            variant=self.variant,
            latent_dim=self.args.latent_dim,
            ae_hidden_dims=list(self.args.ae_hidden_dims),
            gnn_hidden_dim=self.args.gnn_hidden_dim,
            gnn_layers=self.args.gnn_layers,
            scorer_hidden_dims=list(self.args.scorer_hidden_dims),
            dropout=self.args.dropout,
        ).to(self.device)
        if phase_callback is not None:
            phase_callback("pretrain")
        self.pretrain_autoencoder(inputs)

        if phase_callback is not None:
            phase_callback("joint_train")

        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay,
        )
        structure: StructureState | None = None
        history: list[dict[str, float]] = []

        for epoch in range(self.args.epochs):
            self.model.train()
            refresh_structure = structure is None or (
                self.variant.use_autoencoder
                and epoch % self.args.structure_update_interval == 0
            )
            if refresh_structure:
                with torch.no_grad():
                    snapshot_representation, snapshot_reconstruction = self.model.represent(inputs)
                    snapshot_errors = self.reconstruction_errors(
                        inputs,
                        snapshot_reconstruction,
                    )
                structure = self.build_structure(
                    snapshot_representation.detach(),
                    snapshot_errors.detach(),
                )

            optimizer.zero_grad()
            representation, reconstruction = self.model.represent(inputs)
            errors = self.reconstruction_errors(inputs, reconstruction)
            teacher = self.teacher_scores(errors.detach(), structure)
            normal_mask, anomaly_mask = self.pseudo_masks(teacher)
            logits, scores = self.model.score(representation, structure)

            recon = (
                reconstruction_loss(inputs, reconstruction)
                if reconstruction is not None
                else inputs.new_tensor(0.0)
            )
            compact = inputs.new_tensor(0.0)
            if (
                self.variant.use_autoencoder
                and self.variant.use_granular_balls
                and structure.assignments is not None
                and structure.centers is not None
            ):
                compact = compactness_loss(
                    representation,
                    structure.assignments,
                    structure.centers,
                    normal_mask,
                )
            pseudo = pseudo_label_loss(logits, normal_mask, anomaly_mask)
            loss = (
                self.args.recon_weight * recon
                + self.args.compact_weight * compact
                + self.args.pseudo_weight * pseudo
            )
            loss.backward()
            optimizer.step()

            history.append(
                {
                    "epoch": float(epoch + 1),
                    "loss": float(loss.detach().item()),
                    "recon": float(recon.detach().item()),
                    "compact": float(compact.detach().item()),
                    "pseudo": float(pseudo.detach().item()),
                    "balls": float(len(structure.balls)),
                    "graph_edges": float(structure.edge_count),
                }
            )

        if phase_callback is not None:
            phase_callback("score")
        self.model.eval()
        with torch.no_grad():
            final_representation, final_reconstruction = self.model.represent(inputs)
            final_errors = self.reconstruction_errors(inputs, final_reconstruction)
            final_structure = self.build_structure(
                final_representation.detach(),
                final_errors.detach(),
            )
            _, final_scores = self.model.score(final_representation, final_structure)

        if final_structure.assignments is None:
            assignments = np.full(inputs.shape[0], -1, dtype=np.int64)
        else:
            assignments = final_structure.assignments.cpu().numpy().astype(np.int64)
        graph_node_count = (
            len(final_structure.balls)
            if self.variant.use_granular_balls
            else (int(inputs.shape[0]) if self.variant.use_graph else 0)
        )
        return ModuleAblationResult(
            scores=final_scores.cpu().numpy(),
            assignments=assignments,
            ball_count=len(final_structure.balls),
            graph_node_count=graph_node_count,
            graph_edge_count=final_structure.edge_count,
            history=history,
        )


def fit_reference_full_gbgad(
    features: np.ndarray,
    args: argparse.Namespace,
    *,
    phase_callback: Callable[[str], None] | None = None,
) -> ModuleAblationResult:
    """Run variant 111 through the exact final GBGAD implementation.

    Keeping the reference trainer on this path prevents sparse-versus-dense
    graph arithmetic from changing pseudo-label boundaries and periodically
    refreshed granular-ball structures over long training runs.
    """
    config = GBGADConfig(
        latent_dim=args.latent_dim,
        ae_hidden_dims=tuple(args.ae_hidden_dims),
        gnn_hidden_dim=args.gnn_hidden_dim,
        gnn_layers=args.gnn_layers,
        scorer_hidden_dims=tuple(args.scorer_hidden_dims),
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        pretrain_epochs=args.pretrain_epochs,
        ball_update_interval=args.structure_update_interval,
        graph_k=args.graph_k,
        min_ball_size=args.min_ball_size,
        recon_weight=args.recon_weight,
        compact_weight=args.compact_weight,
        pseudo_weight=args.pseudo_weight,
        pseudo_ratio=args.pseudo_ratio,
        teacher_rec_weight=args.teacher_rec_weight,
        offset_epsilon=args.offset_epsilon,
        device=args.device,
        random_state=args.seed,
    )
    reference_result = GBGADTrainer(config).fit(features, phase_callback=phase_callback)
    return ModuleAblationResult(
        scores=np.asarray(reference_result.scores, dtype=np.float64),
        assignments=np.asarray(reference_result.ball_assignments, dtype=np.int64),
        ball_count=len(reference_result.balls),
        graph_node_count=len(reference_result.balls),
        graph_edge_count=None,
        history=reference_result.history,
    )


def save_scores(
    output_path: Path,
    scores: np.ndarray,
    assignments: np.ndarray,
    labels: np.ndarray | None,
) -> None:
    columns: list[np.ndarray] = [
        np.arange(scores.shape[0], dtype=np.int64),
        np.asarray(scores, dtype=np.float64),
        assignments.astype(np.int64),
    ]
    formats = ["%d", SCORE_FORMAT, "%d"]
    header = "index,score,ball_id"
    if labels is not None:
        columns.append(np.asarray(labels, dtype=np.int64))
        formats.append("%d")
        header += ",label"
    np.savetxt(
        output_path,
        np.column_stack(columns),
        delimiter=",",
        fmt=formats,
        header=header,
        comments="",
    )


def evaluate_scores(
    labels: np.ndarray | None,
    scores: np.ndarray,
) -> tuple[float | None, float | None, float | None]:
    classes = np.unique(labels) if labels is not None else ()
    if len(classes) != 2:
        return None, None, None
    g_mean = None
    if np.array_equal(classes, (0, 1)):
        # Use the same score precision as the saved-score G-mean evaluator.
        exported_scores = np.char.mod(SCORE_FORMAT, scores).astype(np.float64)
        g_mean = maximum_g_mean(labels, exported_scores)[0]
    return (
        float(roc_auc_score(labels, scores)),
        float(average_precision_score(labels, scores)),
        g_mean,
    )


def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "method",
        "variant",
        "autoencoder",
        "granular_balls",
        "graph_module",
        "graph_scope",
        "teacher_evidence",
        "scoring_vector",
        "scorer",
        "label_exclusion",
        "dataset",
        "status",
        "samples",
        "features",
        "balls",
        "graph_nodes",
        "graph_edges",
        "seed",
        "roc_auc",
        "average_precision",
        "g_mean",
        "final_loss",
        "feature_key",
        "label_key",
        "score_path",
        "error",
    ]
    precisions = {"roc_auc": 8, "average_precision": 8, "g_mean": 10}
    values = []
    for row in rows:
        items = []
        for key in fieldnames:
            value = row.get(key)
            if value is not None and key in precisions:
                value = f"{value:.{precisions[key]}f}"
            items.append(value)
        values.append(items)
    atomic_write_csv(path, fieldnames, values)


def write_metric_tables(
    output_dir: Path,
    datasets: list[Path],
    variants: list[ModuleVariant],
    rows: list[dict[str, object]],
) -> int:
    """Write aligned dataset-by-variant tables with a shared AVG dataset set."""
    codes = [variant.code for variant in variants]
    header = ["dataset", *["GBGAD" if v.code == "111" else v.method_name for v in variants]]
    observed = {
        (row["dataset"], row["variant"]): row for row in rows if row.get("status") == "ok"
    }
    complete = [
        dataset for dataset in datasets
        if all(
            observed.get((dataset.name, code), {}).get(metric) is not None
            for code in codes for metric in METRIC_FILES
        )
    ]
    for metric, filename in METRIC_FILES.items():
        values = []
        for dataset in datasets:
            row = [dataset.stem]
            for code in codes:
                value = observed.get((dataset.name, code), {}).get(metric)
                row.append("" if value is None else f"{value:.9f}")
            values.append(row)
        average = [
            f"{fmean(observed[dataset.name, code][metric] for dataset in complete):.9f}"
            if complete else "" for code in codes
        ]
        atomic_write_csv(output_dir / filename, header, [*values, ["AVG", *average]])
    return len(complete)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the seven non-empty binary combinations of the GBGAD "
            "autoencoder, granular-ball, and graph-relation modules. Every "
            "variant uses a trainable MLP to produce sample anomaly scores. "
            "All variants follow the final GBGAD objective without a "
            "ranking-margin loss."
        ),
        epilog="One run writes AUROC, AP, and maximum G-mean tables. Use the optional gmean subcommand to reevaluate saved scores.",
    )
    parser.add_argument("--data", type=Path, default=ROOT / "datasets" / "Classical")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "outputs" / "module_ablation",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(VARIANT_ORDER),
        help="Any subset of: 111 110 101 100 011 010 001.",
    )
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument("--ae-hidden-dims", nargs="+", type=int, default=[128, 64])
    parser.add_argument("--gnn-hidden-dim", type=int, default=32)
    parser.add_argument("--gnn-layers", type=int, default=2)
    parser.add_argument("--scorer-hidden-dims", nargs="+", type=int, default=[64, 32])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--pretrain-epochs", type=int, default=20)
    parser.add_argument("--structure-update-interval", type=int, default=5)
    parser.add_argument("--graph-k", type=int, default=5)
    parser.add_argument("--min-ball-size", type=int, default=5)
    parser.add_argument("--recon-weight", type=float, default=1.0)
    parser.add_argument("--compact-weight", type=float, default=0.2)
    parser.add_argument("--pseudo-weight", type=float, default=0.5)
    parser.add_argument("--pseudo-ratio", type=float, default=0.15)
    parser.add_argument("--teacher-rec-weight", type=float, default=0.33)
    parser.add_argument("--teacher-offset-weight", type=float, default=0.335)
    parser.add_argument("--teacher-isolation-weight", type=float, default=0.335)
    parser.add_argument("--offset-epsilon", type=float, default=1e-6)
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> list[ModuleVariant]:
    variants: list[ModuleVariant] = []
    seen: set[str] = set()
    for code in args.variants:
        if code not in seen:
            variants.append(parse_variant(code))
            seen.add(code)
    if not variants:
        raise ValueError("At least one module variant is required.")
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if args.pretrain_epochs < 0:
        raise ValueError("--pretrain-epochs must be non-negative.")
    if args.structure_update_interval < 1:
        raise ValueError("--structure-update-interval must be at least 1.")
    if args.graph_k < 1:
        raise ValueError("--graph-k must be at least 1.")
    if args.min_ball_size < 1:
        raise ValueError("--min-ball-size must be at least 1.")
    if args.gnn_layers < 1:
        raise ValueError("--gnn-layers must be at least 1.")
    if not 0.0 < args.pseudo_ratio < 0.5:
        raise ValueError("--pseudo-ratio must lie in (0, 0.5).")
    if min(
        args.teacher_rec_weight,
        args.teacher_offset_weight,
        args.teacher_isolation_weight,
    ) <= 0.0:
        raise ValueError("All teacher-evidence weights must be positive.")
    if any(variant.code == "111" for variant in variants):
        if args.min_ball_size < 2:
            raise ValueError(
                "Variant 111 follows export_gbgad_scores.py exactly and therefore "
                "requires --min-ball-size to be at least 2."
            )
        expected_structural_weight = (1.0 - args.teacher_rec_weight) * 0.5
        if not (
            np.isclose(args.teacher_offset_weight, expected_structural_weight)
            and np.isclose(args.teacher_isolation_weight, expected_structural_weight)
        ):
            raise ValueError(
                "Exact 111 alignment requires both structural teacher weights to "
                "equal (1 - teacher_rec_weight) / 2."
            )
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this environment.")
    return variants


def main() -> None:
    args = parse_args()
    variants = validate_args(args)
    dataset_paths = discover_datasets(args.data)
    if not dataset_paths:
        raise ValueError(f"No supported datasets found in {args.data}.")
    dataset_ids = {path.stem.casefold() for path in dataset_paths}
    if len(dataset_ids) != len(dataset_paths) or "avg" in dataset_ids:
        raise ValueError("Input files must have distinct dataset stems other than AVG.")

    summary_path = args.summary or args.output_root / "module_ablation_summary.csv"
    if summary_path.resolve() in {(args.output_root / name).resolve() for name in METRIC_FILES.values()}:
        raise ValueError("--summary must use a different path from the metric matrices.")
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    print(
        "Module ablation variants: "
        + ", ".join(variant.code for variant in variants)
    )
    print(
        "All variants use an MLP scorer and the final loss without ranking-margin "
        "supervision; labels are excluded from features and training."
    )
    for variant in variants:
        variant_output_dir = args.output_root / f"GBGAD_{variant.code}"
        variant_output_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"Running {variant.method_name} | teacher={variant.teacher_evidence} "
            f"| scoring_vector={variant.scoring_vector}"
        )
        for dataset_path in dataset_paths:
            row: dict[str, object] = {
                "method": variant.method_name,
                "variant": variant.code,
                "autoencoder": int(variant.use_autoencoder),
                "granular_balls": int(variant.use_granular_balls),
                "graph_module": int(variant.use_graph),
                "graph_scope": variant.graph_scope,
                "teacher_evidence": variant.teacher_evidence,
                "scoring_vector": variant.scoring_vector,
                "scorer": "MLP",
                "label_exclusion": "excluded_from_features_and_training_targets",
                "dataset": dataset_path.name,
                "seed": args.seed,
            }
            try:
                dataset = load_experiment_dataset(dataset_path)
                if variant.code == "111":
                    result = fit_reference_full_gbgad(dataset.features, args)
                else:
                    trainer = ModuleAblationTrainer(variant, args)
                    result = trainer.fit(dataset.features)
                scores = np.asarray(result.scores, dtype=np.float64).reshape(-1)
                sample_count = int(dataset.features.shape[0])
                if scores.shape[0] != sample_count:
                    raise ValueError(
                        f"The model returned {scores.shape[0]} scores for {sample_count} samples."
                    )
                if not np.isfinite(scores).all():
                    raise ValueError("Non-finite anomaly scores were produced.")
                if np.any(scores < 0.0) or np.any(scores > 1.0):
                    raise ValueError("MLP anomaly scores must lie in [0, 1].")

                output_path = variant_output_dir / f"{dataset_path.stem}.csv"
                save_scores(
                    output_path,
                    scores,
                    result.assignments,
                    dataset.labels,
                )
                roc_auc, average_precision, g_mean = evaluate_scores(dataset.labels, scores)
                final_loss = result.history[-1]["loss"] if result.history else float("nan")
                row.update(
                    {
                        "status": "ok",
                        "samples": sample_count,
                        "features": int(dataset.features.shape[1]),
                        "balls": result.ball_count,
                        "graph_nodes": result.graph_node_count,
                        "graph_edges": (
                            "" if result.graph_edge_count is None else result.graph_edge_count
                        ),
                        "roc_auc": roc_auc,
                        "average_precision": average_precision,
                        "g_mean": g_mean,
                        "final_loss": f"{final_loss:.8f}",
                        "feature_key": dataset.feature_key,
                        "label_key": dataset.label_key or "loader",
                        "score_path": str(output_path),
                        "error": "",
                    }
                )
                metric_text = ""
                if roc_auc is not None:
                    metric_text = (
                        f" | roc_auc={roc_auc:.6f}"
                        f" | average_precision={average_precision:.6f}"
                    )
                if g_mean is not None:
                    metric_text += f" | g_mean={g_mean:.6f}"
                print(
                    f"Saved {output_path} | method={variant.method_name}"
                    f" | samples={sample_count} | balls={result.ball_count}"
                    f" | graph_nodes={result.graph_node_count}"
                    f" | graph_edges={result.graph_edge_count if result.graph_edge_count is not None else 'n/a'}"
                    + metric_text
                )
            except Exception as exc:
                row.update(
                    {
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                print(
                    f"Failed {variant.method_name} on {dataset_path}: "
                    f"{type(exc).__name__}: {exc}"
                )
                if args.fail_fast:
                    raise
            finally:
                rows.append(row)
                write_summary(summary_path, rows)
                complete_count = write_metric_tables(args.output_root, dataset_paths, variants, rows)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    print(f"Summary saved to {summary_path}")
    print(f"Metric tables saved to {args.output_root} | AVG uses {complete_count}/{len(dataset_paths)} datasets")



def evaluate_module_gmean(argv: list[str]) -> None:
    """Evaluate the saved variant scores using the shared G-mean evaluator."""
    from evaluate_gmean import build_parser, run_evaluation

    parser = build_parser(method_help="If omitted, evaluate the seven module variants.")
    parser.set_defaults(scores_root=ROOT / "outputs" / "module_ablation",
                        output_dir=ROOT / "outputs" / "module_ablation_gmean")
    args = parser.parse_args(argv)
    if not args.method:
        for code in VARIANT_ORDER:
            label = "GBGAD" if code == "111" else f"GBGAD-{code}"
            args.method.append(f"{label}={args.scores_root / ('GBGAD_' + code)}")
    run_evaluation(args)


if __name__ == "__main__":
    if sys.argv[1:2] == ["gmean"]:
        evaluate_module_gmean(sys.argv[2:])
    else:
        main()
