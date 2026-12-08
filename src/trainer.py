"""Training: MetricTrainer loop, differential LRs, and checkpoint."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import DataLoader

from src.losses import TripletMarginLoss
from src.metrics import evaluate_verification, generate_evaluation_pairs
from src.mining import mine_batch_hard_triplets, mine_random_triplets, mine_semi_hard_triplets
from src.models import FaceEmbeddingNet


@dataclass
class EpochStats:
    """Container for per-epoch training and validation metrics.

    Attributes:
        train_loss: Average triplet margin loss across processed training batches.
        active_triplets_ratio: Fraction in ``[0.0, 1.0]`` of mined triplets that violated
            the margin (``d(a, p) - d(a, n) + margin > 0``).
        val_accuracy: Best 1:1 verification accuracy on validation pairs.
        val_auc: ROC Area Under the Curve on validation pairs.
        val_eer: Equal Error Rate on validation pairs (lower is better).
        val_margin: Separation gap ``mean_neg_dist - mean_pos_dist`` on validation pairs.
        epoch: 1-based epoch index.
        is_best: ``True`` if this epoch achieved the best monitored validation score so far.
    """

    train_loss: float
    active_triplets_ratio: float
    val_accuracy: float
    val_auc: float
    val_eer: float
    val_margin: float
    epoch: int = 0
    is_best: bool = False


class MetricTrainer:
    """Manages metric training, validation, and checkpointing."""

    def __init__(
        self,
        model: FaceEmbeddingNet,
        device: torch.device,
        train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
        val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
        margin: float = 0.2,
        mining_strategy: Literal["semi_hard", "batch_hard", "random"] = "semi_hard",
        lr_backbone: float = 1e-4,
        lr_head: float = 1e-3,
        checkpoint_path: str | Path = "best_model.pt",
    ) -> None:
        """Initializes MetricTrainer."""

        self.device = device
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.margin = margin
        self.mining_strategy = mining_strategy
        self.criterion = TripletMarginLoss(margin=self.margin)
        self.optimizer = torch.optim.AdamW(
            [
                {
                    "params": self.model.backbone.parameters(),
                    "lr": lr_backbone,
                    "weight_decay": 1e-4,
                },
                {
                    "params": self.model.projection_head.parameters(),
                    "lr": lr_head,
                    "weight_decay": 1e-4,
                },
            ]
        )
        self.best_auc = 0.0
        self.checkpoint_path = checkpoint_path

    def train_epoch(self) -> tuple[float, float]:
        """Runs one training epoch and returns average loss and active triplet ratio."""

        self.model.train()

        total_loss = 0.0
        n_batches = 0

        active_triplets = 0
        total_triplets = 0

        for images, labels in self.train_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()

            embeddings = self.model(images)

            if self.mining_strategy == "semi_hard":
                anchors, positives, negatives = mine_semi_hard_triplets(
                    embeddings,
                    labels,
                    margin=self.margin,
                )
            elif self.mining_strategy == "batch_hard":
                anchors, positives, negatives = mine_batch_hard_triplets(embeddings, labels)
            elif self.mining_strategy == "random":
                anchors, positives, negatives = mine_random_triplets(embeddings, labels)
            else:
                raise ValueError(f"Unknown mining strategy: {self.mining_strategy}")

            loss = self.criterion(anchors, positives, negatives)
            loss.backward()
            self.optimizer.step()

            batch_triplets = anchors.shape[0]
            if batch_triplets > 0:
                total_loss += loss.item()
                n_batches += 1

                with torch.no_grad():
                    d_ap = ((anchors - positives) ** 2).sum(dim=-1)
                    d_an = ((anchors - negatives) ** 2).sum(dim=-1)
                    active_triplets += int((d_ap - d_an + self.margin > 0).sum())
                    total_triplets += batch_triplets

        if n_batches > 0:
            avg_loss = total_loss / n_batches
            active_ratio = active_triplets / total_triplets
        else:
            avg_loss = float("nan")
            active_ratio = float("nan")

        return avg_loss, active_ratio

    @torch.no_grad()
    def validate(self) -> tuple[float, float, float, float]:
        """Evaluates the model on validation data and returns accuracy, AUC, EER, and margin."""

        self.model.eval()

        embeddings_list: list[torch.Tensor] = []
        labels_list: list[torch.Tensor] = []

        for images, labels in self.val_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            embeddings = self.model(images)
            embeddings_list.append(embeddings)
            labels_list.append(labels)

        all_embeddings = torch.cat(embeddings_list, dim=0)
        all_labels = torch.cat(labels_list, dim=0)

        distances, actual_matches = generate_evaluation_pairs(all_embeddings, all_labels)
        metrics = evaluate_verification(distances=distances, actual_matches=actual_matches)
        margin = metrics.mean_neg_dist - metrics.mean_pos_dist

        return metrics.best_accuracy, metrics.auc, metrics.eer, margin

    def save_checkpoint(self, stats: EpochStats) -> None:
        """Saves model and optimizer state to a checkpoint file."""

        checkpoint = {
            "epoch": stats.epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_auc": stats.val_auc,
        }

        torch.save(checkpoint, self.checkpoint_path)

    def fit(self, n_epochs: int = 10, verbose: bool = True) -> list[EpochStats]:
        """Trains the model for a given number of epochs and returns training history."""

        history: list[EpochStats] = []

        for epoch in range(1, n_epochs + 1):
            train_loss, active_ratio = self.train_epoch()
            val_acc, val_auc, val_eer, val_margin = self.validate()

            is_best = val_auc > self.best_auc

            stats = EpochStats(
                train_loss=train_loss,
                active_triplets_ratio=active_ratio,
                val_accuracy=val_acc,
                val_auc=val_auc,
                val_eer=val_eer,
                val_margin=val_margin,
                epoch=epoch,
                is_best=is_best,
            )

            if is_best:
                self.best_auc = val_auc
                self.save_checkpoint(stats=stats)

            if verbose:
                print(f"Epoch: {epoch}/{n_epochs}, Loss: {train_loss}, Val AUC: {val_auc}")

            history.append(stats)

        return history
