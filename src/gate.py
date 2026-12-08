"""Smart access gate 1:N enrollment, verification, and threshold sweep."""

from dataclasses import dataclass

import numpy as np
import torch

from src.models import FaceEmbeddingNet


@dataclass
class GateDecision:
    """Result of a single 1:N access gate query."""

    granted: bool
    threshold: float
    min_distance: float
    closest_identity: str


class SmartGate:
    """Simulated biometric access gate operating on face embeddings."""

    def __init__(self, model: FaceEmbeddingNet, threshold: float = 0.5) -> None:
        """Initializes SmartGate."""

        self.model = model
        self.threshold = threshold
        self.gallery: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def enroll(self, identities: list[str], images: torch.Tensor) -> None:
        """Enrolls reference images and identities into the gallery."""

        self.model.eval()
        embeddings = list(self.model(images))
        self.gallery.update(zip(identities, embeddings, strict=True))

    @torch.no_grad()
    def query(self, probe: torch.Tensor) -> GateDecision:
        """Queries the gallery with a single probe image."""

        if not self.gallery:
            raise RuntimeError("Gallery is empty")

        identities = list(self.gallery.keys())
        z_gallery = torch.stack(list(self.gallery.values()))
        self.model.eval()
        z_probe = self.model(probe.unsqueeze(0))
        distances = ((z_gallery - z_probe) ** 2).sum(dim=-1)
        min_idx = int(torch.argmin(distances).item())
        min_distance = float(distances[min_idx].item())
        closest_id = identities[min_idx]
        granted = min_distance <= self.threshold

        return GateDecision(
            granted=granted,
            threshold=self.threshold,
            min_distance=min_distance,
            closest_identity=closest_id,
        )


@dataclass
class SweepResult:
    """Operating metrics across candidate squared Euclidean distance thresholds."""

    thresholds: np.ndarray
    tar: np.ndarray
    far: np.ndarray
    frr: np.ndarray
    balanced_accuracy: np.ndarray


def sweep_thresholds(
    authorized_distances: np.ndarray,
    impostor_distances: np.ndarray,
    thresholds: np.ndarray,
) -> SweepResult:
    """Computes TAR, FAR, FRR, and Balanced Accuracy across thresholds."""

    tar = np.mean(authorized_distances[None, :] <= thresholds[:, None], axis=1)
    far = np.mean(impostor_distances[None, :] <= thresholds[:, None], axis=1)
    frr = 1.0 - tar
    balanced_accuracy = 0.5 * (tar + (1.0 - far))

    return SweepResult(
        thresholds=thresholds,
        tar=tar,
        far=far,
        frr=frr,
        balanced_accuracy=balanced_accuracy,
    )
