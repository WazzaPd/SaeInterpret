"""SAE latent edits that preserve the model activation's reconstruction error."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import torch


class SparseAutoencoder(Protocol):
    def encode(self, activations: torch.Tensor) -> torch.Tensor: ...

    def decode(self, features: torch.Tensor) -> torch.Tensor: ...


Mode = Literal["ablate", "amplify", "clamp", "reconstruct"]


@dataclass(frozen=True)
class EditSpec:
    feature_ids: tuple[int, ...]
    mode: Mode = "ablate"
    strength: float = 1.0

    def __post_init__(self) -> None:
        if self.mode not in ("ablate", "amplify", "clamp", "reconstruct"):
            raise ValueError(f"Unknown edit mode: {self.mode}")
        if self.mode != "reconstruct" and not self.feature_ids:
            raise ValueError("An edit needs at least one feature ID")
        if any(i < 0 for i in self.feature_ids):
            raise ValueError("Feature IDs must be nonnegative")
        if len(set(self.feature_ids)) != len(self.feature_ids):
            raise ValueError("Feature IDs must be unique")
        if self.mode == "ablate" and not 0 <= self.strength <= 1:
            raise ValueError("Ablation strength must be between 0 and 1")
        if self.mode == "amplify" and self.strength < 0:
            raise ValueError("Amplification strength must be nonnegative")


def edit_hidden(
    hidden: torch.Tensor, sae: SparseAutoencoder, edit: EditSpec
) -> torch.Tensor:
    """Edit [batch, position, d_model] activations and keep reconstruction error.

    For feature edits, h' = h + decode(z_edited) - decode(z). This is safer
    experimentally than replacing h with the full, imperfect SAE reconstruction.
    """
    if hidden.ndim != 3:
        raise ValueError("Expected activations shaped [batch, position, d_model]")
    features = sae.encode(hidden)
    if features.shape[:-1] != hidden.shape[:-1]:
        raise ValueError("SAE encode changed batch or position dimensions")
    reconstruction = sae.decode(features)
    if reconstruction.shape != hidden.shape:
        raise ValueError("SAE reconstruction shape does not match model activation")
    if edit.mode == "reconstruct":
        return reconstruction.to(hidden.dtype)
    if max(edit.feature_ids) >= features.shape[-1]:
        raise IndexError(f"Feature ID exceeds SAE width {features.shape[-1]}")
    edited = features.clone()
    ids = list(edit.feature_ids)
    if edit.mode == "ablate":
        edited[..., ids] = features[..., ids] * (1 - edit.strength)
    elif edit.mode == "amplify":
        edited[..., ids] = features[..., ids] * (1 + edit.strength)
    else:  # clamp
        edited[..., ids] = edit.strength
    delta = sae.decode(edited) - reconstruction
    return hidden + delta.to(hidden.dtype)
