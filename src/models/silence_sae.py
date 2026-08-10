"""
Silence-SAE: TopK Sparse Autoencoder for Synthetic Silence Detection.

Decomposes latent representations into interpretable sparse features
for detecting information voids in generative model outputs.

Reference: Bricken et al. (2023), Gao et al. (2025) TopK SAE.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class SilenceSAE(nn.Module):
    """
    TopK Sparse Autoencoder for interpretable silence detection.

    The SAE encodes a latent representation z into a sparse feature
    activation vector a, where only the top-k features are non-zero.
    The sparsity pattern of a directly indicates which information
    dimensions are "active" in the response — silence corresponds to
    unexpectedly low activation counts or missing feature dimensions.

    Args:
        input_dim: Dimension of input latent space (d).
        feature_dim: Number of SAE features (m), typically >> input_dim.
        top_k: Number of non-zero activations to retain.
        tied_weights: Whether to tie encoder/decoder weights.
    """

    def __init__(
        self,
        input_dim: int = 768,
        feature_dim: int = 16384,
        top_k: int = 64,
        tied_weights: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.feature_dim = feature_dim
        self.top_k = top_k
        self.tied_weights = tied_weights

        # Encoder: maps z -> a (sparse activations)
        self.encoder = nn.Linear(input_dim, feature_dim, bias=True)

        # Decoder: maps a -> z_recon
        if tied_weights:
            self.decoder = None
        else:
            self.decoder = nn.Linear(feature_dim, input_dim, bias=True)

        # Initialize with normalized columns (improves feature interpretability)
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.encoder.weight)
            if not tied_weights and self.decoder is not None:
                nn.init.kaiming_uniform_(self.decoder.weight)

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Encode latent representation to sparse feature activations.

        Args:
            z: Latent tensor of shape [batch_size, input_dim].

        Returns:
            a: Sparse activations of shape [batch_size, feature_dim].
        """
        # [batch_size, feature_dim]
        pre_activations = self.encoder(z)
        
        # [batch_size, feature_dim]
        pre_activations_relu = F.relu(pre_activations)

        # topk_values: [batch_size, top_k], topk_indices: [batch_size, top_k]
        topk_values, topk_indices = torch.topk(
            pre_activations_relu, k=self.top_k, dim=-1
        )

        # [batch_size, feature_dim]
        a = torch.zeros_like(pre_activations_relu)
        a.scatter_(-1, topk_indices, topk_values)

        return a

    def decode(self, a: torch.Tensor) -> torch.Tensor:
        """
        Decode sparse activations back to latent space.

        Args:
            a: Sparse activations of shape [batch_size, feature_dim].

        Returns:
            z_recon: Reconstructed latent of shape [batch_size, input_dim].
        """
        if self.tied_weights:
            # [batch_size, input_dim]
            z_recon = F.linear(a, self.encoder.weight.t())
        else:
            # [batch_size, input_dim]
            z_recon = self.decoder(a)
        return z_recon

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Full forward pass: encode then decode.

        Args:
            z: Input latent tensor of shape [batch_size, input_dim].

        Returns:
            a: Sparse activations of shape [batch_size, feature_dim].
            z_recon: Reconstructed latent of shape [batch_size, input_dim].
            pre_acts: Pre-activation values of shape [batch_size, feature_dim].
        """
        # [batch_size, feature_dim]
        pre_acts = self.encoder(z)

        # [batch_size, feature_dim]
        pre_acts_relu = F.relu(pre_acts)

        # topk_values: [batch_size, top_k], topk_indices: [batch_size, top_k]
        topk_values, topk_indices = torch.topk(pre_acts_relu, k=self.top_k, dim=-1)
        
        # [batch_size, feature_dim]
        a = torch.zeros_like(pre_acts_relu)
        a.scatter_(-1, topk_indices, topk_values)

        # [batch_size, input_dim]
        z_recon = self.decode(a)

        return a, z_recon, pre_acts

    def get_feature_sparsity(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute per-feature activation frequency (useful for interpretability).

        Args:
            z: Batch of latent vectors (batch, input_dim).

        Returns:
            sparsity: Per-feature activation rate (feature_dim,).
        """
        a = self.encode(z)
        return (a > 0).float().mean(dim=0)  # (feature_dim,)

    def get_silence_score_from_activations(self, a: torch.Tensor) -> torch.Tensor:
        """
        Compute a preliminary silence score from activation sparsity.

        Fewer active features -> higher silence score.

        Args:
            a: Sparse activations (batch, feature_dim).

        Returns:
            score: Per-sample silence score in [0, 1].
        """
        active_count = (a > 0).sum(dim=-1).float()  # (batch,)
        # Normalize: fewer features active -> higher score
        score = 1.0 - (active_count / self.top_k)
        return score

    def compute_loss(
        self,
        z: torch.Tensor,
        recon_weight: float = 1.0,
        sparsity_weight: float = 0.01,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute SAE training loss: reconstruction + sparsity penalty.

        Args:
            z: Input latent vectors (batch, input_dim).
            recon_weight: Weight for reconstruction term.
            sparsity_weight: Weight for L1 sparsity penalty.

        Returns:
            loss: Total loss.
            metrics: Dictionary of component losses.
        """
        a, z_recon, pre_acts = self.forward(z)

        # Reconstruction loss (MSE)
        loss_recon = F.mse_loss(z_recon, z)

        # L1 sparsity penalty on activations
        loss_sparsity = a.abs().mean()

        # Total loss
        loss = recon_weight * loss_recon + sparsity_weight * loss_sparsity

        metrics = {
            "sae/recon_loss": loss_recon.item(),
            "sae/sparsity_loss": loss_sparsity.item(),
            "sae/total_loss": loss.item(),
            "sae/active_features": (a > 0).sum(dim=-1).float().mean().item(),
            "sae/mean_activation": a.abs().mean().item(),
        }

        return loss, metrics


class JumpReLUSilenceSAE(nn.Module):
    """
    Alternative SAE using JumpReLU activation (Lieberum et al. 2024).

    Features have individual thresholds; activation occurs only when
    pre-activation exceeds the threshold.
    """

    def __init__(
        self,
        input_dim: int = 768,
        feature_dim: int = 16384,
        threshold_init: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.feature_dim = feature_dim

        self.encoder = nn.Linear(input_dim, feature_dim, bias=True)
        self.decoder = nn.Linear(feature_dim, input_dim, bias=True)

        # Per-feature thresholds (learnable)
        self.thresholds = nn.Parameter(torch.ones(feature_dim) * threshold_init)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode with JumpReLU, then decode."""
        pre_acts = self.encoder(z)

        # JumpReLU: activation only if pre_activation > threshold
        a = pre_acts * (pre_acts > self.thresholds).float()

        z_recon = self.decoder(a)

        return a, z_recon

    def compute_loss(
        self,
        z: torch.Tensor,
        recon_weight: float = 1.0,
        sparsity_weight: float = 0.01,
    ) -> Tuple[torch.Tensor, dict]:
        """Compute JumpReLU SAE loss."""
        a, z_recon = self.forward(z)

        loss_recon = F.mse_loss(z_recon, z)
        loss_sparsity = a.abs().mean()

        loss = recon_weight * loss_recon + sparsity_weight * loss_sparsity

        metrics = {
            "sae_jump/recon_loss": loss_recon.item(),
            "sae_jump/sparsity_loss": loss_sparsity.item(),
            "sae_jump/mean_threshold": self.thresholds.mean().item(),
        }

        return loss, metrics
