"""
InfoVoid-GAN: Generative Adversarial Framework for Synthetic Silence Detection.

Main model integrating encoder, Silence-SAE, generator, discriminator,
and MINE estimator for end-to-end silence scoring.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional

from .silence_sae import SilenceSAE
from .mine_estimator import MINEEstimator


class LatentEncoder(nn.Module):
    """
    Encoder that maps (query, response) pairs to latent representations.

    Uses a pre-trained transformer backbone (e.g., RoBERTa, DeBERTa)
    with pooling to produce a fixed-size latent vector.
    """

    def __init__(self, latent_dim: int = 768, backbone: str = "roberta-base"):
        super().__init__()
        self.latent_dim = latent_dim

        # In production, load from transformers:
        # from transformers import AutoModel
        # self.backbone = AutoModel.from_pretrained(backbone)
        # For standalone implementation:
        self.backbone = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=latent_dim, nhead=8, dim_feedforward=2048, batch_first=True),
            num_layers=4,
        )
        self.pooler = nn.Linear(latent_dim, latent_dim)
        self.activation = nn.Tanh()

    def forward(self, query_tokens: torch.Tensor, response_tokens: torch.Tensor,
                query_mask: Optional[torch.Tensor] = None,
                response_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Encode query-response pair to latent vector.

        Args:
            query_tokens: Query token embeddings of shape [batch_size, seq_len_q, latent_dim]
            response_tokens: Response token embeddings of shape [batch_size, seq_len_r, latent_dim]

        Returns:
            z: Latent vector of shape [batch_size, latent_dim]
        """
        # [batch_size, seq_len_q + seq_len_r, latent_dim]
        combined = torch.cat([query_tokens, response_tokens], dim=1)

        # [batch_size, seq_len_q + seq_len_r, latent_dim]
        encoded = self.backbone(combined)

        # [batch_size, latent_dim]
        pooled = self.pooler(encoded[:, 0, :])
        
        # [batch_size, latent_dim]
        z = self.activation(pooled)

        return z


class SilenceDiscriminator(nn.Module):
    """
    Discriminator that classifies latent representations as
    information-dense (0) or information-void (1).
    """

    def __init__(self, latent_dim: int = 768, hidden_dim: int = 512):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Classify latent vector.

        Args:
            z: Latent vector (batch, latent_dim).

        Returns:
            prob: Probability of silence (batch, 1).
        """
        return self.mlp(z)


class InfoVoidGAN(nn.Module):
    """
    Complete InfoVoid-GAN architecture for Synthetic Silence detection.

    Integrates:
    1. LatentEncoder: φ_θ(q, r) -> z
    2. SilenceSAE: f_sae(z) -> sparse activations a
    3. SilenceDiscriminator: D(z) -> silence probability
    4. MINEEstimator: I_MINE(q; r) -> mutual information

    Outputs:
    - Silence Score S(q, r) in [0, 1]
    - Sparse feature activations (for explainability)
    - Discriminator probability
    - Normalized mutual information
    """

    def __init__(
        self,
        latent_dim: int = 768,
        sae_features: int = 16384,
        sae_topk: int = 64,
        mine_hidden: int = 512,
        disc_hidden: int = 512,
        alpha: float = 0.4,  # Weight for discriminator
        beta: float = 0.4,   # Weight for MI deficit
        gamma: float = 0.2,  # Weight for sparsity
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        # Core modules
        self.encoder = LatentEncoder(latent_dim=latent_dim)
        self.sae = SilenceSAE(
            input_dim=latent_dim,
            feature_dim=sae_features,
            top_k=sae_topk,
        )
        self.discriminator = SilenceDiscriminator(latent_dim=latent_dim, hidden_dim=disc_hidden)
        self.mine = MINEEstimator(
            x_dim=latent_dim,
            y_dim=latent_dim,
            hidden_dim=mine_hidden,
        )

    def encode(self, query_tokens: torch.Tensor, response_tokens: torch.Tensor) -> torch.Tensor:
        """Encode query-response pair to latent space."""
        return self.encoder(query_tokens, response_tokens)

    def forward(
        self,
        query_tokens: torch.Tensor,
        response_tokens: torch.Tensor,
        return_components: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass computing all outputs.

        Args:
            query_tokens: Query embeddings (batch, seq_q, latent_dim).
            response_tokens: Response embeddings (batch, seq_r, latent_dim).
            return_components: Whether to return intermediate values.

        Returns:
            Dictionary with silence_score, disc_prob, nmi, activations, etc.
        """
        # Encode
        z = self.encode(query_tokens, response_tokens)

        # SAE decomposition
        a, z_recon, pre_acts = self.sae(z)

        # Discriminator
        disc_prob = self.discriminator(z)  # (batch, 1)

        # MINE: estimate I(q; r)
        # For MI, we treat query and response as separate variables
        # Here we approximate by using z as a joint representation
        # In practice, use separate encodings for q and r
        q_repr = z[:, :self.latent_dim // 2]
        r_repr = z[:, self.latent_dim // 2:]
        mi = self.mine(q_repr, r_repr)

        # Normalized MI (approximate entropy)
        nmi = self.mine.normalized_mi(q_repr, r_repr)

        # Sparsity component: fraction of inactive features
        sparsity_score = 1.0 - (a > 0).float().sum(dim=-1) / self.sae.top_k  # (batch,)

        # Combined Silence Score
        silence_score = (
            self.alpha * disc_prob.squeeze() +
            self.beta * (1.0 - nmi) +
            self.gamma * sparsity_score
        )  # (batch,)

        outputs = {
            "silence_score": silence_score,      # (batch,)
            "disc_prob": disc_prob.squeeze(),     # (batch,)
            "nmi": nmi,                           # (batch,)
            "mi": mi,                             # (scalar)
            "sparsity_score": sparsity_score,     # (batch,)
        }

        if return_components:
            outputs.update({
                "z": z,
                "a": a,
                "z_recon": z_recon,
                "pre_acts": pre_acts,
            })

        return outputs

    def compute_gan_loss(
        self,
        z_dense: torch.Tensor,
        z_silent: torch.Tensor,
        eps: float = 1e-8,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Compute GAN losses for discriminator and generator.

        Args:
            z_dense: Latents from information-dense responses.
            z_silent: Latents from information-void responses.

        Returns:
            loss_d: Discriminator loss.
            loss_g: Generator loss.
            metrics: Dictionary of metrics.
        """
        # Discriminator predictions
        d_dense = self.discriminator(z_dense)
        d_silent = self.discriminator(z_silent)

        # Discriminator loss: maximize log(D(dense)) + log(1 - D(silent))
        loss_d = -torch.log(d_dense + eps).mean() - torch.log(1 - d_silent + eps).mean()

        # Generator loss: trick discriminator on silent samples
        # + encourage reconstruction
        loss_g = -torch.log(d_silent + eps).mean()

        metrics = {
            "gan/d_loss": loss_d.item(),
            "gan/g_loss": loss_g.item(),
            "gan/d_dense_mean": d_dense.mean().item(),
            "gan/d_silent_mean": d_silent.mean().item(),
        }

        return loss_d, loss_g, metrics

    def compute_total_loss(
        self,
        query_tokens: torch.Tensor,
        r_dense_tokens: torch.Tensor,
        r_silent_tokens: torch.Tensor,
        cdi_true: Optional[torch.Tensor] = None,
        recon_weight: float = 1.0,
        sparsity_weight: float = 0.01,
        mi_weight: float = 1.0,
        cdi_weight: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute total training loss across all modules.

        This is the main training function that combines all loss components.
        """
        # Encode dense and silent responses
        z_dense = self.encode(query_tokens, r_dense_tokens)
        z_silent = self.encode(query_tokens, r_silent_tokens)

        # GAN losses
        loss_d, loss_g, gan_metrics = self.compute_gan_loss(z_dense, z_silent)

        # SAE loss (on both)
        loss_sae_dense, sae_metrics_dense = self.sae.compute_loss(z_dense, recon_weight, sparsity_weight)
        loss_sae_silent, sae_metrics_silent = self.sae.compute_loss(z_silent, recon_weight, sparsity_weight)
        loss_sae = (loss_sae_dense + loss_sae_silent) / 2

        # MINE loss: maximize MI for dense, minimize for silent
        q_repr_dense = z_dense[:, :self.latent_dim // 2]
        r_repr_dense = z_dense[:, self.latent_dim // 2:]
        q_repr_silent = z_silent[:, :self.latent_dim // 2]
        r_repr_silent = z_silent[:, self.latent_dim // 2:]

        mi_dense = self.mine(q_repr_dense, r_repr_dense)
        mi_silent = self.mine(q_repr_silent, r_repr_silent)

        # Want: high MI for dense, low MI for silent
        loss_mi = -mi_dense + mi_silent  # Minimize = maximize dense MI, minimize silent MI

        # CDI loss (if provided)
        loss_cdi = torch.tensor(0.0, device=z_dense.device)
        if cdi_true is not None:
            d_silent = self.discriminator(z_silent)
            loss_cdi = F.binary_cross_entropy(d_silent.squeeze(), cdi_true)

        # Total loss (combined)
        # Note: In practice, use separate optimizers for D and G+SAE+MINE
        total_loss = (
            loss_g +
            recon_weight * loss_sae +
            mi_weight * loss_mi +
            cdi_weight * loss_cdi
        )

        metrics = {
            **gan_metrics,
            **{"sae_" + k: v for k, v in sae_metrics_dense.items()},
            "mine/mi_dense": mi_dense.item(),
            "mine/mi_silent": mi_silent.item(),
            "mine/loss_mi": loss_mi.item(),
            "cdi/loss_cdi": loss_cdi.item() if cdi_true is not None else 0.0,
            "total/loss": total_loss.item(),
        }

        return total_loss, metrics
