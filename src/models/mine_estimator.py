"""
MINE: Mutual Information Neural Estimator for Synthetic Silence.

Estimates I(q; r) using the Donsker-Varadhan representation.
Lower mutual information indicates less information transfer from
query to response, signaling synthetic silence.

Reference: Belghazi et al. (2018) MINE.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MINEEstimator(nn.Module):
    """
    Neural estimator for mutual information I(X; Y).

    Uses the Donsker-Varadhan representation:
    I(X;Y) >= sup_T E_{p(x,y)}[T(x,y)] - log(E_{p(x)p(y)}[exp(T(x,y))])

    In the silence detection context:
    - X = query encoding
    - Y = response encoding
    - Low I(X;Y) -> response carries little information about query -> silence

    Args:
        x_dim: Dimension of query encoding.
        y_dim: Dimension of response encoding.
        hidden_dim: Hidden layer dimension for the statistics network.
    """

    def __init__(
        self,
        x_dim: int = 768,
        y_dim: int = 768,
        hidden_dim: int = 512,
    ):
        super().__init__()

        # Statistics network T(x, y): a neural network that approximates
        # the log-density ratio log(p(x,y) / p(x)p(y))
        self.statistics_net = nn.Sequential(
            nn.Linear(x_dim + y_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        # Exponential moving average for stable denominator estimation
        self.register_buffer("ema_denominator", torch.tensor(1.0))
        self.ema_rate = 0.01

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Compute mutual information lower bound.

        Args:
            x: Query encodings (batch, x_dim).
            y: Response encodings (batch, y_dim).

        Returns:
            mi: Estimated mutual information (scalar).
        """
        batch_size = x.size(0)

        # Joint samples: (x_i, y_i) pairs
        joint_input = torch.cat([x, y], dim=-1)  # (batch, x_dim + y_dim)
        joint_stats = self.statistics_net(joint_input)  # (batch, 1)

        # Marginal samples: (x_i, y_j) shuffled pairs
        y_shuffled = y[torch.randperm(batch_size)]
        marginal_input = torch.cat([x, y_shuffled], dim=-1)
        marginal_stats = self.statistics_net(marginal_input)  # (batch, 1)

        # Donsker-Varadhan objective
        # Numerator: mean of joint statistics
        numerator = joint_stats.mean()

        # Denominator: log-mean-exp of marginal statistics (with EMA stabilization)
        denominator = torch.logsumexp(marginal_stats, dim=0) - torch.log(torch.tensor(batch_size, dtype=torch.float32, device=marginal_stats.device))

        # MINE objective (biased but consistent estimator)
        mi = numerator - denominator

        return mi

    def compute_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Compute MINE loss (negative MI for maximization).

        During training, we want to MAXIMIZE mutual information
        for information-dense responses and MINIMIZE for silent ones.

        Args:
            x: Query encodings.
            y: Response encodings.

        Returns:
            loss: Negative MI (to be minimized via gradient descent).
        """
        mi = self.forward(x, y)
        return -mi  # Minimize negative MI = maximize MI

    def normalized_mi(self, x: torch.Tensor, y: torch.Tensor, x_entropy: float = None) -> torch.Tensor:
        """
        Compute normalized mutual information I(X;Y) / H(X).

        Args:
            x: Query encodings.
            y: Response encodings.
            x_entropy: Pre-computed entropy of X (optional).

        Returns:
            nmi: Normalized MI in [0, 1] (approximate).
        """
        mi = self.forward(x, y)

        if x_entropy is None:
            # Estimate H(X) from sample variance (approximation)
            x_entropy = torch.log(torch.tensor(2 * torch.pi * torch.e, device=x.device)) + 0.5 * torch.log(x.var(dim=0).sum())

        nmi = mi / (x_entropy + 1e-8)
        return torch.clamp(nmi, 0.0, 1.0)
