"""Neural contraction metrics with bounded eigenvalues."""

import torch
from torch import nn


class NeuralContractionMetric(nn.Module):
    """Map x to M with eigenvalues between m_lower and m_upper."""

    def __init__(self, x_dim, m_lower=0.1, m_upper=1.0, hidden_dim=128):
        super().__init__()
        if not 0 < m_lower <= m_upper < float("inf"):
            raise ValueError("Metric bounds must satisfy 0 < m_lower <= m_upper < infinity")
        self.x_dim = x_dim
        self.m_lower = m_lower
        self.m_upper = m_upper
        self.zeta = nn.Sequential(
            nn.Linear(x_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, x_dim * x_dim),
        )

    def forward(self, x):
        raw = self.zeta(x).unflatten(-1, (self.x_dim, self.x_dim))
        symmetric = 0.5 * (raw + raw.mT)
        # Gradients through eigh can be unstable at repeated eigenvalues.
        eigenvalues, eigenvectors = torch.linalg.eigh(symmetric)
        sigmoid = (eigenvectors * eigenvalues.sigmoid().unsqueeze(-2)) @ eigenvectors.mT
        identity = torch.eye(self.x_dim, dtype=raw.dtype, device=raw.device)
        return self.m_lower * identity + (self.m_upper - self.m_lower) * (0.5 * (sigmoid + sigmoid.mT))
