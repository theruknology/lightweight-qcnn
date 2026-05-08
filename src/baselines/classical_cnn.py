"""Classical CNN baseline matched to the QCNN parameter budget (~24 params).

Architecture:
    input (B, 8) float64
      -> reshape (B, 1, 8)
      -> Conv1d(in=1, out=2, kernel=3)  # 1*2*3 + 2 = 8 params, output (B, 2, 6)
      -> ReLU
      -> Flatten -> (B, 12)
      -> Linear(12, 1)                  # 12 + 1 = 13 params
      -> Sigmoid -> (B,)

Total trainable params = 8 + 13 = 21, within the [20, 30] target range
(the QCNN ansatz has ~24 trainable parameters).

CPU-only (per CLAUDE.md): no .cuda(), no GPU ops.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ClassicalCNN(nn.Module):
    """Tiny 1D-CNN for binary anomaly detection on 8 PCA features."""

    def __init__(self, n_features: int = 8) -> None:
        super().__init__()
        if n_features < 3:
            raise ValueError("n_features must be >= 3 (Conv1d kernel_size=3).")
        self.n_features = n_features
        self.conv = nn.Conv1d(in_channels=1, out_channels=2, kernel_size=3)
        self.relu = nn.ReLU()
        flat_dim = 2 * (n_features - 3 + 1)  # = 12 when n_features=8
        self.fc = nn.Linear(flat_dim, 1)
        # Use float64 to match the data interface and the QCNN dtype.
        self.to(torch.float64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError(f"Expected (batch, n_features) input, got shape {tuple(x.shape)}")
        x = x.to(torch.float64).unsqueeze(1)  # (B, 1, n_features)
        h = self.relu(self.conv(x))           # (B, 2, n_features-2)
        h = h.flatten(start_dim=1)            # (B, flat_dim)
        logits = self.fc(h).squeeze(-1)       # (B,)
        return torch.sigmoid(logits)

    def count_parameters(self) -> int:
        """Return the exact number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
